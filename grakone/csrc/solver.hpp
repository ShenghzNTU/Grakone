#pragma once

// The two classes of the solver. A Program holds what is fixed for a problem
// class: sparsity patterns, cone layout, index maps. A SolveTape is one batched
// solve on it: the cuDSS session, the iterates, and what backward needs.

#include "spectral.hpp"

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/_sparse_mm.h>
#include <ATen/ops/sparse_csr_tensor.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cudss.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace grakone {

void check_cudss(cudssStatus_t status, const char* operation);

// The centering stopped before every row of the batch finished. It names the
// rows that were left and their residuals, so the caller can report or drop
// those rows and keep the rest.
struct CenteringFailure : std::runtime_error {
  CenteringFailure(const char* message, torch::Tensor failed,
                   int64_t iterations, torch::Tensor merit)
      : std::runtime_error(message), failed(std::move(failed)),
        iterations(iterations), merit(std::move(merit)) {}
  torch::Tensor failed;  // (B,) bool
  int64_t iterations;    // centering iterations completed
  torch::Tensor merit;   // (B,) centering residual when it stopped
};

int cudss_loaded_version();

void require_compiled_cudss();

cudaDataType_t value_type(const torch::Tensor& tensor);

struct DenseDescriptors {
  cudssMatrix_t rhs = nullptr;
  cudssMatrix_t solution = nullptr;

  DenseDescriptors() = default;
  DenseDescriptors(const DenseDescriptors&) = delete;
  DenseDescriptors& operator=(const DenseDescriptors&) = delete;
  DenseDescriptors(DenseDescriptors&& other) noexcept
      : rhs(std::exchange(other.rhs, nullptr)),
        solution(std::exchange(other.solution, nullptr)) {}
  DenseDescriptors& operator=(DenseDescriptors&& other) noexcept {
    if (this != &other) {
      destroy();
      rhs = std::exchange(other.rhs, nullptr);
      solution = std::exchange(other.solution, nullptr);
    }
    return *this;
  }
  ~DenseDescriptors() { destroy(); }

  void destroy() noexcept {
    if (rhs != nullptr) {
      cudssMatrixDestroy(rhs);
      rhs = nullptr;
    }
    if (solution != nullptr) {
      cudssMatrixDestroy(solution);
      solution = nullptr;
    }
  }
};

// Everything cuDSS derives from one sparsity pattern, batch size and value
// type: the handle, its settings, the symbolic analysis and the factor
// storage. A solve tape owns one for its lifetime. The numerical factors in
// it are scratch; every owner factorizes from its own values first.
struct CudssSession {
  cudssHandle_t handle = nullptr;
  cudssConfig_t config = nullptr;
  cudssData_t data = nullptr;
  cudssMatrix_t matrix = nullptr;
  std::unordered_map<int64_t, DenseDescriptors> dense;
  // cuDSS runs every phase on the analysis stream. Only a call on this
  // stream can take over a cached session.
  cudaStream_t stream = nullptr;
  int64_t batch_size = 0;
  cudaDataType_t value_type = CUDA_R_64F;
  double pivot_epsilon = 0.0;
  // What cuDSS sets for a new configuration; restored for every new owner.
  double refinement_tolerance = 0.0;
  // Device memory cuDSS estimates for this analysis and its factors, which
  // a kept session goes on holding between calls; 0 when it reports none.
  int64_t device_bytes = 0;
  int device = -1;

  CudssSession() = default;
  CudssSession(const CudssSession&) = delete;
  CudssSession& operator=(const CudssSession&) = delete;
  ~CudssSession() {
    // Release the cuDSS objects with their own device current, as they were
    // created. The last owner may be dropped while another GPU is current.
    try {
      c10::cuda::CUDAGuard guard(device);
      release();
    } catch (...) {
      release();
    }
  }

 private:
  void release() noexcept {
    dense.clear();
    if (matrix != nullptr) cudssMatrixDestroy(matrix);
    if (data != nullptr && handle != nullptr) cudssDataDestroy(handle, data);
    if (config != nullptr) cudssConfigDestroy(config);
    if (handle != nullptr) cudssDestroy(handle);
    matrix = nullptr;
    data = nullptr;
    config = nullptr;
    handle = nullptr;
  }
};

// What the interior-point solve reads from the options of a call. Every entry
// is required; the constructor names the first one that is missing.
struct IpmSettings {
  int64_t equilibration_iterations;
  double epsilon;
  int64_t max_iterations;
  double tolerance_gap_abs;
  double tolerance_gap_rel;
  double tolerance_feas;
  double tolerance_infeas_abs;
  double tolerance_infeas_rel;
  double tolerance_ktratio;
  double step_fraction;
  double checkpoint_target_mu;  // option "backward_mu"
  int64_t guarded_steps;
  double guarded_tolerance;

  explicit IpmSettings(const py::dict& options);
};

// What the centering before backward reads from the same options. Read only
// when a call prepares backward.
struct CenteringSettings {
  double backward_mu;  // 0 when the option "terminal_nt" is present
  double checkpoint_band;
  double centering_tolerance;
  int64_t max_iterations;         // option "centering_max_iterations"
  double step_fraction;           // option "centering_step_fraction"
  int64_t frozen_k_steps;
  int64_t kkt_refinement_steps;   // option "centering_kkt_refinement_steps"
  int64_t full_refinement_steps;  // option "centering_full_refinement_steps"

  explicit CenteringSettings(const py::dict& options);
};

class SolveTape;

class Program : public std::enable_shared_from_this<Program> {
 public:
  Program(torch::Tensor row_offsets,
          torch::Tensor column_indices,
          int64_t dimension,
          int64_t primal_dimension,
          int64_t cone_dimension,
          int64_t zero_dimension,
          int64_t nonnegative_dimension,
          int64_t cone_degree,
          torch::Tensor hs_positions,
          torch::Tensor hs_diagonal_positions,
          torch::Tensor hs_diagonal_rows,
          torch::Tensor soc_starts,
          torch::Tensor soc_dims,
          std::vector<torch::Tensor> soc_group_starts,
          std::vector<int64_t> soc_group_dims,
          std::vector<torch::Tensor> soc_csr_positions,
          std::vector<torch::Tensor> soc_cone_slots,
          std::vector<torch::Tensor> soc_local_rows,
          std::vector<torch::Tensor> soc_local_columns,
          torch::Tensor full_row_offsets,
          torch::Tensor full_column_indices,
          torch::Tensor full_value_positions,
          py::dict operator_metadata);

  std::shared_ptr<SolveTape> create_tape(
      torch::Tensor values, int64_t batch_size,
      int64_t refinement_steps, double pivot_epsilon);

  py::tuple forward_hsd(
      const torch::Tensor& p,
      const torch::Tensor& a_values,
      const torch::Tensor& q,
      const torch::Tensor& b,
      bool p_is_zero,
      const py::dict& options,
      bool prepare_backward);

  const torch::Tensor& row_offsets() const { return row_offsets_; }
  const torch::Tensor& column_indices() const { return column_indices_; }
  int64_t dimension() const { return dimension_; }
  int64_t primal_dimension() const { return primal_dimension_; }
  int64_t cone_dimension() const { return cone_dimension_; }
  int64_t zero_dimension() const { return zero_dimension_; }
  int64_t nonnegative_dimension() const {
    return nonnegative_dimension_;
  }
  int64_t cone_degree() const { return cone_degree_; }
  int device_index() const { return row_offsets_.get_device(); }
  std::unique_ptr<CudssSession> take_session(
      bool reuse, cudaStream_t stream, int64_t batch_size,
      cudaDataType_t value_type, double pivot_epsilon);
  void keep_session(std::unique_ptr<CudssSession> session) noexcept;
  const torch::Tensor& hs_positions() const { return hs_positions_; }
  const torch::Tensor& hs_diagonal_positions() const {
    return hs_diagonal_positions_;
  }
  const torch::Tensor& hs_diagonal_rows() const {
    return hs_diagonal_rows_;
  }
  const torch::Tensor& soc_starts() const { return soc_starts_; }
  const torch::Tensor& soc_dims() const { return soc_dims_; }
  const std::vector<torch::Tensor>& soc_group_starts() const {
    return soc_group_starts_;
  }
  const std::vector<int64_t>& soc_group_dims() const {
    return soc_group_dims_;
  }
  const std::vector<torch::Tensor>& soc_csr_positions() const {
    return soc_csr_positions_;
  }
  const std::vector<torch::Tensor>& soc_cone_slots() const {
    return soc_cone_slots_;
  }
  const std::vector<torch::Tensor>& soc_local_rows() const {
    return soc_local_rows_;
  }
  const std::vector<torch::Tensor>& soc_local_columns() const {
    return soc_local_columns_;
  }
  const torch::Tensor& full_row_offsets() const {
    return full_row_offsets_;
  }
  const torch::Tensor& full_column_indices() const {
    return full_column_indices_;
  }
  const torch::Tensor& full_value_positions() const {
    return full_value_positions_;
  }
  bool has_operator_metadata() const { return has_operator_metadata_; }
  const torch::Tensor& p_csr_positions() const { return p_csr_positions_; }
  const torch::Tensor& p_rows() const { return p_rows_; }
  const torch::Tensor& p_columns() const { return p_columns_; }
  const torch::Tensor& p_csr_row_offsets() const {
    return p_csr_row_offsets_;
  }
  const torch::Tensor& p_csr_columns() const { return p_csr_columns_; }
  const torch::Tensor& p_csr_source() const { return p_csr_source_; }
  const torch::Tensor& a_csr_positions() const { return a_csr_positions_; }
  const torch::Tensor& a_rows() const { return a_rows_; }
  const torch::Tensor& a_columns() const { return a_columns_; }
  const torch::Tensor& a_source() const { return a_source_; }
  const torch::Tensor& a_pattern_rows() const { return a_pattern_rows_; }
  const torch::Tensor& a_pattern_columns() const {
    return a_pattern_columns_;
  }
  const torch::Tensor& a_csr_row_offsets() const {
    return a_csr_row_offsets_;
  }
  const torch::Tensor& a_csr_source() const { return a_csr_source_; }
  const torch::Tensor& at_csr_row_offsets() const {
    return at_csr_row_offsets_;
  }
  const torch::Tensor& at_csr_source() const { return at_csr_source_; }

 private:
  // Fixed for a problem class; the solve tapes only read them.
  torch::Tensor row_offsets_;
  torch::Tensor column_indices_;
  int64_t dimension_;
  int64_t primal_dimension_;
  int64_t cone_dimension_;
  int64_t zero_dimension_;
  int64_t nonnegative_dimension_;
  int64_t cone_degree_;
  torch::Tensor hs_positions_;
  torch::Tensor hs_diagonal_positions_;
  torch::Tensor hs_diagonal_rows_;
  torch::Tensor soc_starts_;
  torch::Tensor soc_dims_;
  std::vector<torch::Tensor> soc_group_starts_;
  std::vector<int64_t> soc_group_dims_;
  std::vector<torch::Tensor> soc_csr_positions_;
  std::vector<torch::Tensor> soc_cone_slots_;
  std::vector<torch::Tensor> soc_local_rows_;
  std::vector<torch::Tensor> soc_local_columns_;
  torch::Tensor full_row_offsets_;
  torch::Tensor full_column_indices_;
  torch::Tensor full_value_positions_;
  bool has_operator_metadata_ = false;
  torch::Tensor p_csr_positions_, p_rows_, p_columns_;
  torch::Tensor p_csr_row_offsets_, p_csr_columns_, p_csr_source_;
  torch::Tensor a_csr_positions_, a_rows_, a_columns_, a_source_;
  torch::Tensor a_pattern_rows_, a_pattern_columns_;
  torch::Tensor a_csr_row_offsets_, a_csr_source_;
  torch::Tensor at_csr_row_offsets_, at_csr_source_;
  // Declared last: freed before the index tensors its CSR matrix points to.
  std::mutex session_mutex_;
  std::unique_ptr<CudssSession> idle_session_;
};

class SolveTape {
 public:
  SolveTape(std::shared_ptr<Program> program,
            torch::Tensor values,
            int64_t batch_size,
            int64_t refinement_steps,
            double pivot_epsilon,
            bool keep_session = false);

  SolveTape(const SolveTape&) = delete;
  SolveTape& operator=(const SolveTape&) = delete;
  // The session releases its cuDSS objects with their own device current,
  // so the tape may be dropped while another GPU is current.
  ~SolveTape() { retire(); }
  void factor();
  torch::Tensor solve(torch::Tensor rhs);
  void solve_into(const torch::Tensor& rhs, torch::Tensor solution);
  void solve_guarded_rhs_major(
      const torch::Tensor& rhs,
      torch::Tensor solution,
      torch::Tensor residual,
      torch::Tensor error,
      torch::Tensor active,
      torch::Tensor correction_rhs,
      torch::Tensor correction,
      torch::Tensor compact_correction_rhs,
      torch::Tensor compact_correction,
      torch::Tensor candidate,
      torch::Tensor candidate_residual,
      torch::Tensor candidate_error,
      torch::Tensor candidate_active,
      torch::Tensor control,
      int64_t max_steps,
      double tolerance,
      int64_t& correction_calls,
      int64_t& correction_rhs_count,
      bool row_scaled = false);
  void set_refinement(int64_t refinement_steps, double tolerance);
  py::dict stats() const;
  py::dict configure_hsd_problem(
      const torch::Tensor& p,
      const torch::Tensor& a_values,
      const torch::Tensor& q,
      const torch::Tensor& b,
      bool p_is_zero,
      int64_t equilibration_iterations,
      double epsilon);
  py::dict initialize_hsd(
      const torch::Tensor& q,
      const torch::Tensor& b,
      bool linear_program);
  py::dict forward_hsd(
      const torch::Tensor& p,
      const torch::Tensor& a_values,
      const torch::Tensor& q,
      const torch::Tensor& b,
      bool p_is_zero,
      const py::dict& options,
      bool prepare_backward);
  py::dict prepare_hsd(
      const CenteringSettings& settings, py::object probe = py::none(),
      const py::dict& routing = py::dict());
  py::dict backward_hsd(
      const torch::Tensor& dl_dx,
      int64_t cudss_refinement_steps,
      double cudss_refinement_tolerance,
      int64_t full_refinement_steps,
      double full_refinement_tolerance,
      bool return_dp);
  py::dict run_hsd_main(
      torch::Tensor x, torch::Tensor s, torch::Tensor z,
      torch::Tensor tau, torch::Tensor kap,
      const torch::Tensor& p, const torch::Tensor& a,
      const torch::Tensor& at, const torch::Tensor& a_rows,
      const torch::Tensor& a_cols, int64_t a_mode, bool p_is_zero,
      const torch::Tensor& q, const torch::Tensor& b,
      const torch::Tensor& equilibration_d,
      const torch::Tensor& equilibration_e,
      const torch::Tensor& cost_scale,
      const IpmSettings& settings);

 private:
  // program_ describes the original P/A operators throughout. Only the
  // factorization switches CSR patterns, once, after the IPM has finished.
  std::shared_ptr<Program> spectral_;
  std::vector<grakone::spectral::Frame> frames_;
  torch::Tensor original_values_, saved_rotated_;
  torch::Tensor work_, compact_, errors_, masks_, guard_control_;
  int64_t spectral_steps_ = 0;
  double spectral_tolerance_ = 0;
  int64_t spectral_refinement_rounds_ = 0;
  void enable_spectral(const py::dict& layout, int64_t steps,
                       double tolerance, double pivot_epsilon);
  void solve_prepared(torch::Tensor rhs, torch::Tensor solution,
                      bool refine = false);
  torch::Tensor hsd_px(const torch::Tensor& value) const;
  void apply_hsd_p(
      torch::Tensor output,
      const torch::Tensor& input) const;
  torch::Tensor hsd_ax(const torch::Tensor& value) const;
  torch::Tensor hsd_atz(const torch::Tensor& value) const;
  void apply_hsd_a(
      torch::Tensor output,
      const torch::Tensor& input,
      bool transpose) const;
  torch::Tensor solve_standard(const torch::Tensor& rhs);
  torch::Tensor solve_guarded_standard(
      const torch::Tensor& rhs,
      const torch::Tensor& full_row_ptr,
      const torch::Tensor& full_col_idx,
      const torch::Tensor& full_value_pos,
      int64_t max_steps, double tolerance,
      int64_t& correction_calls, int64_t& correction_rhs);
  void create(int64_t refinement_steps, double pivot_epsilon);
  void execute(cudssPhase_t phase, const DenseDescriptors& dense,
               const char* operation);
  DenseDescriptors& descriptors(int64_t nrhs);
  void retire() noexcept;

  // Every cuDSS call on the session goes through here: one failure and the
  // session is freed with this tape instead of being handed on.
  void cudss(cudssStatus_t status, const char* operation) {
    if (status != CUDSS_STATUS_SUCCESS) session_reusable_ = false;
    check_cudss(status, operation);
  }

  std::shared_ptr<Program> program_;
  torch::Tensor row_offsets_;
  torch::Tensor column_indices_;
  torch::Tensor values_;
  torch::Tensor analysis_rhs_;
  torch::Tensor analysis_solution_;
  int64_t dimension_;
  int64_t batch_size_;
  int device_index_;
  cudaDataType_t value_type_;
  std::unique_ptr<CudssSession> session_;
  std::shared_ptr<Program> session_pattern_;
  bool session_reusable_ = false;
  bool keep_session_ = false;
  int64_t analyses_ = 0;
  bool factored_ = false;
  int64_t factorizations_ = 0;
  int64_t solves_ = 0;
  int64_t solved_rhs_ = 0;

  // What the main loop leaves for the centering and the backward pass, and
  // what the centering leaves for the backward pass.
  torch::Tensor hsd_p_, hsd_a_, hsd_at_, hsd_a_rows_, hsd_a_cols_;
  torch::Tensor hsd_a_csr_, hsd_at_csr_;
  int64_t hsd_a_mode_ = -1;
  bool hsd_p_is_zero_ = false;
  bool hsd_canonical_operator_ = false;
  torch::Tensor hsd_q_, hsd_b_, hsd_d_, hsd_e_, hsd_c_;
  torch::Tensor hsd_original_q_, hsd_original_b_;
  torch::Tensor hsd_hs_diag_csr_pos_, hsd_hs_diag_rows_;
  std::vector<torch::Tensor> hsd_soc_group_starts_;
  std::vector<int64_t> hsd_soc_group_dims_;
  std::vector<torch::Tensor> hsd_soc_csr_pos_;
  std::vector<torch::Tensor> hsd_soc_cone_slot_;
  std::vector<torch::Tensor> hsd_soc_local_row_;
  std::vector<torch::Tensor> hsd_soc_local_col_;
  torch::Tensor hsd_all_soc_starts_, hsd_all_soc_dims_;
  torch::Tensor hsd_full_row_ptr_, hsd_full_col_idx_, hsd_full_value_pos_;
  int64_t hsd_zero_dim_ = 0;
  int64_t hsd_nonnegative_dim_ = 0;
  int64_t hsd_cone_degree_ = 0;
  double hsd_epsilon_ = 0.0;
  torch::Tensor hsd_terminal_x_, hsd_terminal_s_, hsd_terminal_z_;
  torch::Tensor hsd_terminal_tau_, hsd_terminal_kap_;
  torch::Tensor hsd_seed_x_, hsd_seed_s_, hsd_seed_z_;
  torch::Tensor hsd_seed_tau_, hsd_seed_kap_;
  torch::Tensor hsd_seed_score_, hsd_seed_centrality_;
  torch::Tensor hsd_seed_mu_original_;
  torch::Tensor hsd_prepared_x_, hsd_prepared_s_, hsd_prepared_z_;
  torch::Tensor hsd_prepared_tau_, hsd_prepared_kap_;
  torch::Tensor hsd_target_mu_h_, hsd_beta_, hsd_h_tau_;
  torch::Tensor hsd_final_hs_nn_;
  std::vector<torch::Tensor> hsd_final_soc_eta_;
  std::vector<torch::Tensor> hsd_final_soc_w_;
  std::vector<torch::Tensor> hsd_final_soc_lam_;
  torch::Tensor hsd_ray_gx0_, hsd_ray_gz0_, hsd_ray_gt0_;
  torch::Tensor hsd_adjoint_p_, hsd_adjoint_a_;
  torch::Tensor hsd_adjoint_d_, hsd_adjoint_t_;
  bool hsd_main_ready_ = false;
  bool hsd_prepared_ = false;
  bool hsd_backward_consumed_ = false;
};

}  // namespace grakone
