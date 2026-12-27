// The structural data of a problem class, shared by its solve tapes.

#include "kernels.hpp"
#include "solver.hpp"

namespace grakone {

Program::Program(torch::Tensor row_offsets,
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
                 py::dict operator_metadata)
    : row_offsets_(std::move(row_offsets)),
      column_indices_(std::move(column_indices)),
      dimension_(dimension),
      primal_dimension_(primal_dimension),
      cone_dimension_(cone_dimension),
      zero_dimension_(zero_dimension),
      nonnegative_dimension_(nonnegative_dimension),
      cone_degree_(cone_degree),
      hs_positions_(std::move(hs_positions)),
      hs_diagonal_positions_(std::move(hs_diagonal_positions)),
      hs_diagonal_rows_(std::move(hs_diagonal_rows)),
      soc_starts_(std::move(soc_starts)),
      soc_dims_(std::move(soc_dims)),
      soc_group_starts_(std::move(soc_group_starts)),
      soc_group_dims_(std::move(soc_group_dims)),
      soc_csr_positions_(std::move(soc_csr_positions)),
      soc_cone_slots_(std::move(soc_cone_slots)),
      soc_local_rows_(std::move(soc_local_rows)),
      soc_local_columns_(std::move(soc_local_columns)),
      full_row_offsets_(std::move(full_row_offsets)),
      full_column_indices_(std::move(full_column_indices)),
      full_value_positions_(std::move(full_value_positions)) {
  TORCH_CHECK(row_offsets_.is_cuda(),
              "row_offsets must be a CUDA tensor");
  TORCH_CHECK(column_indices_.is_cuda(),
              "column_indices must be a CUDA tensor");
  TORCH_CHECK(row_offsets_.is_contiguous(),
              "row_offsets must be contiguous");
  TORCH_CHECK(column_indices_.is_contiguous(),
              "column_indices must be contiguous");
  TORCH_CHECK(row_offsets_.scalar_type() == torch::kInt32,
              "row_offsets must use int32");
  TORCH_CHECK(column_indices_.scalar_type() == torch::kInt32,
              "column_indices must use int32");
  TORCH_CHECK(row_offsets_.get_device() == column_indices_.get_device(),
              "program tensors must use one CUDA device");
  TORCH_CHECK(dimension_ > 0, "dimension must be positive");
  TORCH_CHECK(primal_dimension_ > 0 && cone_dimension_ >= 0 &&
                  primal_dimension_ + cone_dimension_ == dimension_,
              "program dimensions are inconsistent");
  TORCH_CHECK(zero_dimension_ >= 0 && nonnegative_dimension_ >= 0 &&
                  zero_dimension_ + nonnegative_dimension_ <=
                      cone_dimension_,
              "program cone dimensions are inconsistent");
  TORCH_CHECK(cone_degree_ >= 0, "cone degree must be nonnegative");
  TORCH_CHECK(row_offsets_.numel() == dimension_ + 1,
              "row_offsets length does not match dimension");
  for (const auto& tensor : {hs_positions_, hs_diagonal_positions_,
                             hs_diagonal_rows_, soc_starts_, soc_dims_}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous(),
                "program metadata must be contiguous CUDA tensors");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt64,
                "program metadata must use int64");
    TORCH_CHECK(tensor.get_device() == device_index(),
                "program metadata must use one CUDA device");
  }
  TORCH_CHECK(soc_starts_.numel() == soc_dims_.numel(),
              "SOC starts/dims lengths differ");
  TORCH_CHECK(hs_diagonal_positions_.numel() ==
                  hs_diagonal_rows_.numel(),
              "H diagonal position/row lengths differ");
  const size_t group_count = soc_group_starts_.size();
  TORCH_CHECK(group_count == soc_group_dims_.size() &&
                  group_count == soc_csr_positions_.size() &&
                  group_count == soc_cone_slots_.size() &&
                  group_count == soc_local_rows_.size() &&
                  group_count == soc_local_columns_.size(),
              "SOC group metadata lengths differ");
  for (size_t group = 0; group < group_count; ++group) {
    const auto& starts = soc_group_starts_[group];
    TORCH_CHECK(starts.is_cuda() && starts.is_contiguous() &&
                    starts.scalar_type() == torch::kInt64 &&
                    starts.get_device() == device_index(),
                "SOC group starts must be contiguous int64 CUDA tensors");
    TORCH_CHECK(soc_group_dims_[group] > 0,
                "SOC group dimensions must be positive");
    const auto entries = soc_csr_positions_[group].numel();
    for (const auto& tensor : {soc_csr_positions_[group],
                               soc_cone_slots_[group],
                               soc_local_rows_[group],
                               soc_local_columns_[group]}) {
      TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                      tensor.scalar_type() == torch::kInt64 &&
                      tensor.get_device() == device_index(),
                  "SOC KKT maps must be contiguous int64 CUDA tensors");
      TORCH_CHECK(tensor.numel() == entries,
                  "SOC KKT map lengths differ");
    }
  }
  for (const auto& tensor : {full_row_offsets_, full_column_indices_,
                             full_value_positions_}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                    tensor.scalar_type() == torch::kInt32 &&
                    tensor.get_device() == device_index(),
                "full KKT adjacency must use contiguous int32 CUDA tensors");
  }
  TORCH_CHECK(full_row_offsets_.numel() == 0 ||
                  full_row_offsets_.numel() == dimension_ + 1,
              "full KKT row offsets length does not match dimension");
  TORCH_CHECK(full_column_indices_.numel() ==
                  full_value_positions_.numel(),
              "full KKT adjacency/value map lengths differ");

  if (!operator_metadata.empty()) {
    auto get = [&](const char* name) {
      TORCH_CHECK(operator_metadata.contains(name),
                  "operator metadata is missing '", name, "'");
      return operator_metadata[name].cast<torch::Tensor>();
    };
    p_csr_positions_ = get("p_csr_positions");
    p_rows_ = get("p_rows");
    p_columns_ = get("p_columns");
    p_csr_row_offsets_ = get("p_csr_row_offsets");
    p_csr_columns_ = get("p_csr_columns");
    p_csr_source_ = get("p_csr_source");
    a_csr_positions_ = get("a_csr_positions");
    a_rows_ = get("a_rows");
    a_columns_ = get("a_columns");
    a_source_ = get("a_source");
    a_pattern_rows_ = get("a_pattern_rows");
    a_pattern_columns_ = get("a_pattern_columns");
    a_csr_row_offsets_ = get("a_csr_row_offsets");
    a_csr_source_ = get("a_csr_source");
    at_csr_row_offsets_ = get("at_csr_row_offsets");
    at_csr_source_ = get("at_csr_source");
    for (const auto& tensor : {
             p_csr_positions_, p_rows_, p_columns_,
             p_csr_row_offsets_, p_csr_columns_, p_csr_source_,
             a_csr_positions_,
             a_rows_, a_columns_, a_source_, a_pattern_rows_,
             a_pattern_columns_, a_csr_row_offsets_, a_csr_source_,
             at_csr_row_offsets_, at_csr_source_}) {
      TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() &&
                      tensor.scalar_type() == torch::kInt64 &&
                      tensor.get_device() == device_index(),
                  "sparse operator maps must be contiguous int64 "
                  "CUDA tensors on the program device");
    }
    TORCH_CHECK(p_csr_positions_.numel() == p_rows_.numel() &&
                    p_rows_.numel() == p_columns_.numel(),
                "P assembly map lengths differ");
    TORCH_CHECK(p_csr_row_offsets_.numel() == primal_dimension_ + 1 &&
                    p_csr_columns_.numel() == p_csr_source_.numel(),
                "P sparse matvec map lengths differ");
    TORCH_CHECK(a_csr_positions_.numel() == a_rows_.numel() &&
                    a_rows_.numel() == a_columns_.numel() &&
                    a_columns_.numel() == a_source_.numel(),
                "A assembly map lengths differ");
    TORCH_CHECK(a_pattern_rows_.numel() == a_pattern_columns_.numel(),
                "A sparse pattern coordinate lengths differ");
    TORCH_CHECK(a_csr_row_offsets_.numel() == cone_dimension_ + 1,
                "A CSR row offsets length does not match cone dimension");
    TORCH_CHECK(at_csr_row_offsets_.numel() == primal_dimension_ + 1,
                "A transpose CSR row offsets length does not match primal "
                "dimension");
    has_operator_metadata_ = true;
  }
}


// A finished solve tape may leave its cuDSS session here so that the next
// tape on this pattern skips the symbolic analysis. Only one is kept: a
// request it does not fit, or one without reuse, frees it before the caller
// builds another.
std::unique_ptr<CudssSession> Program::take_session(
    bool reuse, cudaStream_t stream, int64_t batch_size,
    cudaDataType_t value_type, double pivot_epsilon) {
  std::unique_ptr<CudssSession> session;
  {
    std::lock_guard<std::mutex> lock(session_mutex_);
    session = std::move(idle_session_);
  }
  if (session && (!reuse || session->stream != stream ||
                  session->batch_size != batch_size ||
                  session->value_type != value_type ||
                  session->pivot_epsilon != pivot_epsilon)) {
    session.reset();
  }
  return session;
}


void Program::keep_session(std::unique_ptr<CudssSession> session) noexcept {
  try {
    std::lock_guard<std::mutex> lock(session_mutex_);
    std::swap(idle_session_, session);
  } catch (...) {
  }
  // The displaced (or unstored) session is freed here, outside the lock.
}

std::shared_ptr<SolveTape> Program::create_tape(
    torch::Tensor values, int64_t batch_size,
    int64_t refinement_steps, double pivot_epsilon) {
  return std::make_shared<SolveTape>(
      shared_from_this(), std::move(values), batch_size,
      refinement_steps, pivot_epsilon);
}

py::tuple Program::forward_hsd(
    const torch::Tensor& p,
    const torch::Tensor& a_values,
    const torch::Tensor& q,
    const torch::Tensor& b,
    bool p_is_zero,
    const py::dict& options,
    bool prepare_backward) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 2,
              "Program.forward_hsd expects contiguous batched CUDA q");
  TORCH_CHECK(q.size(1) == primal_dimension_,
              "q dimension does not match Program");
  const int64_t batch_size = q.size(0);
  int64_t refinement_steps = 0;
  double pivot_epsilon = 1e-12;
  if (options.contains("cudss_refinement_steps")) {
    refinement_steps = options["cudss_refinement_steps"].cast<int64_t>();
  }
  if (options.contains("pivot_epsilon")) {
    pivot_epsilon = options["pivot_epsilon"].cast<double>();
  }
  const bool keep_analysis = options.contains("keep_analysis") &&
                             options["keep_analysis"].cast<bool>();
  auto values = torch::empty(
      {batch_size, column_indices_.numel()}, q.options());
  auto tape = std::make_shared<SolveTape>(
      shared_from_this(), std::move(values), batch_size, refinement_steps,
      pivot_epsilon, keep_analysis);
  auto result = tape->forward_hsd(
      p, a_values, q, b, p_is_zero, options, prepare_backward);
  return py::make_tuple(std::move(result), std::move(tape));
}

}  // namespace grakone
