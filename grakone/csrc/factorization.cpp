// Factorization and solves of a solve tape, with their refinement.

#include "kernels.hpp"
#include "solver.hpp"

namespace grakone {


// The first factorization of every tape is a complete numerical
// factorization, also on a session another tape used before: only the
// symbolic analysis and the storage carry over, never pivots or factors.
void SolveTape::factor() {
  c10::cuda::CUDAGuard guard(device_index_);
  const auto phase = factored_ ? CUDSS_PHASE_REFACTORIZATION
                               : CUDSS_PHASE_FACTORIZATION;
  execute(phase, descriptors(1),
          factored_ ? "cudss refactorization" : "cudss factorization");
  factored_ = true;
  ++factorizations_;
}


// RHS layout is (batch,nrhs,n), contiguous.  Each batch member therefore
// stores nrhs column-major vectors consecutively, matching cuDSS UBATCH.
torch::Tensor SolveTape::solve(torch::Tensor rhs) {
  TORCH_CHECK(factored_, "cuDSS solve requires factor() first");
  TORCH_CHECK(rhs.is_cuda() && rhs.get_device() == device_index_,
              "rhs must be on the cuDSS CUDA device");
  TORCH_CHECK(rhs.scalar_type() == values_.scalar_type(),
              "rhs dtype must match KKT values");
  TORCH_CHECK(rhs.is_contiguous(),
              "rhs must use contiguous (batch,nrhs,n) storage");
  TORCH_CHECK(rhs.dim() == 3 && rhs.size(0) == batch_size_ &&
                  rhs.size(2) == dimension_,
              "rhs must have shape (batch_size,nrhs,dimension)");
  const int64_t nrhs = rhs.size(1);
  TORCH_CHECK(nrhs > 0, "nrhs must be positive");

  c10::cuda::CUDAGuard guard(device_index_);
  auto solution = torch::empty_like(rhs);
  solve_into(rhs, solution);
  return solution;
}


void SolveTape::solve_into(const torch::Tensor& rhs, torch::Tensor solution) {
  TORCH_CHECK(factored_, "cuDSS solve requires factor() first");
  TORCH_CHECK(rhs.is_cuda() && rhs.get_device() == device_index_ &&
                  solution.is_cuda() &&
                  solution.get_device() == device_index_,
              "rhs/solution must use the cuDSS CUDA device");
  TORCH_CHECK(rhs.scalar_type() == values_.scalar_type() &&
                  solution.scalar_type() == values_.scalar_type(),
              "rhs/solution dtype must match KKT values");
  TORCH_CHECK(rhs.is_contiguous() && solution.is_contiguous(),
              "rhs/solution must use contiguous (batch,nrhs,n) storage");
  TORCH_CHECK(rhs.sizes() == solution.sizes() && rhs.dim() == 3 &&
                  rhs.size(0) == batch_size_ &&
                  rhs.size(2) == dimension_,
              "rhs/solution must have matching (batch,nrhs,dimension) "
              "shape");
  const int64_t nrhs = rhs.size(1);
  TORCH_CHECK(nrhs > 0, "nrhs must be positive");

  c10::cuda::CUDAGuard guard(device_index_);
  auto& dense = descriptors(nrhs);
  cudss(cudssMatrixSetValues(
            dense.rhs, const_cast<void*>(rhs.data_ptr())),
        "cudss set rhs values");
  cudss(cudssMatrixSetValues(dense.solution, solution.data_ptr()),
        "cudss set solution values");
  execute(CUDSS_PHASE_SOLVE, dense, "cudss solve");
  ++solves_;
  solved_rhs_ += nrhs;
}


void SolveTape::solve_guarded_rhs_major(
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
    bool row_scaled) {
  solve_into(rhs, solution);
  if (max_steps <= 0) return;
  const auto& pattern = spectral_ ? spectral_ : program_;
  int active_columns = guarded_residual_rhs_major(
      values_, pattern->full_row_offsets(),
      pattern->full_column_indices(), pattern->full_value_positions(),
      rhs, solution, residual, error, active, control, tolerance, true,
      row_scaled);
  for (int64_t step = 0; step < max_steps && active_columns != 0; ++step) {
    const bool one_active_column = rhs.size(1) > 1 &&
        (active_columns & (active_columns - 1)) == 0;
    const int64_t selected_rhs = one_active_column
        ? static_cast<int64_t>(__builtin_ctz(active_columns)) : -1;
    if (one_active_column) {
      mask_selected_rhs_major(
          compact_correction_rhs, residual, active, selected_rhs);
      solve_into(compact_correction_rhs, compact_correction);
      add_selected_rhs_major(
          candidate, solution, compact_correction, selected_rhs);
    } else {
      mask_rhs_major(correction_rhs, residual, active);
      solve_into(correction_rhs, correction);
      add_rhs_major(candidate, solution, correction);
    }
    ++correction_calls;
    correction_rhs_count += one_active_column ? 1 : rhs.size(1);
    guarded_residual_rhs_major(
        values_, pattern->full_row_offsets(),
        pattern->full_column_indices(), pattern->full_value_positions(),
        rhs, candidate, candidate_residual, candidate_error,
        candidate_active, control, tolerance, false, row_scaled);
    active_columns = accept_guarded_candidate(
        solution, residual, error, active, candidate,
        candidate_residual, candidate_error, candidate_active, control);
  }
}


void SolveTape::set_refinement(int64_t refinement_steps, double tolerance) {
  TORCH_CHECK(refinement_steps >= 0,
              "refinement_steps must be nonnegative");
  TORCH_CHECK(tolerance >= 0.0,
              "refinement tolerance must be nonnegative");
  int value = static_cast<int>(refinement_steps);
  cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_IR_N_STEPS,
                       &value, sizeof(value)),
        "cudss set refinement steps");
  cudss(cudssConfigSet(session_->config, CUDSS_CONFIG_IR_TOL,
                       &tolerance, sizeof(tolerance)),
        "cudss set refinement tolerance");
}


py::dict SolveTape::stats() const {
  py::dict result;
  result["numeric_factorizations"] = factorizations_;
  result["solve_api_calls"] = solves_;
  result["solve_rhs"] = solved_rhs_;
  result["factored"] = factored_;
  result["spectral_soc"] = bool(spectral_);
  result["spectral_rows"] = spectral_ ? batch_size_ : 0;
  result["spectral_refinement_rounds"] = spectral_refinement_rounds_;
  result["cudss_version"] = CUDSS_VERSION;
  // Analyses this tape ran itself: 0 when every pattern it used had been
  // left behind by an earlier call.
  result["symbolic_analyses"] = analyses_;
  result["analysis_device_mib"] = session_
      ? static_cast<double>(session_->device_bytes) / 1048576.0 : 0.0;
  return result;
}


void SolveTape::enable_spectral(const py::dict& layout, int64_t steps,
                                double tolerance, double pivot_epsilon) {
  TORCH_CHECK(steps >= 0 && std::isfinite(tolerance) && tolerance >= 0.0,
              "Invalid spectral refinement steps or tolerance");
  c10::cuda::CUDAGuard guard(device_index_);
  spectral_ = layout["program"].cast<std::shared_ptr<Program>>();
  const auto n = program_->primal_dimension(), m = program_->cone_dimension();
  TORCH_CHECK(spectral_->primal_dimension() == n && spectral_->cone_dimension() == m
              && spectral_->device_index() == device_index_ &&
              spectral_->hs_diagonal_positions().numel() == m,
              "Incompatible spectral KKT pattern");
  auto panels = layout["panels"].cast<py::list>();
  TORCH_CHECK(panels.size() == hsd_soc_group_starts_.size(),
              "Expected one spectral panel per SOC dimension");
  auto opts = values_.options();
  const int64_t B = batch_size_;
  auto index = [&](py::handle handle) {
    auto tensor = handle.cast<torch::Tensor>();
    TORCH_CHECK(tensor.device() == values_.device() && tensor.is_contiguous() &&
                tensor.scalar_type() == torch::kLong, "Invalid spectral index tensor");
    return tensor;
  };
  for (size_t j = 0; j < panels.size(); ++j) {
    auto panel = panels[j].cast<py::tuple>();
    auto starts = hsd_soc_group_starts_[j];
    const auto d = hsd_soc_group_dims_[j];
    auto slots = index(panel[0]), src = index(panel[1]), dst = index(panel[2]);
    TORCH_CHECK(d >= 2 && slots.numel()*d == src.numel() && dst.numel() == src.numel(),
                "Invalid spectral panel size");
    auto axis = torch::empty({B, starts.numel(), d}, opts);
    frames_.push_back({starts, slots, src, dst, axis, torch::empty_like(axis)});
  }

  // The main loop's factors are not needed again. Its analysis goes back
  // to the ordinary pattern; the rotated one is reused the same way.
  retire();
  factored_ = false;
  original_values_ = values_;
  row_offsets_ = spectral_->row_offsets();
  column_indices_ = spectral_->column_indices();
  hsd_hs_diag_csr_pos_ = spectral_->hs_diagonal_positions();
  hsd_hs_diag_rows_ = spectral_->hs_diagonal_rows();
  values_ = torch::empty({B, column_indices_.numel()}, opts);
  values_.index_copy_(1, index(layout["fixed_dst"]),
                      original_values_.index_select(1, index(layout["fixed_src"])));
  create(0, pivot_epsilon);
  saved_rotated_ = torch::empty({B, 2, m}, opts);
  spectral_steps_ = steps;
  spectral_tolerance_ = tolerance;
  if (steps > 0) {
    work_ = torch::empty({5, B*2, dimension_}, opts);
    compact_ = torch::empty({2, B, 1, dimension_}, opts);
    errors_ = torch::empty({2, B*2}, opts);
    masks_ = torch::empty({2, B*2}, opts.dtype(torch::kBool));
    guard_control_ = torch::empty({1}, opts.dtype(torch::kInt32));
  }
}


// `rhs` is overwritten; the callers write it anew before every solve. The
// solves of the centering go without `refine`: its loop checks the residual of
// every step itself. `refine` adds corrections of K that are kept only if they
// lower the residual. The rows of a rotated SOC differ in size by many orders
// of magnitude, so each row is tested against the size of its own terms: the
// large ones would never meet one absolute bound for all rows, and every solve
// would run all its corrections.
void SolveTape::solve_prepared(torch::Tensor rhs, torch::Tensor solution,
                               bool refine) {
  if (!spectral_) return solve_into(rhs, solution);
  const int64_t b = batch_size_, k = rhs.size(1);
  TORCH_CHECK(k == 1 || k == 2, "Expected one or two HSD RHS");
  for (const auto& frame : frames_) frame.transform(rhs, saved_rotated_, false);
  if (refine && spectral_steps_ > 0) {
    auto vec = [&](int i) {
      return work_[i].narrow(0, 0, b*k).view_as(rhs);
    };
    auto scalar = [&](const torch::Tensor& buffer, int i) {
      return buffer[i].narrow(0, 0, b*k).view({b, k});
    };
    int64_t calls = 0, count = 0;
    solve_guarded_rhs_major(
        rhs, solution, vec(0), scalar(errors_,0), scalar(masks_,0),
        vec(1), vec(2), compact_[0], compact_[1], vec(3), vec(4),
        scalar(errors_,1), scalar(masks_,1), guard_control_, spectral_steps_,
        spectral_tolerance_, calls, count, true);
    spectral_refinement_rounds_ += calls;
  } else {
    solve_into(rhs, solution);
  }
  for (const auto& frame : frames_) frame.transform(solution, saved_rotated_, true);
}


torch::Tensor SolveTape::solve_standard(const torch::Tensor& rhs) {
  if (rhs.dim() == 2) {
    return solve(rhs.contiguous().unsqueeze(1)).squeeze(1);
  }
  auto rhs_major = rhs.transpose(1, 2).contiguous();
  return solve(rhs_major).transpose(1, 2).contiguous();
}


torch::Tensor SolveTape::solve_guarded_standard(
    const torch::Tensor& rhs,
    const torch::Tensor& full_row_ptr,
    const torch::Tensor& full_col_idx,
    const torch::Tensor& full_value_pos,
    int64_t max_steps, double tolerance,
    int64_t& correction_calls, int64_t& correction_rhs) {
  auto initial = solve_standard(rhs);
  if (max_steps <= 0) return initial;

  const bool squeeze = rhs.dim() == 2;
  auto right_hand_side = squeeze ? rhs.unsqueeze(2) : rhs;
  auto solution = squeeze ? initial.unsqueeze(2) : initial;
  auto residual_and_error = guarded_residual(
      values_, full_row_ptr, full_col_idx, full_value_pos,
      right_hand_side.contiguous(), solution.contiguous());
  auto residual = residual_and_error[0];
  auto error = residual_and_error[1];
  auto threshold = 1e-12 + tolerance *
      right_hand_side.abs().amax(1);
  auto active = torch::isfinite(error) & (error > threshold);

  for (int64_t step = 0; step < max_steps; ++step) {
    if (!active.any().item<bool>()) break;
    auto correction_input = torch::where(
        active.unsqueeze(1), residual, torch::zeros_like(residual));
    auto correction = solve_standard(correction_input);
    ++correction_calls;
    correction_rhs += solution.size(2);
    auto candidate = solution + correction;
    auto candidate_result = guarded_residual(
        values_, full_row_ptr, full_col_idx, full_value_pos,
        right_hand_side.contiguous(), candidate.contiguous());
    auto candidate_residual = candidate_result[0];
    auto candidate_error = candidate_result[1];
    auto improved = active & torch::isfinite(candidate_error) &
                    (candidate_error < error);
    solution = torch::where(
        improved.unsqueeze(1), candidate, solution);
    residual = torch::where(
        improved.unsqueeze(1), candidate_residual, residual);
    error = torch::where(improved, candidate_error, error);
    active = improved & (error > threshold);
  }
  return squeeze ? solution.squeeze(2) : solution;
}

}  // namespace grakone
