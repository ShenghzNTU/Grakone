// The backward pass of a prepared tape.

#include "kernels.hpp"
#include "solver.hpp"

namespace grakone {


py::dict SolveTape::backward_hsd(
    const torch::Tensor& dl_dx,
    int64_t cudss_refinement_steps,
    double cudss_refinement_tolerance,
    int64_t full_refinement_steps,
    double full_refinement_tolerance,
    bool return_dp) {
  TORCH_CHECK(hsd_prepared_,
              "HSD backward requires completed preparation");
  TORCH_CHECK(!hsd_backward_consumed_,
              "HSD solve tape supports one backward call");
  TORCH_CHECK(dl_dx.is_cuda() && dl_dx.is_contiguous(),
              "HSD output gradient must be contiguous CUDA data");
  TORCH_CHECK(dl_dx.dim() == 2 && dl_dx.size(0) == batch_size_ &&
                  dl_dx.size(1) == program_->primal_dimension(),
              "HSD output gradient shape is inconsistent");
  TORCH_CHECK(cudss_refinement_steps >= 0 &&
                  cudss_refinement_tolerance >= 0.0 &&
                  full_refinement_steps >= 0 &&
                  full_refinement_tolerance >= 0.0,
              "HSD backward refinement settings are invalid");

  c10::cuda::CUDAGuard guard(device_index_);
  set_refinement(cudss_refinement_steps, cudss_refinement_tolerance);
  const int64_t B = batch_size_;
  const int64_t n = program_->primal_dimension();
  const int64_t m = program_->cone_dimension();
  const int64_t nm = n + m;
  const int64_t nz = hsd_zero_dim_;
  const int64_t nl = hsd_nonnegative_dim_;
  auto options = values_.options();
  const bool sparse_operator =
      hsd_canonical_operator_ && hsd_a_mode_ == 3 &&
      program_->has_operator_metadata();

  auto apply_p = [&](torch::Tensor output, const torch::Tensor& input) {
    if (sparse_operator) {
      apply_hsd_p(output, input);
    } else {
      output.copy_(hsd_px(input));
    }
  };
  auto apply_a = [&](torch::Tensor output, const torch::Tensor& input) {
    if (sparse_operator) {
      apply_hsd_a(output, input, false);
    } else {
      output.copy_(hsd_ax(input));
    }
  };
  auto apply_at = [&](torch::Tensor output, const torch::Tensor& input) {
    if (sparse_operator) {
      apply_hsd_a(output, input, true);
    } else {
      output.copy_(hsd_atz(input));
    }
  };
  auto apply_h = [&](torch::Tensor output, const torch::Tensor& input) {
    hsd_apply_diagonal_h(
        output, input, hsd_final_hs_nn_, nz, nl);
    for (size_t group = 0; group < hsd_final_soc_eta_.size(); ++group) {
      soc_apply_h(
          output, input, hsd_soc_group_starts_[group],
          hsd_final_soc_eta_[group], hsd_final_soc_w_[group], 1.0);
    }
  };

  struct Adjoint {
    torch::Tensor x, z, s, t, k, hs;
  };
  auto allocate_adjoint = [&]() {
    return Adjoint{
        torch::empty({B, n}, options), torch::empty({B, m}, options),
        torch::empty({B, m}, options), torch::empty({B}, options),
        torch::empty({B}, options),
        spectral_ ? torch::empty({B, m}, options) : torch::Tensor()};
  };
  auto dl_internal = dl_dx.scalar_type() == values_.scalar_type()
      ? dl_dx : dl_dx.to(values_.scalar_type());
  auto rhs = allocate_adjoint();
  hsd_adjoint_initial_rhs(
      dl_internal, hsd_d_, hsd_prepared_x_, hsd_prepared_tau_,
      rhs.x, rhs.z, rhs.s, rhs.t, rhs.k);

  auto packed_rhs = torch::empty({B, 2, nm}, options);
  auto packed_solution = torch::empty_like(packed_rhs);
  auto correction_rhs = torch::empty({B, 1, nm}, options);
  auto correction_solution = torch::empty_like(correction_rhs);
  auto border_solution = torch::empty({B, nm}, options);
  bool border_ready = false;
  auto h_workspace = torch::empty({B, m}, options);
  const double tiny = values_.scalar_type() == torch::kFloat64
      ? std::numeric_limits<double>::epsilon() * 100.0
      : std::numeric_limits<float>::epsilon() * 100.0;
  auto solve_adjoint = [&](const Adjoint& source, Adjoint& destination) {
    apply_h(h_workspace, source.s);
    auto& solve_rhs = border_ready ? correction_rhs : packed_rhs;
    auto& solve_solution = border_ready
        ? correction_solution : packed_solution;
    hsd_adjoint_pack_rhs(
        solve_rhs, source.x, source.z, h_workspace,
        hsd_adjoint_p_, hsd_b_);
    // The first solve carries the whole adjoint and the border column that
    // every later correction reuses, so it is refined in the coordinates K
    // was factorized in. Corrections are small; the outer residual below,
    // which is exact in every cone direction, accepts or rejects them.
    solve_prepared(solve_rhs, solve_solution, !border_ready);
    if (!border_ready) {
      border_solution.copy_(packed_solution.select(1, 1));
      border_ready = true;
    }
    hsd_adjoint_recover(
        solve_solution, border_solution,
        hsd_adjoint_a_, hsd_adjoint_d_, hsd_h_tau_,
        hsd_adjoint_t_, hsd_prepared_tau_, hsd_prepared_kap_, hsd_beta_,
        source.s, source.t, source.k, destination.x, destination.z,
        destination.t, destination.s, destination.k, tiny);
    if (spectral_) {
      // H*l4 = H*source.s - H*l2, computed in the rotated coordinates. After
      // rotating back, the component along the smallest eigenvalue would be
      // lost to rounding.
      hsd_apply_diagonal_h(destination.hs, destination.s,
                               hsd_final_hs_nn_, nz, nl);
      destination.hs.slice(1, nz+nl).copy_(h_workspace.slice(1, nz+nl));
      for (const auto& frame : frames_)
        frame.subtract_h(destination.hs, saved_rotated_, destination.t);
    }
  };

  auto lambda = allocate_adjoint();
  solve_adjoint(rhs, lambda);

  auto px_l1 = torch::empty({B, n}, options);
  auto at_l2 = torch::empty({B, n}, options);
  auto ax_l1 = torch::empty({B, m}, options);
  auto h_l4 = torch::empty({B, m}, options);
  auto residual = allocate_adjoint();
  auto candidate_residual = allocate_adjoint();
  auto relative = torch::empty({B}, options);
  auto candidate_relative = torch::empty({B}, options);
  auto active = torch::empty({B}, options.dtype(torch::kBool));
  auto control = torch::empty({1}, options.dtype(torch::kInt32));
  auto compute_residual = [&](const Adjoint& value,
                              Adjoint& output,
                              torch::Tensor relative_output) {
    apply_p(px_l1, value.x);
    apply_at(at_l2, value.z);
    apply_a(ax_l1, value.x);
    if (!spectral_) apply_h(h_l4, value.s);
    hsd_adjoint_residual(
        rhs.x, rhs.z, rhs.s, rhs.t, rhs.k,
        value.x, value.z, value.t, value.s, value.k,
        px_l1, at_l2, ax_l1, spectral_ ? value.hs : h_l4, hsd_adjoint_p_, hsd_adjoint_a_,
        hsd_adjoint_d_, hsd_adjoint_t_, hsd_h_tau_, hsd_b_,
        hsd_prepared_tau_, hsd_prepared_kap_, hsd_beta_,
        output.x, output.z, output.s, output.t, output.k,
        relative_output);
  };

  auto correction = allocate_adjoint();
  auto candidate = allocate_adjoint();
  int64_t refinement_used = 0;
  compute_residual(lambda, residual, relative);
  for (int64_t step = 0; step < full_refinement_steps; ++step) {
    if (!hsd_adjoint_active(
            relative, active, control, full_refinement_tolerance)) {
      break;
    }
    solve_adjoint(residual, correction);
    hsd_adjoint_add(
        candidate.x, candidate.z, candidate.s, candidate.t, candidate.k,
        lambda.x, lambda.z, lambda.s, lambda.t, lambda.k,
        correction.x, correction.z, correction.s, correction.t,
        correction.k);
    if (spectral_) torch::add_out(candidate.hs, lambda.hs, correction.hs);
    compute_residual(candidate, candidate_residual, candidate_relative);
    if (spectral_) {
      auto take = active & torch::isfinite(candidate_relative) &
                  (candidate_relative < relative);
      lambda.hs.copy_(torch::where(take.unsqueeze(1), candidate.hs, lambda.hs));
    }
    const bool improved = hsd_adjoint_accept(
        lambda.x, lambda.z, lambda.t, lambda.s, lambda.k,
        residual.x, residual.z, residual.s, residual.t, residual.k,
        candidate.x, candidate.z, candidate.t, candidate.s, candidate.k,
        candidate_residual.x, candidate_residual.z,
        candidate_residual.s, candidate_residual.t,
        candidate_residual.k,
        active, relative, candidate_relative, control);
    ++refinement_used;
    if (!improved) break;
  }

  auto dq_internal = torch::empty({B, n}, options);
  auto db_internal = torch::empty({B, m}, options);
  auto a_left1 = torch::empty({B, m}, options);
  auto a_right1 = torch::empty({B, n}, options);
  auto a_left2 = torch::empty({B, m}, options);
  auto a_right2 = torch::empty({B, n}, options);
  auto dp_internal = return_dp
      ? torch::empty({B, n, n}, options) : torch::Tensor();
  hsd_adjoint_vjp(
      lambda.x, lambda.z, lambda.t, hsd_prepared_x_, hsd_prepared_z_,
      hsd_prepared_tau_, hsd_d_, hsd_e_, hsd_c_, dq_internal,
      db_internal, a_left1, a_right1, a_left2, a_right2, dp_internal);

  auto dq = dq_internal.to(dl_dx.scalar_type());
  auto db = db_internal.to(dl_dx.scalar_type());
  py::dict a_factors;
  a_factors["left1"] = a_left1;
  a_factors["right1"] = a_right1;
  a_factors["left2"] = a_left2;
  a_factors["right2"] = a_right2;
  py::dict result;
  result["dq"] = dq;
  result["db"] = db;
  result["a_factors"] = a_factors;
  result["backward_refinement_steps"] = refinement_used;
  result["backward_relative_residual"] = relative;
  if (return_dp) {
    result["dP"] = dp_internal.to(dl_dx.scalar_type());
  }
  hsd_backward_consumed_ = true;
  return result;
}

}  // namespace grakone
