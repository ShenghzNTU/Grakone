// Centering of a solved tape, before its backward pass.

#include "kernels.hpp"
#include "solver.hpp"

namespace grakone {


py::dict SolveTape::prepare_hsd(
    const CenteringSettings& settings, py::object probe,
    const py::dict& routing) {
  TORCH_CHECK(hsd_main_ready_,
              "HSD preparation requires a completed main solve");
  TORCH_CHECK(!hsd_backward_consumed_,
              "HSD tape was already consumed by backward");
  const bool terminal = settings.backward_mu == 0.0;
  TORCH_CHECK(settings.backward_mu >= 0.0 && settings.checkpoint_band >= 1.0,
              "invalid HSD smoothing level or checkpoint band");
  TORCH_CHECK(settings.centering_tolerance > 0.0 && settings.max_iterations > 0,
              "invalid HSD centering termination settings");
  TORCH_CHECK(settings.step_fraction > 0.0 && settings.step_fraction < 1.0,
              "HSD centering step fraction must be in (0,1)");
  TORCH_CHECK(settings.frozen_k_steps > 0 &&
                  settings.kkt_refinement_steps >= 0 &&
                  settings.full_refinement_steps >= 0,
              "HSD centering iteration settings are invalid");
  TORCH_CHECK(settings.kkt_refinement_steps == 0 &&
                  settings.full_refinement_steps == 0,
              "HSD centering does not refine its solves; "
              "backward_centering_kkt_refinement_steps and "
              "backward_centering_refinement_steps must be 0");

  c10::cuda::CUDAGuard guard(device_index_);
  const int64_t B = batch_size_;
  const int64_t n = program_->primal_dimension();
  const int64_t m = program_->cone_dimension();
  const int64_t nm = n + m;
  const int64_t nz = hsd_zero_dim_;
  const int64_t nl = hsd_nonnegative_dim_;
  auto options = values_.options();
  auto bool_options = options.dtype(torch::kBool);
  auto long_options = options.dtype(torch::kInt64);
  auto int_options = options.dtype(torch::kInt32);
  const bool sparse_operator =
      hsd_canonical_operator_ && hsd_a_mode_ == 3 &&
      program_->has_operator_metadata();

  auto copy_cuda = [&](torch::Tensor destination,
                       const torch::Tensor& source) {
    TORCH_CHECK(destination.is_contiguous() && source.is_contiguous() &&
                    destination.numel() == source.numel() &&
                    destination.scalar_type() == source.scalar_type(),
                "HSD workspace copy is incompatible");
    C10_CUDA_CHECK(cudaMemcpyAsync(
        destination.data_ptr(), source.data_ptr(),
        source.numel() * source.element_size(), cudaMemcpyDeviceToDevice,
        at::cuda::getCurrentCUDAStream()));
  };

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

  struct SocScaling {
    torch::Tensor starts;
    torch::Tensor eta;
    torch::Tensor w;
    torch::Tensor lam;
  };
  auto unused_h = torch::empty({0}, options);
  auto allocate_scaling = [&]() {
    std::vector<SocScaling> result;
    result.reserve(hsd_soc_group_starts_.size());
    for (size_t group = 0; group < hsd_soc_group_starts_.size(); ++group) {
      const int64_t count = hsd_soc_group_starts_[group].numel();
      const int64_t dim = hsd_soc_group_dims_[group];
      SocScaling scaling{
          hsd_soc_group_starts_[group],
          torch::empty({B, count}, options),
          torch::empty({B, count, dim}, options),
          torch::empty({B, count, dim}, options)};
      result.push_back(std::move(scaling));
    }
    return result;
  };
  auto compute_scaling = [&](const torch::Tensor& s_value,
                             const torch::Tensor& z_value,
                             std::vector<SocScaling>& scaling) {
    for (auto& group : scaling) {
      // common_rescale: without it the kernel's 1e-14 floor changes the
      // scaling of every cone whose determinant is smaller.
      soc_nt_scaling(
          s_value, z_value, group.starts, group.eta, group.w,
          group.lam, unused_h, true, false);
    }
  };
  auto copy_scaling = [&](std::vector<SocScaling>& destination,
                          const std::vector<SocScaling>& source) {
    TORCH_CHECK(destination.size() == source.size(),
                "HSD SOC workspaces do not match");
    for (size_t group = 0; group < source.size(); ++group) {
      copy_cuda(destination[group].eta, source[group].eta);
      copy_cuda(destination[group].w, source[group].w);
      copy_cuda(destination[group].lam, source[group].lam);
    }
  };
  auto factor_scaling = [&](torch::Tensor hs_nn,
                            const torch::Tensor& s_value,
                            const torch::Tensor& z_value,
                            const std::vector<SocScaling>& scaling) {
    assemble_diagonal_scaling(
        values_, hs_nn, s_value, z_value, hsd_hs_diag_csr_pos_,
        hsd_hs_diag_rows_, nz, nl, hsd_epsilon_, hsd_epsilon_);
    for (size_t group = 0; group < scaling.size(); ++group) {
      if (spectral_) {
        frames_[group].assemble(original_values_, values_, hsd_hs_diag_csr_pos_,
                                scaling[group].eta, scaling[group].w, hsd_epsilon_);
        continue;
      }
      assemble_soc_scaling_implicit(
          values_, scaling[group].eta, scaling[group].w,
          hsd_soc_csr_pos_[group],
          hsd_soc_cone_slot_[group], hsd_soc_local_row_[group],
          hsd_soc_local_col_[group], hsd_epsilon_);
    }
    factor();
  };
  auto compute_offsets = [&](torch::Tensor hs_nn, torch::Tensor offset,
                             torch::Tensor h_tau,
                             const torch::Tensor& s_value,
                             const torch::Tensor& z_value,
                             const torch::Tensor& target,
                             const torch::Tensor& beta,
                             const std::vector<SocScaling>& scaling) {
    hsd_centering_offsets(
        hs_nn, offset, h_tau, s_value, z_value, target, beta, nz, nl);
    for (size_t group = 0; group < scaling.size(); ++group) {
      soc_centering_offsets(
          offset, h_tau, z_value, scaling[group].starts,
          scaling[group].eta, scaling[group].w, scaling[group].lam,
          target, beta, true);
    }
  };

  auto x = torch::empty_like(hsd_seed_x_);
  auto s = torch::empty_like(hsd_seed_s_);
  auto z = torch::empty_like(hsd_seed_z_);
  auto tau = torch::empty_like(hsd_seed_tau_);
  auto kap = torch::empty_like(hsd_seed_kap_);
  copy_cuda(x, terminal ? hsd_terminal_x_ : hsd_seed_x_);
  copy_cuda(s, terminal ? hsd_terminal_s_ : hsd_seed_s_);
  copy_cuda(z, terminal ? hsd_terminal_z_ : hsd_seed_z_);
  copy_cuda(tau, terminal ? hsd_terminal_tau_ : hsd_seed_tau_);
  copy_cuda(kap, terminal ? hsd_terminal_kap_ : hsd_seed_kap_);

  auto ray_px = torch::empty({B, n}, options);
  auto ray_ax = torch::empty({B, m}, options);
  auto ray_atz = torch::empty({B, n}, options);
  auto ray_gx0 = torch::empty({B, n}, options);
  auto ray_gz0 = torch::empty({B, m}, options);
  auto ray_gt0 = torch::empty({B}, options);
  auto target_fixed = torch::empty({B}, options);
  if (terminal) {
    // The final iterate is taken as it is: the target is 0, no step is made,
    // and tau and kappa keep their values.
    target_fixed.zero_();
    ray_gx0.zero_();
    ray_gz0.zero_();
    ray_gt0.zero_();
  } else {
    apply_p(ray_px, x);
    apply_a(ray_ax, x);
    apply_at(ray_atz, z);
    hsd_centering_ray(
        x, s, z, tau, kap, ray_px, ray_ax, ray_atz, hsd_q_, hsd_b_,
        hsd_c_, hsd_seed_mu_original_, ray_gx0, ray_gz0, ray_gt0,
        target_fixed, nz, hsd_cone_degree_, settings.backward_mu,
        settings.checkpoint_band);
  }

  struct ResidualWorkspace {
    torch::Tensor px, ax, atz, gx, gz, gt, comp, kt, merit, phi;
    torch::Tensor dual_residual, primal_residual;
    torch::Tensor complementarity_residual, scalar_residual;
    std::vector<SocScaling> scaling;
  };
  auto allocate_residual = [&]() {
    return ResidualWorkspace{
        torch::empty({B, n}, options), torch::empty({B, m}, options),
        torch::empty({B, n}, options), torch::empty({B, n}, options),
        torch::empty({B, m}, options), torch::empty({B}, options),
        torch::empty({B, m}, options), torch::empty({B}, options),
        torch::empty({B}, options), torch::empty({B}, options),
        torch::empty({B}, options), torch::empty({B}, options),
        torch::empty({B}, options), torch::empty({B}, options),
        allocate_scaling()};
  };
  auto evaluate = [&](const torch::Tensor& x_value,
                      const torch::Tensor& s_value,
                      const torch::Tensor& z_value,
                      const torch::Tensor& tau_value,
                      const torch::Tensor& kap_value,
                      ResidualWorkspace& result) {
    apply_p(result.px, x_value);
    apply_a(result.ax, x_value);
    apply_at(result.atz, z_value);
    compute_scaling(
        s_value, z_value, result.scaling);
    hsd_centering_complementarity_base(
        result.comp, s_value, z_value, target_fixed, nz, nl);
    for (const auto& group : result.scaling) {
      soc_complementarity(
          result.comp, group.starts, group.lam, target_fixed);
    }
    hsd_centering_residual(
        x_value, s_value, z_value, tau_value, kap_value,
        result.px, result.ax, result.atz, hsd_q_, hsd_b_, target_fixed,
        ray_gx0, ray_gz0, ray_gt0, result.comp, result.gx, result.gz,
        result.gt, result.kt, result.merit, result.phi,
        result.dual_residual, result.primal_residual,
        result.complementarity_residual, result.scalar_residual);
  };

  auto current = allocate_residual();
  auto trial = allocate_residual();
  auto frozen_scaling = settings.frozen_k_steps > 1
      ? allocate_scaling() : std::vector<SocScaling>{};
  auto current_hs_nn = torch::empty({B, nl}, options);
  auto frozen_hs_nn = settings.frozen_k_steps > 1
      ? torch::empty({B, nl}, options) : torch::Tensor();
  auto offset = torch::empty({B, m}, options);
  auto h_tau = torch::empty({B, m}, options);
  auto beta_zero = torch::zeros({B}, options);
  auto rhs = torch::empty({B, 2, nm}, options);
  auto solution = torch::empty_like(rhs);
  auto r3 = torch::empty({B}, options);
  auto r5 = torch::empty({B}, options);
  auto xi = torch::empty({B, n}, options);
  auto pxi = torch::empty({B, n}, options);
  auto dx = torch::empty({B, n}, options);
  auto ds = torch::empty({B, m}, options);
  auto dz = torch::empty({B, m}, options);
  auto dtau = torch::empty({B}, options);
  auto dkap = torch::empty({B}, options);
  auto soc_bound = torch::full({B}, 1e30, options);
  auto alpha = torch::empty({B}, options);
  auto full_alpha = torch::empty({B}, options);
  auto trial_alpha = torch::empty({B}, options);
  auto full_merit = torch::empty({B}, options);
  auto active = torch::empty({B}, bool_options);
  auto accepted = torch::empty({B}, bool_options);
  auto steps_per_sample = torch::full({B}, -1, long_options);
  auto control = torch::empty({1}, int_options);
  auto trial_x = torch::empty_like(x);
  auto trial_s = torch::empty_like(s);
  auto trial_z = torch::empty_like(z);
  auto trial_tau = torch::empty_like(tau);
  auto trial_kap = torch::empty_like(kap);
  int64_t centering_factorizations = 0;
  torch::Tensor risk;
  const bool can_rotate = routing.contains("spectral_layout");
  const bool adaptive = can_rotate && routing.contains("soc_maxrisk") &&
                        routing["soc_maxrisk"].cast<bool>();
  int64_t iterations = 0;
  for (iterations = 0; iterations <= settings.max_iterations; ++iterations) {
    evaluate(x, s, z, tau, kap, current);
    // For diagnosis: hand out the scaling of the starting point and the
    // buffers with the progress of each row. They can be read even when the
    // centering fails.
    if (iterations == 0 && !probe.is_none()) {
      py::list groups;
      for (const auto& g : current.scaling)
        groups.append(py::make_tuple(g.starts, g.eta.clone(), g.w.clone()));
      probe["groups"] = groups;
      probe["steps"] = steps_per_sample;
      probe["initial"] = current.merit.clone();
      probe["final"] = current.merit;
      probe["accepted"] = accepted;
      probe["mu"] = hsd_seed_mu_original_;
      probe["epsilon"] = hsd_epsilon_;
    }
    if (terminal) {
      steps_per_sample.zero_();
      // The target is 0, so report the complementarity itself and not its
      // ratio to the target.
      current.complementarity_residual = torch::maximum(
          std::get<0>(current.comp.abs().max(1)), (tau * kap).abs());
      current.merit = torch::maximum(
          torch::maximum(current.primal_residual, current.dual_residual),
          torch::maximum(current.complementarity_residual, current.scalar_residual));
      break;
    }
    // The coordinates are chosen once, from the scaling of the starting point.
    // They also hold for the backward pass, even if no step is needed.
    if (iterations == 0 && adaptive) {
      risk = torch::zeros({B}, options);
      for (const auto& group : current.scaling)
        grakone::spectral::update_risk(risk, group.eta, group.w, hsd_epsilon_);
    }
    const int flags = hsd_centering_active(
        current.merit, iterations == 0 ? risk : torch::Tensor(),
        active, accepted, steps_per_sample, control,
        iterations, settings.centering_tolerance);
    if (iterations == 0 && can_rotate && (!adaptive || (flags & 2))) {
      enable_spectral(routing["spectral_layout"].cast<py::dict>(),
                      routing["spectral_refinement_steps"].cast<int64_t>(),
                      routing["spectral_refinement_tolerance"].cast<double>(),
                      routing["pivot_epsilon"].cast<double>());
    }
    if (!(flags & 1)) break;
    if (iterations >= settings.max_iterations) {
      throw CenteringFailure(
          "finite-mu HSD centering did not converge",
          active, iterations, current.merit);
    }

    compute_offsets(
        current_hs_nn, offset, h_tau, s, z, target_fixed, beta_zero,
        current.scaling);
    const bool refresh_k = (iterations % settings.frozen_k_steps == 0);
    if (refresh_k) {
      factor_scaling(
          current_hs_nn, s, z, current.scaling);
      if (settings.frozen_k_steps > 1) {
        copy_cuda(frozen_hs_nn, current_hs_nn);
        copy_scaling(frozen_scaling, current.scaling);
      }
      ++centering_factorizations;
    }

    const auto& direction_hs_nn = settings.frozen_k_steps == 1
        ? current_hs_nn : frozen_hs_nn;
    const auto& direction_scaling = settings.frozen_k_steps == 1
        ? current.scaling : frozen_scaling;

    hsd_centering_pack_rhs(
        rhs, r3, r5, current.gx, current.gz, current.gt, current.kt,
        offset, h_tau, hsd_q_, hsd_b_, active);
    solve_prepared(rhs, solution);
    row_divide(xi, x, tau);
    apply_p(pxi, xi);
    const double tiny = values_.scalar_type() == torch::kFloat64
        ? std::numeric_limits<double>::epsilon() * 100.0
        : std::numeric_limits<float>::epsilon() * 100.0;
    hsd_centering_recover_direction(
        solution, hsd_q_, hsd_b_, xi, pxi, tau, kap, r3, r5,
        offset, h_tau, direction_hs_nn, active, dx, ds, dz, dtau, dkap,
        nz, nl, tiny);
    if (spectral_) {
      for (const auto& frame : frames_)
        frame.subtract_h(ds, saved_rotated_, dtau);
    } else for (const auto& group : direction_scaling) {
      soc_apply_h(
          ds, dz, group.starts, group.eta, group.w, -1.0);
    }

    if (hsd_all_soc_starts_.numel() > 0) {
      soc_step_length(
          s, z, ds, dz, hsd_all_soc_starts_, hsd_all_soc_dims_,
          soc_bound);
    }
    hsd_centering_step(
        alpha, s, z, ds, dz, tau, kap, dtau, dkap, soc_bound, active,
        nz, nl, settings.step_fraction);
    copy_cuda(full_alpha, alpha);
    copy_cuda(trial_alpha, alpha);
    bool all_accepted = false;
    for (int64_t line_search = 0; line_search < 24; ++line_search) {
      hsd_centering_trial_state(
          trial_x, trial_s, trial_z, trial_tau, trial_kap,
          x, s, z, tau, kap, dx, ds, dz, dtau, dkap, trial_alpha);
      evaluate(
          trial_x, trial_s, trial_z, trial_tau, trial_kap, trial);
      all_accepted = hsd_centering_accept(
          active, accepted, trial_alpha, full_merit, current.merit,
          current.phi, trial.merit, trial.phi, control, line_search,
          refresh_k, settings.centering_tolerance);
      if (all_accepted) break;
    }
    if (!all_accepted) {
      const double watchdog_ratio = settings.frozen_k_steps > 1 ? 2.0 : 25.0;
      all_accepted = hsd_centering_watchdog(
          accepted, trial_alpha, full_alpha, full_merit, current.merit,
          control, refresh_k, watchdog_ratio);
    }
    if (!all_accepted) {
      throw CenteringFailure(
          "finite-mu HSD centering line search failed",
          accepted.logical_not(), iterations, current.merit);
    }
    hsd_centering_update(
        x, s, z, tau, kap, dx, ds, dz, dtau, dkap, trial_alpha);
  }

  // The last round of the loop evaluated this very point, so its residuals and
  // its scaling can be used for the final factorization.
  row_divide(xi, x, tau);
  apply_p(pxi, xi);
  auto beta = torch::empty({B}, options);
  auto mu_g = torch::empty({B}, options);
  auto adjoint_p = torch::empty({B, n}, options);
  auto adjoint_a = torch::empty({B, n}, options);
  auto adjoint_d = torch::empty({B, m}, options);
  auto adjoint_t = torch::empty({B}, options);
  hsd_centering_final_data(
      target_fixed, hsd_c_, tau, hsd_q_, hsd_b_, xi, pxi,
      ray_gx0, ray_gz0, ray_gt0, beta, mu_g, adjoint_p, adjoint_a,
      adjoint_d, adjoint_t);
  compute_offsets(
      current_hs_nn, offset, h_tau, s, z, target_fixed, beta,
      current.scaling);
  // The backward pass needs K at the final point; the loop's last
  // factorization was made before its last step.
  factor_scaling(current_hs_nn, s, z, current.scaling);

  hsd_prepared_x_ = x;
  hsd_prepared_s_ = s;
  hsd_prepared_z_ = z;
  hsd_prepared_tau_ = tau;
  hsd_prepared_kap_ = kap;
  hsd_target_mu_h_ = target_fixed;
  hsd_beta_ = beta;
  hsd_h_tau_ = h_tau;
  hsd_final_hs_nn_ = current_hs_nn;
  hsd_final_soc_eta_.clear();
  hsd_final_soc_w_.clear();
  hsd_final_soc_lam_.clear();
  for (const auto& group : current.scaling) {
    hsd_final_soc_eta_.push_back(group.eta);
    hsd_final_soc_w_.push_back(group.w);
    hsd_final_soc_lam_.push_back(group.lam);
  }
  hsd_ray_gx0_ = ray_gx0;
  hsd_ray_gz0_ = ray_gz0;
  hsd_ray_gt0_ = ray_gt0;
  hsd_adjoint_p_ = adjoint_p;
  hsd_adjoint_a_ = adjoint_a;
  hsd_adjoint_d_ = adjoint_d;
  hsd_adjoint_t_ = adjoint_t;
  hsd_prepared_ = true;

  py::dict result;
  result["centering_iterations"] = iterations;
  if (risk.defined()) result["soc_max_risk"] = risk;
  result["centering_steps_per_sample"] = steps_per_sample;
  result["centering_factorizations"] = centering_factorizations;
  result["final_factorizations"] = 1;
  result["centering_residual"] = current.merit;
  result["mu_g"] = mu_g;
  if (terminal) {
    result["terminal_mu"] = ((s * z).sum(1) + tau * kap) /
        ((hsd_cone_degree_ + 1) * hsd_c_ * tau * tau);
  }
  result["final_primal_residual"] = current.primal_residual;
  result["final_dual_residual"] = current.dual_residual;
  result["final_complementarity_residual"] =
      current.complementarity_residual;
  result["final_hsd_scalar_residual"] = current.scalar_residual;
  return result;
}

}  // namespace grakone
