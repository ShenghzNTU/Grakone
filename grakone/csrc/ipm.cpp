// The interior-point solve of a tape: set-up, start, main loop.

#include "kernels.hpp"
#include "solver.hpp"

namespace grakone {

namespace {

template <typename T>
T required(const py::dict& options, const char* name) {
  TORCH_CHECK(options.contains(name),
              "HSD options are missing '", name, "'");
  return options[name].cast<T>();
}

}  // namespace

IpmSettings::IpmSettings(const py::dict& options)
    : equilibration_iterations(
          required<int64_t>(options, "equilibration_iterations")),
      epsilon(required<double>(options, "epsilon")),
      max_iterations(required<int64_t>(options, "max_iterations")),
      tolerance_gap_abs(required<double>(options, "tolerance_gap_abs")),
      tolerance_gap_rel(required<double>(options, "tolerance_gap_rel")),
      tolerance_feas(required<double>(options, "tolerance_feas")),
      tolerance_infeas_abs(required<double>(options, "tolerance_infeas_abs")),
      tolerance_infeas_rel(required<double>(options, "tolerance_infeas_rel")),
      tolerance_ktratio(required<double>(options, "tolerance_ktratio")),
      step_fraction(required<double>(options, "step_fraction")),
      checkpoint_target_mu(required<double>(options, "backward_mu")),
      guarded_steps(required<int64_t>(options, "guarded_steps")),
      guarded_tolerance(required<double>(options, "guarded_tolerance")) {}

CenteringSettings::CenteringSettings(const py::dict& options)
    : backward_mu(options.contains("terminal_nt")
                      ? 0.0 : required<double>(options, "backward_mu")),
      checkpoint_band(required<double>(options, "checkpoint_band")),
      centering_tolerance(required<double>(options, "centering_tolerance")),
      max_iterations(required<int64_t>(options, "centering_max_iterations")),
      step_fraction(required<double>(options, "centering_step_fraction")),
      frozen_k_steps(required<int64_t>(options, "frozen_k_steps")),
      kkt_refinement_steps(
          required<int64_t>(options, "centering_kkt_refinement_steps")),
      full_refinement_steps(
          required<int64_t>(options, "centering_full_refinement_steps")) {}


py::dict SolveTape::configure_hsd_problem(
    const torch::Tensor& p,
    const torch::Tensor& a_values,
    const torch::Tensor& q,
    const torch::Tensor& b,
    bool p_is_zero,
    int64_t equilibration_iterations,
    double epsilon) {
  TORCH_CHECK(program_->has_operator_metadata(),
              "HSD configuration requires complete program "
              "operator metadata");
  TORCH_CHECK(p.is_cuda() && a_values.is_cuda() && q.is_cuda() &&
                  b.is_cuda(),
              "HSD problem values must use CUDA storage");
  TORCH_CHECK(p.is_contiguous() && a_values.is_contiguous() &&
                  q.is_contiguous() && b.is_contiguous(),
              "HSD problem values must be contiguous");
  TORCH_CHECK(p.scalar_type() == values_.scalar_type() &&
                  a_values.scalar_type() == values_.scalar_type() &&
                  q.scalar_type() == values_.scalar_type() &&
                  b.scalar_type() == values_.scalar_type(),
              "HSD problem dtype must match the solve tape");
  const bool structural_zero_p = p_is_zero && p.numel() == 0;
  const bool sparse_shared_p = !p_is_zero && p.dim() == 1;
  TORCH_CHECK(structural_zero_p || sparse_shared_p ||
                  p.dim() == 2 || p.dim() == 3,
              "P must be an empty structural-zero sentinel or shared/"
              "batched dense or shared sparse storage");
  TORCH_CHECK(a_values.dim() == 1 || a_values.dim() == 2,
              "A must use shared or batched sparse values");
  TORCH_CHECK(q.dim() == 2 && q.size(0) == batch_size_ &&
                  q.size(1) == program_->primal_dimension(),
              "q shape does not match the program");
  TORCH_CHECK(b.dim() == 2 && b.size(0) == batch_size_ &&
                  b.size(1) == program_->cone_dimension(),
              "b shape does not match the program");
  TORCH_CHECK(structural_zero_p || sparse_shared_p ||
                  (p.size(-1) == program_->primal_dimension() &&
                   p.size(-2) == program_->primal_dimension()),
              "P shape does not match the program");
  TORCH_CHECK(structural_zero_p || sparse_shared_p || p.dim() == 2 ||
                  p.size(0) == batch_size_,
              "batched P does not match solve tape batch size");
  TORCH_CHECK(!sparse_shared_p ||
                  p.numel() == program_->p_rows().numel(),
              "sparse P values do not match the P pattern");
  TORCH_CHECK(a_values.size(-1) ==
                  program_->a_pattern_rows().numel(),
              "A values do not match the sparse pattern");
  TORCH_CHECK(a_values.dim() == 1 ||
                  a_values.size(0) == batch_size_,
              "batched A does not match solve tape batch size");
  TORCH_CHECK(equilibration_iterations >= 0 && epsilon >= 0.0,
              "invalid HSD equilibration settings");

  c10::cuda::CUDAGuard guard(device_index_);
  constexpr double kMinScale = 1e-4;
  constexpr double kMaxScale = 1e4;
  std::vector<torch::Tensor> scaled;
  const bool shared = (structural_zero_p || sparse_shared_p ||
                       p.dim() == 2) &&
                      a_values.dim() == 1;
  if (shared) {
    scaled = ruiz_shared_sparse(
        p, program_->p_rows(), program_->p_columns(),
        a_values, program_->a_pattern_rows(),
        program_->a_pattern_columns(), q, b, program_->soc_starts(),
        program_->soc_dims(), program_->cone_dimension(),
        program_->primal_dimension(), equilibration_iterations,
        kMinScale, kMaxScale, p_is_zero);
    hsd_d_ = scaled[0].unsqueeze(0)
                 .expand({batch_size_, program_->primal_dimension()})
                 .contiguous();
    hsd_e_ = scaled[1].unsqueeze(0)
                 .expand({batch_size_, program_->cone_dimension()})
                 .contiguous();
    hsd_c_ = scaled[2].expand({batch_size_}).contiguous();
  } else {
    scaled = ruiz_sparse_per_sample(
        p, program_->p_rows(), program_->p_columns(),
        a_values, program_->a_pattern_rows(),
        program_->a_pattern_columns(), q, b, program_->soc_starts(),
        program_->soc_dims(), equilibration_iterations, kMinScale,
        kMaxScale, p_is_zero);
    hsd_d_ = scaled[0];
    hsd_e_ = scaled[1];
    hsd_c_ = scaled[2];
  }
  hsd_q_ = scaled[3];
  hsd_b_ = scaled[4];
  hsd_p_ = p;
  hsd_a_ = a_values;
  hsd_at_ = a_values;
  hsd_a_rows_ = program_->a_pattern_rows();
  hsd_a_cols_ = program_->a_pattern_columns();
  hsd_a_mode_ = 3;
  hsd_canonical_operator_ = true;
  hsd_p_is_zero_ = p_is_zero;
  hsd_epsilon_ = epsilon;

  // With one A for the whole batch, A and A^T are stored once in CSR form and
  // multiplied by PyTorch's sparse product. With values per sample,
  // sparse_a_matvec multiplies from the index maps of the program.
  hsd_a_csr_ = torch::Tensor();
  hsd_at_csr_ = torch::Tensor();
  if (a_values.dim() == 1) {
    const auto& a_order = program_->a_csr_source();
    const auto& at_order = program_->at_csr_source();
    auto a_csr_values = a_values.index_select(0, a_order);
    auto a_csr_columns = program_->a_pattern_columns().index_select(
        0, a_order);
    auto at_csr_values = a_values.index_select(0, at_order);
    auto at_csr_columns = program_->a_pattern_rows().index_select(
        0, at_order);
    auto sparse_options = a_values.options().layout(torch::kSparseCsr);
    hsd_a_csr_ = at::sparse_csr_tensor(
        program_->a_csr_row_offsets(), a_csr_columns, a_csr_values,
        {program_->cone_dimension(), program_->primal_dimension()},
        sparse_options);
    hsd_at_csr_ = at::sparse_csr_tensor(
        program_->at_csr_row_offsets(), at_csr_columns, at_csr_values,
        {program_->primal_dimension(), program_->cone_dimension()},
        sparse_options);
  }

  assemble_pa(
      values_, p, a_values, hsd_d_, hsd_e_, hsd_c_,
      program_->p_csr_positions(), program_->p_rows(),
      program_->p_columns(), program_->a_csr_positions(),
      program_->a_rows(), program_->a_columns(), program_->a_source(),
      epsilon, p_is_zero);

  py::dict result;
  result["q"] = hsd_q_;
  result["b"] = hsd_b_;
  result["d"] = hsd_d_;
  result["e"] = hsd_e_;
  result["c"] = hsd_c_;
  return result;
}


py::dict SolveTape::initialize_hsd(
    const torch::Tensor& q,
    const torch::Tensor& b,
    bool linear_program) {
  TORCH_CHECK(q.is_cuda() && b.is_cuda(),
              "HSD initialization requires CUDA inputs");
  TORCH_CHECK(q.is_contiguous() && b.is_contiguous(),
              "HSD initialization inputs must be contiguous");
  TORCH_CHECK(q.scalar_type() == values_.scalar_type() &&
                  b.scalar_type() == values_.scalar_type(),
              "initialization dtype must match KKT values");
  TORCH_CHECK(q.dim() == 2 && q.size(0) == batch_size_ &&
                  q.size(1) == program_->primal_dimension(),
              "q shape does not match the program");
  TORCH_CHECK(b.dim() == 2 && b.size(0) == batch_size_ &&
                  b.size(1) == program_->cone_dimension(),
              "b shape does not match the program");

  c10::cuda::CUDAGuard guard(device_index_);
  initial_kkt(
      values_, program_->hs_positions(),
      program_->hs_diagonal_positions());
  factor();

  const int64_t nrhs = linear_program ? 2 : 1;
  auto rhs = torch::empty(
      {batch_size_, nrhs, dimension_}, values_.options());
  pack_initial_rhs(rhs, q, b, linear_program);
  auto solution = solve(rhs);

  auto x = torch::empty(
      {batch_size_, program_->primal_dimension()}, values_.options());
  auto s = torch::empty(
      {batch_size_, program_->cone_dimension()}, values_.options());
  auto z = torch::empty_like(s);
  auto tau = torch::empty({batch_size_}, values_.options());
  auto kappa = torch::empty_like(tau);
  recover_initial(
      solution, x, s, z, tau, kappa, program_->soc_starts(),
      program_->soc_dims(), program_->zero_dimension(),
      program_->nonnegative_dimension(), linear_program);

  py::dict result;
  result["x"] = x;
  result["s"] = s;
  result["z"] = z;
  result["tau"] = tau;
  result["kappa"] = kappa;
  return result;
}


py::dict SolveTape::forward_hsd(
    const torch::Tensor& p,
    const torch::Tensor& a_values,
    const torch::Tensor& q,
    const torch::Tensor& b,
    bool p_is_zero,
    const py::dict& options,
    bool prepare_backward) {
  const IpmSettings settings(options);
  configure_hsd_problem(
      p, a_values, q, b, p_is_zero, settings.equilibration_iterations,
      settings.epsilon);

  auto initial = initialize_hsd(hsd_q_, hsd_b_, p_is_zero);
  auto main = run_hsd_main(
      initial["x"].cast<torch::Tensor>(),
      initial["s"].cast<torch::Tensor>(),
      initial["z"].cast<torch::Tensor>(),
      initial["tau"].cast<torch::Tensor>(),
      initial["kappa"].cast<torch::Tensor>(),
      hsd_p_, hsd_a_, hsd_at_, hsd_a_rows_, hsd_a_cols_,
      hsd_a_mode_, hsd_p_is_zero_, hsd_q_, hsd_b_, hsd_d_, hsd_e_,
      hsd_c_, settings);

  py::dict preparation;
  if (prepare_backward) {
    // Timing events of the caller, recorded on the current stream without
    // waiting for the GPU.
    if (options.contains("ipm_end")) options["ipm_end"].attr("record")();
    if (options.contains("soc_probe")) {
      auto probe = options["soc_probe"].cast<py::dict>();
      probe["ipm_converged"] = main["converged"];
    }
    preparation = prepare_hsd(
        CenteringSettings(options),
        options.contains("soc_probe") ? options["soc_probe"].cast<py::object>()
                                      : py::none(), options);
    if (options.contains("prep_end")) options["prep_end"].attr("record")();
    if (options.contains("return_centered")) {
      preparation["centered_primal"] =
          (hsd_prepared_x_ / hsd_prepared_tau_.unsqueeze(1)) * hsd_d_;
    }
  }

  auto x = main["x"].cast<torch::Tensor>();
  auto s = main["s"].cast<torch::Tensor>();
  auto z = main["z"].cast<torch::Tensor>();
  auto tau = main["tau"].cast<torch::Tensor>();
  auto kap = main["kap"].cast<torch::Tensor>();
  auto converged = main["converged"].cast<torch::Tensor>();
  auto primal_infeasible =
      main["primal_infeasible"].cast<torch::Tensor>();
  auto dual_infeasible =
      main["dual_infeasible"].cast<torch::Tensor>();
  auto x_solution = torch::empty_like(x);
  auto s_solution = torch::empty_like(s);
  auto z_solution = torch::empty_like(z);
  auto objective = torch::empty({batch_size_}, q.options());
  auto status = torch::empty(
      {batch_size_}, q.options().dtype(torch::kInt8));
  hsd_recover_output(
      x_solution, s_solution, z_solution, objective, status,
      x, s, z, tau, kap, converged, primal_infeasible,
      dual_infeasible, hsd_d_, hsd_e_, hsd_c_, p, q,
      program_->p_csr_row_offsets(), program_->p_csr_columns(),
      program_->p_csr_source(), p_is_zero);

  hsd_original_q_ = q;
  hsd_original_b_ = b;
  py::dict result;
  result["x"] = x_solution;
  result["s"] = s_solution;
  result["z"] = z_solution;
  result["objective"] = objective;
  result["status"] = status;
  result["iterations"] = main["iterations"];
  result["converged"] = converged;
  result["primal_infeasible"] = primal_infeasible;
  result["dual_infeasible"] = dual_infeasible;
  result["main"] = main;
  if (prepare_backward) result["preparation"] = preparation;
  return result;
}


// The main loop: Mehrotra predictor-corrector steps on the homogeneous
// self-dual embedding until every row of the batch has finished. For each row
// it also keeps the iterate whose barrier parameter is closest to backward_mu.
py::dict SolveTape::run_hsd_main(
    torch::Tensor x, torch::Tensor s, torch::Tensor z,
    torch::Tensor tau, torch::Tensor kap,
    const torch::Tensor& p, const torch::Tensor& a,
    const torch::Tensor& at, const torch::Tensor& a_rows,
    const torch::Tensor& a_cols, int64_t a_mode, bool p_is_zero,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& equilibration_d,
    const torch::Tensor& equilibration_e,
    const torch::Tensor& cost_scale,
    const IpmSettings& settings) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous(),
              "HSD x must be contiguous CUDA storage");
  TORCH_CHECK(s.is_cuda() && s.is_contiguous() && z.is_contiguous(),
              "HSD cone state must be contiguous CUDA storage");
  TORCH_CHECK(x.scalar_type() == values_.scalar_type(),
              "HSD dtype must match KKT values");
  TORCH_CHECK(x.size(0) == batch_size_ && s.size(0) == batch_size_,
              "HSD batch size does not match cuDSS graph");
  TORCH_CHECK(s.sizes() == z.sizes(), "s/z shapes differ");
  TORCH_CHECK(tau.dim() == 1 && tau.sizes() == kap.sizes(),
              "tau/kappa shapes differ");
  TORCH_CHECK(a_mode >= 0 && a_mode <= 3,
              "A mode must be dense-shared, sparse-shared, dense-batched "
              "or sparse-batched");

  c10::cuda::CUDAGuard guard(device_index_);

  const int64_t batch = batch_size_;
  const int64_t n = x.size(1);
  const int64_t m = s.size(1);
  const int64_t nm = n + m;
  const int64_t zero_dim = program_->zero_dimension();
  const int64_t nonnegative_dim = program_->nonnegative_dimension();
  const int64_t cone_degree = program_->cone_degree();
  const auto& hs_diag_csr_pos = program_->hs_diagonal_positions();
  const auto& hs_diag_rows = program_->hs_diagonal_rows();
  const auto& soc_group_starts = program_->soc_group_starts();
  const auto& soc_group_dims = program_->soc_group_dims();
  const auto& soc_csr_pos = program_->soc_csr_positions();
  const auto& soc_cone_slot = program_->soc_cone_slots();
  const auto& soc_local_row = program_->soc_local_rows();
  const auto& soc_local_col = program_->soc_local_columns();
  const auto& all_soc_starts = program_->soc_starts();
  const auto& all_soc_dims = program_->soc_dims();
  const auto& full_row_ptr = program_->full_row_offsets();
  const auto& full_col_idx = program_->full_column_indices();
  const auto& full_value_pos = program_->full_value_positions();
  auto options = x.options();
  auto bool_options = options.dtype(torch::kBool);
  const bool sparse_operator =
      hsd_canonical_operator_ && a_mode == 3 &&
      program_->has_operator_metadata();

  auto px_apply = [&](const torch::Tensor& value) {
    if (sparse_operator) {
      auto product = torch::empty_like(value);
      apply_hsd_p(product, value);
      return product;
    }
    if (p_is_zero) return torch::zeros_like(value);
    auto scaled = equilibration_d * value;
    torch::Tensor product;
    if (p.dim() == 2) {
      product = torch::mm(p, scaled.transpose(0, 1))
                    .transpose(0, 1);
    } else {
      product = torch::bmm(p, scaled.unsqueeze(2)).squeeze(2);
    }
    return cost_scale.unsqueeze(1) * equilibration_d * product;
  };

  auto ax_apply = [&](const torch::Tensor& value) {
    if (sparse_operator) {
      auto product = torch::empty(
          {batch, m}, value.options());
      apply_hsd_a(product, value, false);
      return product;
    }
    auto scaled = equilibration_d * value;
    torch::Tensor product;
    if (a_mode == 0 || a_mode == 1) {
      product = torch::mm(a, scaled.transpose(0, 1)).transpose(0, 1);
    } else if (a_mode == 2) {
      product = torch::bmm(a, scaled.unsqueeze(2)).squeeze(2);
    } else {
      auto terms = a * scaled.index_select(1, a_cols);
      product = torch::zeros({batch, m}, options);
      product.scatter_add_(
          1, a_rows.unsqueeze(0).expand({batch, a_rows.numel()}), terms);
    }
    return equilibration_e * product;
  };

  auto atz_apply = [&](const torch::Tensor& value) {
    if (sparse_operator) {
      auto product = torch::empty(
          {batch, n}, value.options());
      apply_hsd_a(product, value, true);
      return product;
    }
    auto scaled = equilibration_e * value;
    torch::Tensor product;
    if (a_mode == 0) {
      product = torch::mm(a.transpose(0, 1), scaled.transpose(0, 1))
                    .transpose(0, 1);
    } else if (a_mode == 1) {
      product = torch::mm(at, scaled.transpose(0, 1)).transpose(0, 1);
    } else if (a_mode == 2) {
      product = torch::bmm(
          a.transpose(1, 2), scaled.unsqueeze(2)).squeeze(2);
    } else {
      auto terms = a * scaled.index_select(1, a_rows);
      product = torch::zeros({batch, n}, options);
      product.scatter_add_(
          1, a_cols.unsqueeze(0).expand({batch, a_cols.numel()}), terms);
    }
    return equilibration_d * product;
  };

  struct SocWorkspace {
    torch::Tensor starts;
    torch::Tensor eta;
    torch::Tensor w;
    torch::Tensor lam;
  };
  auto unused_soc_h = torch::empty({0}, options);
  std::vector<SocWorkspace> soc;
  soc.reserve(soc_group_starts.size());
  for (size_t group = 0; group < soc_group_starts.size(); ++group) {
    const int64_t count = soc_group_starts[group].numel();
    const int64_t dim = soc_group_dims[group];
    soc.push_back(SocWorkspace{
        soc_group_starts[group],
        torch::empty({batch, count}, options),
        torch::empty({batch, count, dim}, options),
        torch::empty({batch, count, dim}, options)});
  }

  auto hs_nn = torch::empty({batch, nonnegative_dim}, options);
  auto compute_scaling = [&]() {
    for (auto& group : soc) {
      soc_nt_scaling(
          s, z, group.starts, group.eta, group.w, group.lam,
          unused_soc_h, true, false);
    }
  };

  auto factor_current_scaling = [&]() {
    assemble_diagonal_scaling(
        values_, hs_nn, s, z, hs_diag_csr_pos, hs_diag_rows,
        zero_dim, nonnegative_dim, 1e-7, settings.epsilon);
    for (size_t group_index = 0; group_index < soc.size(); ++group_index) {
      auto& group = soc[group_index];
      assemble_soc_scaling_implicit(
          values_, group.eta, group.w, soc_csr_pos[group_index],
          soc_cone_slot[group_index], soc_local_row[group_index],
          soc_local_col[group_index], settings.epsilon);
    }
    factor();
  };

  auto axpy_soc_h = [&](torch::Tensor target,
                        const torch::Tensor& value,
                        double alpha) {
    for (auto& group : soc) {
      soc_apply_h(
          target, value, group.starts, group.eta, group.w, alpha);
    }
  };

  auto cone_bound = torch::empty({batch}, options);
  auto compute_soc_bound = [&](const torch::Tensor& ds,
                               const torch::Tensor& dz) {
    if (all_soc_starts.numel() == 0) {
      cone_bound.fill_(1e30);
    } else {
      soc_step_length(
          s, z, ds, dz, all_soc_starts, all_soc_dims, cone_bound);
    }
  };

  // The buffers of the loop, allocated once. The loop waits for the GPU only
  // to learn whether all rows have finished and whether a solve needs another
  // correction.
  auto converged = torch::zeros({batch}, bool_options);
  auto pinf = torch::zeros({batch}, bool_options);
  auto dinf = torch::zeros({batch}, bool_options);
  auto finished = torch::zeros({batch}, bool_options);
  auto infeasibility_gate = torch::empty({batch}, bool_options);
  auto mu = torch::empty({batch}, options);
  auto newly_converged = torch::empty({batch}, bool_options);

  auto seed_x = x.clone();
  auto seed_s = s.clone();
  auto seed_z = z.clone();
  auto seed_tau = tau.clone();
  auto seed_kap = kap.clone();
  auto seed_score = torch::full(
      {batch}, std::numeric_limits<double>::infinity(), options);
  auto seed_centrality = torch::full_like(seed_score,
      std::numeric_limits<double>::infinity());
  auto seed_mu_original = torch::full_like(seed_score,
      std::numeric_limits<double>::quiet_NaN());
  auto complementarity = torch::zeros_like(s);

  auto ds_affine_constant = torch::empty({batch, m}, options);
  auto affine_rhs_major = torch::empty({batch, 2, nm}, options);
  auto affine_solution_major = torch::empty_like(affine_rhs_major);
  auto affine_guard_residual = torch::empty_like(affine_rhs_major);
  auto affine_guard_error = torch::empty({batch, 2}, options);
  auto affine_guard_active = torch::empty({batch, 2}, bool_options);
  auto affine_correction_rhs = torch::empty_like(affine_rhs_major);
  auto affine_correction = torch::empty_like(affine_rhs_major);
  auto guarded_compact_rhs = torch::empty({batch, 1, nm}, options);
  auto guarded_compact_correction = torch::empty_like(guarded_compact_rhs);
  auto affine_candidate = torch::empty_like(affine_rhs_major);
  auto affine_candidate_residual = torch::empty_like(affine_rhs_major);
  auto affine_candidate_error = torch::empty({batch, 2}, options);
  auto affine_candidate_active = torch::empty({batch, 2}, bool_options);
  auto guarded_control = torch::empty(
      {1}, options.dtype(torch::kInt32));
  auto ds_affine_base = torch::empty({batch, m}, options);
  auto ds_tau_column = torch::empty({batch, m}, options);
  auto ds_affine = torch::empty({batch, m}, options);
  auto combined_offset = torch::empty({batch, m}, options);
  auto combined_rhs_major = torch::empty({batch, 1, nm}, options);
  auto combined_solution_major = torch::empty_like(combined_rhs_major);
  auto combined_guard_residual = torch::empty_like(combined_rhs_major);
  auto combined_guard_error = torch::empty({batch, 1}, options);
  auto combined_guard_active = torch::empty({batch, 1}, bool_options);
  auto combined_correction_rhs = torch::empty_like(combined_rhs_major);
  auto combined_correction = torch::empty_like(combined_rhs_major);
  auto combined_candidate = torch::empty_like(combined_rhs_major);
  auto combined_candidate_residual = torch::empty_like(combined_rhs_major);
  auto combined_candidate_error = torch::empty({batch, 1}, options);
  auto combined_candidate_active = torch::empty({batch, 1}, bool_options);
  auto ds_combined_base = torch::empty({batch, m}, options);
  auto ds_combined = torch::empty({batch, m}, options);
  auto dx_affine = torch::empty({batch, n}, options);
  auto dz_affine = torch::empty({batch, m}, options);
  auto dx_combined = torch::empty({batch, n}, options);
  auto dz_combined = torch::empty({batch, m}, options);
  auto sigma = torch::empty({batch}, options);
  auto m_scale = torch::empty({batch}, options);
  auto kap_combined = torch::empty({batch}, options);
  auto alpha_affine = torch::empty({batch}, options);
  auto alpha_combined = torch::empty({batch}, options);
  auto px = torch::empty({batch, n}, options);
  auto p_dx1 = torch::empty({batch, n}, options);
  auto p_dx2 = torch::empty({batch, n}, options);
  auto difference = torch::empty({batch, n}, options);
  auto p_difference = torch::empty({batch, n}, options);
  auto p_dx_combined = torch::empty({batch, n}, options);
  auto ax_state = torch::empty({batch, m}, options);
  auto atz_state = torch::empty({batch, n}, options);
  auto rx = torch::empty({batch, n}, options);
  auto rz = torch::empty({batch, m}, options);
  auto r_tau = torch::empty({batch}, options);
  auto tau_denominator = torch::empty({batch}, options);
  auto d_tau_affine = torch::empty({batch}, options);
  auto d_kap_affine = torch::empty({batch}, options);
  auto d_tau_combined = torch::empty({batch}, options);
  auto d_kap_combined = torch::empty({batch}, options);

  int64_t iterations_run = 0;
  int64_t guarded_correction_calls = 0;
  int64_t guarded_correction_rhs = 0;
  bool all_finished = false;
  for (int64_t iteration = 0; iteration < settings.max_iterations;
       ++iteration) {
    if (sparse_operator) {
      apply_hsd_p(px, x);
      apply_hsd_a(ax_state, x, false);
      apply_hsd_a(atz_state, z, true);
      hsd_residual(
          rx, rz, px, atz_state, ax_state, s, q, b, tau);
    } else {
      px.copy_(px_apply(x));
      rx.copy_(-(px + atz_apply(z) + q * tau.unsqueeze(1)));
      rz.copy_(ax_apply(x) + s - b * tau.unsqueeze(1));
    }
    hsd_convergence(
        x, s, z, tau, kap, px, rx, rz, q, b, mu,
        newly_converged, zero_dim, cone_degree, settings.tolerance_gap_abs,
        settings.tolerance_gap_rel, settings.tolerance_feas);

    // The NT scaling of this iterate, used by everything below.
    compute_scaling();
    checkpoint_complementarity_base(
        complementarity, s, z, mu, zero_dim, nonnegative_dim);
    for (auto& group : soc) {
      soc_complementarity(
          complementarity, group.starts, group.lam, mu);
    }
    checkpoint_finalize(
        x, s, z, tau, kap, mu, cost_scale, complementarity, finished,
        seed_x, seed_s, seed_z, seed_tau, seed_kap, seed_score,
        seed_centrality, seed_mu_original, settings.checkpoint_target_mu);

    convergence_gate(
        converged, infeasibility_gate, newly_converged, finished, tau,
        kap, settings.tolerance_ktratio);
    hsd_update_certificates(
        x, s, z, tau, px, rx, rz, q, b, equilibration_d,
        equilibration_e, cost_scale, infeasibility_gate, pinf, dinf,
        settings.tolerance_infeas_abs, settings.tolerance_infeas_rel);
    all_finished = finish_status(
        converged, pinf, dinf, finished, guarded_control);
    iterations_run = iteration + 1;
    if (all_finished) break;

    factor_current_scaling();

    pack_affine_rhs_major(
        ds_affine_constant, affine_rhs_major, s, rx, rz, q, b);
    solve_guarded_rhs_major(
        affine_rhs_major, affine_solution_major, affine_guard_residual,
        affine_guard_error, affine_guard_active, affine_correction_rhs,
        affine_correction, guarded_compact_rhs,
        guarded_compact_correction, affine_candidate,
        affine_candidate_residual,
        affine_candidate_error, affine_candidate_active, guarded_control,
        settings.guarded_steps, settings.guarded_tolerance,
        guarded_correction_calls, guarded_correction_rhs);
    auto first = affine_solution_major.select(1, 0);
    auto second = affine_solution_major.select(1, 1);
    auto dx1 = first.narrow(1, 0, n);
    auto dz1 = first.narrow(1, n, m);
    auto dx2 = second.narrow(1, 0, n);
    auto dz2 = second.narrow(1, n, m);

    hsd_recover_affine_ds(
        ds_affine_base, ds_tau_column, s, dz1, dz2, hs_nn,
        zero_dim, nonnegative_dim);
    axpy_soc_h(ds_affine_base, dz1, -1.0);
    axpy_soc_h(ds_tau_column, dz2, -1.0);

    if (sparse_operator) {
      apply_hsd_p(p_dx1, dx1);
      apply_hsd_p(p_dx2, dx2);
    } else {
      p_dx1.copy_(px_apply(dx1));
      p_dx2.copy_(px_apply(dx2));
    }
    hsd_difference(difference, dx2, x, tau);
    if (sparse_operator) {
      apply_hsd_p(p_difference, difference);
    } else {
      p_difference.copy_(px_apply(difference));
    }
    hsd_affine_border(
        x, z, tau, kap, px, q, b, dx1, dz1, p_dx1, dx2, dz2,
        p_dx2, difference, p_difference, r_tau, tau_denominator,
        d_tau_affine, d_kap_affine, 1e-14);

    hsd_combine_directions(
        dx_affine, dz_affine, ds_affine, dx1, dz1,
        ds_affine_base, dx2, dz2, ds_tau_column, d_tau_affine);
    compute_soc_bound(ds_affine, dz_affine);
    hsd_step_bound(
        alpha_affine, s, z, ds_affine, dz_affine, tau, kap,
        d_tau_affine, d_kap_affine, cone_bound, finished,
        zero_dim, nonnegative_dim, 1.0, false);

    hsd_corrector_offsets(
        combined_offset, sigma, m_scale, kap_combined, alpha_affine,
        mu, d_tau_affine, d_kap_affine, tau, kap, s, z,
        ds_affine, dz_affine, zero_dim, nonnegative_dim,
        iteration == 0);
    for (auto& group : soc) {
      soc_combined_offset(
          combined_offset, ds_affine, dz_affine, z, group.starts,
          group.eta, group.w, group.lam, m_scale, sigma * mu);
    }
    auto combined_rhs_view = combined_rhs_major.select(1, 0);
    hsd_pack_combined_rhs(
        combined_rhs_view, combined_offset, rx, rz, sigma);
    solve_guarded_rhs_major(
        combined_rhs_major, combined_solution_major,
        combined_guard_residual, combined_guard_error,
        combined_guard_active, combined_correction_rhs,
        combined_correction, guarded_compact_rhs,
        guarded_compact_correction, combined_candidate,
        combined_candidate_residual, combined_candidate_error,
        combined_candidate_active, guarded_control, settings.guarded_steps,
        settings.guarded_tolerance, guarded_correction_calls,
        guarded_correction_rhs);
    auto solution = combined_solution_major.select(1, 0);
    auto dx1_combined = solution.narrow(1, 0, n);
    auto dz1_combined = solution.narrow(1, n, m);
    hsd_recover_combined_ds(
        ds_combined_base, combined_offset, dz1_combined, hs_nn,
        zero_dim, nonnegative_dim);
    axpy_soc_h(ds_combined_base, dz1_combined, -1.0);

    if (sparse_operator) {
      apply_hsd_p(p_dx_combined, dx1_combined);
    } else {
      p_dx_combined.copy_(px_apply(dx1_combined));
    }
    hsd_combined_border(
        x, tau, kap, px, q, b, dx1_combined, dz1_combined,
        p_dx_combined, sigma, kap_combined, r_tau, tau_denominator,
        d_tau_combined, d_kap_combined);
    hsd_combine_directions(
        dx_combined, dz_combined, ds_combined,
        dx1_combined, dz1_combined, ds_combined_base,
        dx2, dz2, ds_tau_column, d_tau_combined);
    compute_soc_bound(ds_combined, dz_combined);
    hsd_step_bound(
        alpha_combined, s, z, ds_combined, dz_combined, tau, kap,
        d_tau_combined, d_kap_combined, cone_bound, finished,
        zero_dim, nonnegative_dim, settings.step_fraction, true);
    hsd_update_state(
        x, s, z, tau, kap, dx_combined, ds_combined, dz_combined,
        d_tau_combined, d_kap_combined, alpha_combined, finished,
        zero_dim, nonnegative_dim);
    if (all_soc_starts.numel() > 0) {
      soc_clamp(s, z, all_soc_starts, all_soc_dims);
    }
    hsd_rescale_active(x, s, z, tau, kap, finished);
  }

  // What the centering and the backward pass need from this solve.
  hsd_p_ = p;
  hsd_a_ = a;
  hsd_at_ = at;
  hsd_a_rows_ = a_rows;
  hsd_a_cols_ = a_cols;
  hsd_a_mode_ = a_mode;
  hsd_p_is_zero_ = p_is_zero;
  hsd_q_ = q;
  hsd_b_ = b;
  hsd_d_ = equilibration_d;
  hsd_e_ = equilibration_e;
  hsd_c_ = cost_scale;
  hsd_hs_diag_csr_pos_ = hs_diag_csr_pos;
  hsd_hs_diag_rows_ = hs_diag_rows;
  hsd_soc_group_starts_ = soc_group_starts;
  hsd_soc_group_dims_ = soc_group_dims;
  hsd_soc_csr_pos_ = soc_csr_pos;
  hsd_soc_cone_slot_ = soc_cone_slot;
  hsd_soc_local_row_ = soc_local_row;
  hsd_soc_local_col_ = soc_local_col;
  hsd_all_soc_starts_ = all_soc_starts;
  hsd_all_soc_dims_ = all_soc_dims;
  hsd_full_row_ptr_ = full_row_ptr;
  hsd_full_col_idx_ = full_col_idx;
  hsd_full_value_pos_ = full_value_pos;
  hsd_zero_dim_ = zero_dim;
  hsd_nonnegative_dim_ = nonnegative_dim;
  hsd_cone_degree_ = cone_degree;
  hsd_epsilon_ = settings.epsilon;
  hsd_terminal_x_ = x;
  hsd_terminal_s_ = s;
  hsd_terminal_z_ = z;
  hsd_terminal_tau_ = tau;
  hsd_terminal_kap_ = kap;
  hsd_seed_x_ = seed_x;
  hsd_seed_s_ = seed_s;
  hsd_seed_z_ = seed_z;
  hsd_seed_tau_ = seed_tau;
  hsd_seed_kap_ = seed_kap;
  hsd_seed_score_ = seed_score;
  hsd_seed_centrality_ = seed_centrality;
  hsd_seed_mu_original_ = seed_mu_original;
  hsd_main_ready_ = true;
  hsd_prepared_ = false;
  hsd_backward_consumed_ = false;

  py::dict result;
  result["x"] = x;
  result["s"] = s;
  result["z"] = z;
  result["tau"] = tau;
  result["kap"] = kap;
  result["converged"] = converged;
  result["primal_infeasible"] = pinf;
  result["dual_infeasible"] = dinf;
  result["backward_seed_x"] = seed_x;
  result["backward_seed_s"] = seed_s;
  result["backward_seed_z"] = seed_z;
  result["backward_seed_tau"] = seed_tau;
  result["backward_seed_kap"] = seed_kap;
  result["backward_seed_score"] = seed_score;
  result["backward_seed_centrality"] = seed_centrality;
  result["backward_seed_mu_original"] = seed_mu_original;
  result["iterations"] = iterations_run;
  result["main_factorizations"] = iterations_run -
      (all_finished ? 1 : 0);
  result["main_solve_rhs"] = 2 * (iterations_run -
      (all_finished ? 1 : 0));
  result["main_solve_reuse_rhs"] = iterations_run -
      (all_finished ? 1 : 0);
  result["guarded_correction_calls"] = guarded_correction_calls;
  result["guarded_correction_rhs"] = guarded_correction_rhs;
  return result;
}


torch::Tensor SolveTape::hsd_px(const torch::Tensor& value) const {
  if (hsd_canonical_operator_) {
    auto product = torch::empty(
        {batch_size_, program_->primal_dimension()}, value.options());
    apply_hsd_p(product, value);
    return product;
  }
  if (hsd_p_is_zero_) return torch::zeros_like(value);
  auto scaled = hsd_d_ * value;
  torch::Tensor product;
  if (hsd_p_.dim() == 2) {
    product = torch::mm(hsd_p_, scaled.transpose(0, 1))
                  .transpose(0, 1);
  } else {
    product = torch::bmm(
        hsd_p_, scaled.unsqueeze(2)).squeeze(2);
  }
  return hsd_c_.unsqueeze(1) * hsd_d_ * product;
}


void SolveTape::apply_hsd_p(
    torch::Tensor output,
    const torch::Tensor& input) const {
  if (hsd_p_is_zero_) {
    output.zero_();
    return;
  }
  if (hsd_p_.dim() == 1) {
    sparse_p_matvec(
        output, hsd_p_, hsd_d_, hsd_c_, input,
        program_->p_csr_row_offsets(), program_->p_csr_columns(),
        program_->p_csr_source());
    return;
  }
  dense_p_matvec(
      output, hsd_p_, hsd_d_, hsd_c_, input, false);
}


torch::Tensor SolveTape::hsd_ax(const torch::Tensor& value) const {
  if (hsd_canonical_operator_) {
    auto product = torch::empty(
        {batch_size_, program_->cone_dimension()}, value.options());
    apply_hsd_a(product, value, false);
    return product;
  }
  auto scaled = hsd_d_ * value;
  torch::Tensor product;
  if (hsd_a_mode_ == 0 || hsd_a_mode_ == 1) {
    product = torch::mm(
        hsd_a_, scaled.transpose(0, 1)).transpose(0, 1);
  } else if (hsd_a_mode_ == 2) {
    product = torch::bmm(
        hsd_a_, scaled.unsqueeze(2)).squeeze(2);
  } else {
    auto terms = hsd_a_ * scaled.index_select(1, hsd_a_cols_);
    product = torch::zeros(
        {batch_size_, program_->cone_dimension()}, value.options());
    product.scatter_add_(
        1, hsd_a_rows_.unsqueeze(0).expand(
               {batch_size_, hsd_a_rows_.numel()}), terms);
  }
  return hsd_e_ * product;
}


torch::Tensor SolveTape::hsd_atz(const torch::Tensor& value) const {
  if (hsd_canonical_operator_) {
    auto product = torch::empty(
        {batch_size_, program_->primal_dimension()}, value.options());
    apply_hsd_a(product, value, true);
    return product;
  }
  auto scaled = hsd_e_ * value;
  torch::Tensor product;
  if (hsd_a_mode_ == 0) {
    product = torch::mm(
        hsd_a_.transpose(0, 1), scaled.transpose(0, 1))
                  .transpose(0, 1);
  } else if (hsd_a_mode_ == 1) {
    product = torch::mm(
        hsd_at_, scaled.transpose(0, 1)).transpose(0, 1);
  } else if (hsd_a_mode_ == 2) {
    product = torch::bmm(
        hsd_a_.transpose(1, 2), scaled.unsqueeze(2)).squeeze(2);
  } else {
    auto terms = hsd_a_ * scaled.index_select(1, hsd_a_rows_);
    product = torch::zeros(
        {batch_size_, program_->primal_dimension()}, value.options());
    product.scatter_add_(
        1, hsd_a_cols_.unsqueeze(0).expand(
               {batch_size_, hsd_a_cols_.numel()}), terms);
  }
  return hsd_d_ * product;
}


void SolveTape::apply_hsd_a(
    torch::Tensor output,
    const torch::Tensor& input,
    bool transpose) const {
  if (hsd_a_csr_.defined()) {
    const auto& sparse = transpose ? hsd_at_csr_ : hsd_a_csr_;
    const auto& input_scale = transpose ? hsd_e_ : hsd_d_;
    const auto& output_scale = transpose ? hsd_d_ : hsd_e_;
    auto scaled = input_scale * input;
    auto product = at::_sparse_mm(
        sparse, scaled.transpose(0, 1)).transpose(0, 1);
    output.copy_(output_scale * product);
    return;
  }
  sparse_a_matvec(
      output, hsd_a_, hsd_d_, hsd_e_, input,
      transpose ? program_->at_csr_row_offsets()
                : program_->a_csr_row_offsets(),
      transpose ? program_->at_csr_source()
                : program_->a_csr_source(),
      program_->a_pattern_rows(), program_->a_pattern_columns(),
      transpose);
}

}  // namespace grakone
