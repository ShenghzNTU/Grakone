#pragma once

// The functions implemented in the .cu files of this directory. Their tensors
// are contiguous and already on the GPU; shapes and types are checked by the
// callers.

#include <torch/extension.h>

#include <vector>

// Second-order cones: scaling, products with H, step lengths, offsets.
void scatter_soc_blocks(
    torch::Tensor values,
    const torch::Tensor& blocks,
    const torch::Tensor& csr_pos,
    const torch::Tensor& cone_slot,
    const torch::Tensor& local_row,
    const torch::Tensor& local_col);

void soc_nt_scaling(
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    torch::Tensor eta,
    torch::Tensor w,
    torch::Tensor lam,
    torch::Tensor hs,
    bool common_rescale,
    bool materialize_h);

void soc_apply_h(
    torch::Tensor target,
    const torch::Tensor& value,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    double alpha);

void soc_block_matvec(
    torch::Tensor target,
    const torch::Tensor& value,
    const torch::Tensor& starts,
    const torch::Tensor& blocks_tensor);

void soc_step_length(
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& ds,
    const torch::Tensor& dz,
    const torch::Tensor& starts,
    const torch::Tensor& dims,
    torch::Tensor bound);

void soc_combined_offset(
    torch::Tensor output,
    const torch::Tensor& ds,
    const torch::Tensor& dz,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& lam,
    const torch::Tensor& multiplier,
    const torch::Tensor& target);

void soc_centering_offsets(
    torch::Tensor offset,
    torch::Tensor h_tau,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& lam,
    const torch::Tensor& target,
    const torch::Tensor& beta,
    bool write_h_tau);

void soc_complementarity(
    torch::Tensor output,
    const torch::Tensor& starts,
    const torch::Tensor& lam,
    const torch::Tensor& target);

void soc_clamp(
    torch::Tensor s,
    torch::Tensor z,
    const torch::Tensor& starts,
    const torch::Tensor& dims);

void soc_shift_to_interior(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& starts,
    const torch::Tensor& dims);

// Interior-point iterate: start, residuals, convergence, certificates, update.
void hsd_rescale(
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kap);

void hsd_rescale_active(
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kap,
    const torch::Tensor& finished);

void hsd_update_certificates(
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& px,
    const torch::Tensor& rx,
    const torch::Tensor& rz,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& c,
    const torch::Tensor& gate,
    torch::Tensor pinf,
    torch::Tensor dinf,
    double tolerance_abs,
    double tolerance_rel);

void hsd_convergence(
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& px,
    const torch::Tensor& rx,
    const torch::Tensor& rz,
    const torch::Tensor& q,
    const torch::Tensor& b,
    torch::Tensor mu,
    torch::Tensor converged,
    int64_t zero_dim,
    int64_t cone_degree,
    double tolerance_gap_abs,
    double tolerance_gap_rel,
    double tolerance_feas);

void hsd_update_state(
    torch::Tensor x, torch::Tensor s, torch::Tensor z,
    torch::Tensor tau, torch::Tensor kap,
    const torch::Tensor& dx, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& dtau,
    const torch::Tensor& dkap, const torch::Tensor& alpha,
    const torch::Tensor& finished, int64_t zero_dim,
    int64_t nonnegative_dim);

void initial_kkt(
    torch::Tensor values,
    const torch::Tensor& hs_positions,
    const torch::Tensor& diagonal_positions);

void pack_initial_rhs(
    torch::Tensor rhs,
    const torch::Tensor& q,
    const torch::Tensor& b,
    bool linear_program);

void recover_initial(
    const torch::Tensor& solution,
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kappa,
    const torch::Tensor& soc_starts,
    const torch::Tensor& soc_dims,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    bool linear_program);

void hsd_recover_output(
    torch::Tensor x_solution,
    torch::Tensor s_solution,
    torch::Tensor z_solution,
    torch::Tensor objective,
    torch::Tensor status,
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& converged,
    const torch::Tensor& primal_infeasible,
    const torch::Tensor& dual_infeasible,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& c,
    const torch::Tensor& p,
    const torch::Tensor& q,
    const torch::Tensor& p_row_offsets,
    const torch::Tensor& p_columns,
    const torch::Tensor& p_source,
    bool p_is_zero);

void hsd_residual(
    torch::Tensor rx,
    torch::Tensor rz,
    const torch::Tensor& px,
    const torch::Tensor& atz,
    const torch::Tensor& ax,
    const torch::Tensor& s,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& tau);

void checkpoint_complementarity_base(
    torch::Tensor complementarity,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& mu,
    int64_t zero_dim,
    int64_t nonnegative_dim);

void checkpoint_finalize(
    const torch::Tensor& x,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& mu,
    const torch::Tensor& cost_scale,
    const torch::Tensor& complementarity,
    const torch::Tensor& finished,
    torch::Tensor seed_x,
    torch::Tensor seed_s,
    torch::Tensor seed_z,
    torch::Tensor seed_tau,
    torch::Tensor seed_kap,
    torch::Tensor seed_score,
    torch::Tensor seed_centrality,
    torch::Tensor seed_mu_original,
    double target_mu);

void convergence_gate(
    torch::Tensor converged,
    torch::Tensor gate,
    const torch::Tensor& newly_converged,
    const torch::Tensor& finished,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    double tolerance_ktratio);

bool finish_status(
    const torch::Tensor& converged,
    const torch::Tensor& primal_infeasible,
    const torch::Tensor& dual_infeasible,
    torch::Tensor finished,
    torch::Tensor control);

// Interior-point search directions: right-hand sides, recovery, borders, step bound.
void hsd_pack_affine_rhs(
    torch::Tensor ds_aff, torch::Tensor rhs_aff,
    const torch::Tensor& s, const torch::Tensor& rx,
    const torch::Tensor& rz, const torch::Tensor& q,
    const torch::Tensor& b);

void hsd_recover_affine_ds(
    torch::Tensor ds1, torch::Tensor ds2,
    const torch::Tensor& s, const torch::Tensor& dz1,
    const torch::Tensor& dz2, const torch::Tensor& hs_nn,
    int64_t zero_dim, int64_t nonnegative_dim);

void hsd_combine_directions(
    torch::Tensor dx, torch::Tensor dz, torch::Tensor ds,
    const torch::Tensor& dx1, const torch::Tensor& dz1,
    const torch::Tensor& ds1, const torch::Tensor& dx2,
    const torch::Tensor& dz2, const torch::Tensor& ds2,
    const torch::Tensor& dtau);

void hsd_corrector_offsets(
    torch::Tensor ds_comb, torch::Tensor sigma,
    torch::Tensor m_scale, torch::Tensor kap_comb,
    const torch::Tensor& alpha_aff, const torch::Tensor& mu,
    const torch::Tensor& dtau_aff, const torch::Tensor& dkap_aff,
    const torch::Tensor& tau, const torch::Tensor& kap,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& ds_aff, const torch::Tensor& dz_aff,
    int64_t zero_dim, int64_t nonnegative_dim,
    bool first_iteration);

void hsd_pack_combined_rhs(
    torch::Tensor rhs, const torch::Tensor& ds_comb,
    const torch::Tensor& rx, const torch::Tensor& rz,
    const torch::Tensor& sigma);

void hsd_recover_combined_ds(
    torch::Tensor ds1, const torch::Tensor& ds_comb,
    const torch::Tensor& dz1, const torch::Tensor& hs_nn,
    int64_t zero_dim, int64_t nonnegative_dim);

void hsd_step_bound(
    torch::Tensor alpha, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& dtau,
    const torch::Tensor& dkap, const torch::Tensor& cone_bound,
    const torch::Tensor& finished, int64_t zero_dim,
    int64_t nonnegative_dim, double step_fraction,
    bool mask_finished);

void pack_affine_rhs_major(
    torch::Tensor ds_aff,
    torch::Tensor rhs,
    const torch::Tensor& s,
    const torch::Tensor& rx,
    const torch::Tensor& rz,
    const torch::Tensor& q,
    const torch::Tensor& b);

void hsd_affine_border(
    const torch::Tensor& x,
    const torch::Tensor& z,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& px,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& dx1,
    const torch::Tensor& dz1,
    const torch::Tensor& p_dx1,
    const torch::Tensor& dx2,
    const torch::Tensor& dz2,
    const torch::Tensor& p_dx2,
    const torch::Tensor& difference,
    const torch::Tensor& p_difference,
    torch::Tensor r_tau,
    torch::Tensor tau_denominator,
    torch::Tensor d_tau,
    torch::Tensor d_kap,
    double denominator_floor);

void hsd_difference(
    torch::Tensor difference,
    const torch::Tensor& dx2,
    const torch::Tensor& x,
    const torch::Tensor& tau);

void hsd_combined_border(
    const torch::Tensor& x,
    const torch::Tensor& tau,
    const torch::Tensor& kap,
    const torch::Tensor& px,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& dx,
    const torch::Tensor& dz,
    const torch::Tensor& p_dx,
    const torch::Tensor& sigma,
    const torch::Tensor& kap_combined,
    const torch::Tensor& r_tau,
    const torch::Tensor& tau_denominator,
    torch::Tensor d_tau,
    torch::Tensor d_kap);

// Centering before the backward pass.
void row_divide(
    torch::Tensor output,
    const torch::Tensor& input,
    const torch::Tensor& denominator);

void hsd_centering_ray(
    const torch::Tensor& x, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& px,
    const torch::Tensor& ax, const torch::Tensor& atz,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& cost_scale,
    const torch::Tensor& checkpoint_mu,
    torch::Tensor ray_gx0, torch::Tensor ray_gz0,
    torch::Tensor ray_gt0, torch::Tensor target,
    int64_t zero_dim, int64_t cone_degree,
    double backward_mu, double checkpoint_band);

void hsd_centering_complementarity_base(
    torch::Tensor complementarity,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& target,
    int64_t zero_dim, int64_t nonnegative_dim);

void hsd_centering_residual(
    const torch::Tensor& x, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& px,
    const torch::Tensor& ax, const torch::Tensor& atz,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& target, const torch::Tensor& ray_gx0,
    const torch::Tensor& ray_gz0, const torch::Tensor& ray_gt0,
    const torch::Tensor& complementarity,
    torch::Tensor gx, torch::Tensor gz, torch::Tensor gt,
    torch::Tensor kt, torch::Tensor merit, torch::Tensor phi,
    torch::Tensor dual_residual, torch::Tensor primal_residual,
    torch::Tensor complementarity_residual,
    torch::Tensor scalar_residual);

void hsd_centering_offsets(
    torch::Tensor hs_nn, torch::Tensor offset, torch::Tensor h_tau,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& target, const torch::Tensor& beta,
    int64_t zero_dim, int64_t nonnegative_dim);

void hsd_centering_pack_rhs(
    torch::Tensor rhs, torch::Tensor r3, torch::Tensor r5,
    const torch::Tensor& gx, const torch::Tensor& gz,
    const torch::Tensor& gt, const torch::Tensor& kt,
    const torch::Tensor& offset, const torch::Tensor& h_tau,
    const torch::Tensor& q, const torch::Tensor& b,
    const torch::Tensor& active);

void hsd_centering_recover_direction(
    const torch::Tensor& solution, const torch::Tensor& q,
    const torch::Tensor& b, const torch::Tensor& xi,
    const torch::Tensor& pxi, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& r3,
    const torch::Tensor& r5, const torch::Tensor& offset,
    const torch::Tensor& h_tau, const torch::Tensor& hs_nn,
    const torch::Tensor& active, torch::Tensor dx, torch::Tensor ds,
    torch::Tensor dz, torch::Tensor d_tau, torch::Tensor d_kap,
    int64_t zero_dim, int64_t nonnegative_dim, double tiny);

void hsd_centering_step(
    torch::Tensor alpha, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& d_tau,
    const torch::Tensor& d_kap, const torch::Tensor& soc_bound,
    const torch::Tensor& active, int64_t zero_dim,
    int64_t nonnegative_dim, double step_fraction);

void hsd_centering_final_data(
    const torch::Tensor& target, const torch::Tensor& cost_scale,
    const torch::Tensor& tau, const torch::Tensor& q,
    const torch::Tensor& b, const torch::Tensor& xi,
    const torch::Tensor& pxi, const torch::Tensor& ray_gx0,
    const torch::Tensor& ray_gz0, const torch::Tensor& ray_gt0,
    torch::Tensor beta, torch::Tensor mu_g,
    torch::Tensor adjoint_p, torch::Tensor adjoint_a,
    torch::Tensor adjoint_d, torch::Tensor adjoint_t);

void hsd_centering_trial_state(
    torch::Tensor trial_x, torch::Tensor trial_s, torch::Tensor trial_z,
    torch::Tensor trial_tau, torch::Tensor trial_kap,
    const torch::Tensor& x, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& dx,
    const torch::Tensor& ds, const torch::Tensor& dz,
    const torch::Tensor& d_tau, const torch::Tensor& d_kap,
    const torch::Tensor& alpha);

int hsd_centering_active(
    const torch::Tensor& merit, const torch::Tensor& risk, torch::Tensor active,
    torch::Tensor accepted, torch::Tensor steps,
    torch::Tensor control, int64_t iteration, double tolerance);

bool hsd_centering_accept(
    const torch::Tensor& active, torch::Tensor accepted,
    torch::Tensor trial_alpha, torch::Tensor full_merit,
    const torch::Tensor& current_merit, const torch::Tensor& current_phi,
    const torch::Tensor& trial_merit, const torch::Tensor& trial_phi,
    torch::Tensor control, int64_t line_search_iteration,
    bool refresh_k, double tolerance);

bool hsd_centering_watchdog(
    torch::Tensor accepted, torch::Tensor trial_alpha,
    const torch::Tensor& full_alpha, const torch::Tensor& full_merit,
    const torch::Tensor& current_merit, torch::Tensor control,
    bool refresh_k, double watchdog_ratio);

void hsd_centering_update(
    torch::Tensor x, torch::Tensor s, torch::Tensor z,
    torch::Tensor tau, torch::Tensor kap,
    const torch::Tensor& dx, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& d_tau,
    const torch::Tensor& d_kap, const torch::Tensor& alpha);

// Backward pass: the adjoint system and the vector-Jacobian products.
void hsd_adjoint_initial_rhs(
    const torch::Tensor& dl_dx, const torch::Tensor& equilibration_d,
    const torch::Tensor& prepared_x, const torch::Tensor& prepared_tau,
    torch::Tensor gx, torch::Tensor gz, torch::Tensor gs,
    torch::Tensor gt, torch::Tensor gk);

void hsd_apply_diagonal_h(
    torch::Tensor output, const torch::Tensor& input,
    const torch::Tensor& hs_nn, int64_t zero_dim,
    int64_t nonnegative_dim);

void hsd_adjoint_pack_rhs(
    torch::Tensor rhs, const torch::Tensor& gx,
    const torch::Tensor& gz, const torch::Tensor& hgs,
    const torch::Tensor& adjoint_p, const torch::Tensor& b);

void hsd_adjoint_recover(
    const torch::Tensor& first_solution,
    const torch::Tensor& border_solution,
    const torch::Tensor& adjoint_a,
    const torch::Tensor& adjoint_d, const torch::Tensor& h_tau,
    const torch::Tensor& adjoint_t, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& beta,
    const torch::Tensor& gs, const torch::Tensor& gt,
    const torch::Tensor& gk, torch::Tensor l1, torch::Tensor l2,
    torch::Tensor l3, torch::Tensor l4, torch::Tensor l5,
    double tiny);

void hsd_adjoint_residual(
    const torch::Tensor& rhs_x, const torch::Tensor& rhs_z,
    const torch::Tensor& rhs_s, const torch::Tensor& rhs_t,
    const torch::Tensor& rhs_k, const torch::Tensor& l1,
    const torch::Tensor& l2, const torch::Tensor& l3,
    const torch::Tensor& l4, const torch::Tensor& l5,
    const torch::Tensor& px_l1, const torch::Tensor& at_l2,
    const torch::Tensor& ax_l1, const torch::Tensor& h_l4,
    const torch::Tensor& adjoint_p, const torch::Tensor& adjoint_a,
    const torch::Tensor& adjoint_d, const torch::Tensor& adjoint_t,
    const torch::Tensor& h_tau, const torch::Tensor& b,
    const torch::Tensor& tau, const torch::Tensor& kap,
    const torch::Tensor& beta, torch::Tensor residual_x,
    torch::Tensor residual_z, torch::Tensor residual_s,
    torch::Tensor residual_t, torch::Tensor residual_k,
    torch::Tensor relative);

bool hsd_adjoint_active(
    const torch::Tensor& relative, torch::Tensor active,
    torch::Tensor control, double tolerance);

void hsd_adjoint_add(
    torch::Tensor out_x, torch::Tensor out_z, torch::Tensor out_s,
    torch::Tensor out_t, torch::Tensor out_k,
    const torch::Tensor& left_x, const torch::Tensor& left_z,
    const torch::Tensor& left_s, const torch::Tensor& left_t,
    const torch::Tensor& left_k, const torch::Tensor& right_x,
    const torch::Tensor& right_z, const torch::Tensor& right_s,
    const torch::Tensor& right_t, const torch::Tensor& right_k);

bool hsd_adjoint_accept(
    torch::Tensor l1, torch::Tensor l2, torch::Tensor l3,
    torch::Tensor l4, torch::Tensor l5,
    torch::Tensor residual_x, torch::Tensor residual_z,
    torch::Tensor residual_s, torch::Tensor residual_t,
    torch::Tensor residual_k,
    const torch::Tensor& candidate_l1,
    const torch::Tensor& candidate_l2,
    const torch::Tensor& candidate_l3,
    const torch::Tensor& candidate_l4,
    const torch::Tensor& candidate_l5,
    const torch::Tensor& candidate_residual_x,
    const torch::Tensor& candidate_residual_z,
    const torch::Tensor& candidate_residual_s,
    const torch::Tensor& candidate_residual_t,
    const torch::Tensor& candidate_residual_k,
    const torch::Tensor& active,
    torch::Tensor current_relative,
    const torch::Tensor& candidate_relative,
    torch::Tensor control);

void hsd_adjoint_vjp(
    const torch::Tensor& l1, const torch::Tensor& l2,
    const torch::Tensor& l3, const torch::Tensor& prepared_x,
    const torch::Tensor& prepared_z, const torch::Tensor& prepared_tau,
    const torch::Tensor& equilibration_d,
    const torch::Tensor& equilibration_e,
    const torch::Tensor& cost_scale, torch::Tensor dq,
    torch::Tensor db, torch::Tensor a_left1, torch::Tensor a_right1,
    torch::Tensor a_left2, torch::Tensor a_right2,
    torch::Tensor dP);

// KKT matrix: assembly of P, A and the scaling blocks, products with P and A.
void assemble_pa(
    torch::Tensor kkt,
    const torch::Tensor& p,
    const torch::Tensor& a,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& c,
    const torch::Tensor& p_positions,
    const torch::Tensor& p_rows,
    const torch::Tensor& p_columns,
    const torch::Tensor& a_positions,
    const torch::Tensor& a_rows,
    const torch::Tensor& a_columns,
    const torch::Tensor& a_source,
    double epsilon,
    bool p_is_zero);

void dense_p_matvec(
    torch::Tensor output,
    const torch::Tensor& p,
    const torch::Tensor& d,
    const torch::Tensor& c,
    const torch::Tensor& input,
    bool p_is_zero);

void sparse_p_matvec(
    torch::Tensor output,
    const torch::Tensor& p,
    const torch::Tensor& d,
    const torch::Tensor& c,
    const torch::Tensor& input,
    const torch::Tensor& row_offsets,
    const torch::Tensor& columns,
    const torch::Tensor& source);

void sparse_a_matvec(
    torch::Tensor output,
    const torch::Tensor& a,
    const torch::Tensor& d,
    const torch::Tensor& e,
    const torch::Tensor& input,
    const torch::Tensor& row_offsets,
    const torch::Tensor& source_order,
    const torch::Tensor& pattern_rows,
    const torch::Tensor& pattern_columns,
    bool transpose);

void assemble_diagonal_scaling(
    torch::Tensor values,
    torch::Tensor hs_nn,
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& diagonal_positions,
    const torch::Tensor& diagonal_rows,
    int64_t zero_dim,
    int64_t nonnegative_dim,
    double zero_diagonal,
    double epsilon);

void assemble_soc_scaling_implicit(
    torch::Tensor values,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& csr_positions,
    const torch::Tensor& cone_slots,
    const torch::Tensor& local_rows,
    const torch::Tensor& local_columns,
    double epsilon);

// Refinement of linear solves: residuals, corrections, acceptance.
std::vector<torch::Tensor> guarded_residual(
    const torch::Tensor& values,
    const torch::Tensor& row_ptr,
    const torch::Tensor& col_idx,
    const torch::Tensor& value_pos,
    const torch::Tensor& rhs,
    const torch::Tensor& solution);

int guarded_residual_rhs_major(
    const torch::Tensor& values,
    const torch::Tensor& row_offsets,
    const torch::Tensor& columns,
    const torch::Tensor& value_positions,
    const torch::Tensor& rhs,
    const torch::Tensor& solution,
    torch::Tensor residual,
    torch::Tensor error,
    torch::Tensor active,
    torch::Tensor control,
    double tolerance,
    bool synchronize,
    bool row_scaled);

void mask_rhs_major(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& active);

void mask_selected_rhs_major(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& active,
    int64_t selected_rhs);

void add_rhs_major(
    torch::Tensor target,
    const torch::Tensor& left,
    const torch::Tensor& right);

void add_selected_rhs_major(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& selected_correction,
    int64_t selected_rhs);

int accept_guarded_candidate(
    torch::Tensor solution,
    torch::Tensor residual,
    torch::Tensor error,
    torch::Tensor active,
    const torch::Tensor& candidate,
    const torch::Tensor& candidate_residual,
    const torch::Tensor& candidate_error,
    const torch::Tensor& candidate_active,
    torch::Tensor control);

// Ruiz equilibration.
void soc_ruiz_geomean(
    torch::Tensor e_step,
    const torch::Tensor& nonzero,
    const torch::Tensor& starts,
    const torch::Tensor& dims);

std::vector<torch::Tensor> ruiz_shared_sparse(
    const torch::Tensor& p,
    const torch::Tensor& p_rows,
    const torch::Tensor& p_cols,
    const torch::Tensor& a_values,
    const torch::Tensor& a_rows,
    const torch::Tensor& a_cols,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& soc_starts,
    const torch::Tensor& soc_dims,
    int64_t m,
    int64_t n,
    int64_t max_iter,
    double min_scale,
    double max_scale,
    bool p_is_zero);

std::vector<torch::Tensor> ruiz_sparse_per_sample(
    const torch::Tensor& p,
    const torch::Tensor& p_rows,
    const torch::Tensor& p_columns,
    const torch::Tensor& a,
    const torch::Tensor& a_rows,
    const torch::Tensor& a_columns,
    const torch::Tensor& q,
    const torch::Tensor& b,
    const torch::Tensor& soc_starts,
    const torch::Tensor& soc_dims,
    int64_t max_iterations,
    double min_scale,
    double max_scale,
    bool p_is_zero);
