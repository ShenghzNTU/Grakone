#include <torch/extension.h>

#include "kernels.hpp"
#include "solver.hpp"

#include <vector>

namespace {

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_same_float(
    const torch::Tensor& reference,
    const torch::Tensor& tensor,
    const char* name) {
  check_cuda_contiguous(tensor, name);
  TORCH_CHECK(tensor.scalar_type() == reference.scalar_type(),
              name, " has the wrong dtype");
}

void check_same_float_cuda(
    const torch::Tensor& reference,
    const torch::Tensor& tensor,
    const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == reference.scalar_type(),
              name, " has the wrong dtype");
}

void check_index_vector(const torch::Tensor& tensor, const char* name) {
  check_cuda_contiguous(tensor, name);
  TORCH_CHECK(tensor.dim() == 1 && tensor.scalar_type() == torch::kInt64,
              name, " must be a contiguous int64 vector");
}

}  // namespace

std::vector<torch::Tensor> checked_guarded_residual(
    const torch::Tensor& values,
    const torch::Tensor& row_ptr,
    const torch::Tensor& col_idx,
    const torch::Tensor& value_pos,
    const torch::Tensor& rhs,
    const torch::Tensor& solution) {
  TORCH_CHECK(values.is_cuda(), "values must be CUDA");
  TORCH_CHECK(rhs.is_cuda() && solution.is_cuda(),
              "rhs and solution must be CUDA");
  TORCH_CHECK(row_ptr.is_cuda() && col_idx.is_cuda() && value_pos.is_cuda(),
              "CSR maps must be CUDA");
  return guarded_residual(
      values, row_ptr, col_idx, value_pos, rhs, solution);
}

void checked_scatter_soc_blocks(
    torch::Tensor values,
    const torch::Tensor& blocks,
    const torch::Tensor& csr_pos,
    const torch::Tensor& cone_slot,
    const torch::Tensor& local_row,
    const torch::Tensor& local_col) {
  TORCH_CHECK(values.is_cuda() && blocks.is_cuda(),
              "values and blocks must be CUDA");
  TORCH_CHECK(csr_pos.is_cuda() && cone_slot.is_cuda()
              && local_row.is_cuda() && local_col.is_cuda(),
              "SOC assembly maps must be CUDA");
  scatter_soc_blocks(
      values, blocks, csr_pos, cone_slot, local_row, local_col);
}

void checked_soc_nt_scaling(
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    torch::Tensor eta,
    torch::Tensor w,
    torch::Tensor lam,
    torch::Tensor hs,
    bool common_rescale) {
  check_cuda_contiguous(s, "s");
  check_same_float(s, z, "z");
  check_same_float(s, eta, "eta");
  check_same_float(s, w, "w");
  check_same_float(s, lam, "lam");
  check_same_float(s, hs, "hs");
  check_index_vector(starts, "starts");
  TORCH_CHECK(s.dim() == 2 && z.sizes() == s.sizes(),
              "s and z must have shape (B, m)");
  TORCH_CHECK(eta.dim() == 2 && w.dim() == 3 && lam.dim() == 3
              && hs.dim() == 4, "invalid SOC scaling output ranks");
  TORCH_CHECK(eta.size(0) == s.size(0) && eta.size(1) == starts.numel(),
              "eta shape does not match s/starts");
  TORCH_CHECK(w.size(0) == s.size(0) && w.size(1) == starts.numel()
              && lam.sizes() == w.sizes(), "w/lam shapes differ");
  TORCH_CHECK(hs.size(0) == s.size(0) && hs.size(1) == starts.numel()
              && hs.size(2) == w.size(2) && hs.size(3) == w.size(2),
              "hs shape does not match w");
  soc_nt_scaling(
      s, z, starts, eta, w, lam, hs, common_rescale, true);
}

void checked_soc_apply_h(
    torch::Tensor target,
    const torch::Tensor& value,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    double alpha) {
  check_cuda_contiguous(target, "target");
  check_same_float_cuda(target, value, "value");
  check_same_float(target, eta, "eta");
  check_same_float(target, w, "w");
  check_index_vector(starts, "starts");
  TORCH_CHECK(target.dim() == 2 && value.sizes() == target.sizes(),
              "target/value shapes differ");
  TORCH_CHECK(eta.dim() == 2 && w.dim() == 3,
              "eta/w have invalid ranks");
  soc_apply_h(target, value, starts, eta, w, alpha);
}

void checked_soc_block_matvec(
    torch::Tensor target,
    const torch::Tensor& value,
    const torch::Tensor& starts,
    const torch::Tensor& blocks) {
  check_cuda_contiguous(target, "target");
  check_same_float_cuda(target, value, "value");
  check_same_float(target, blocks, "blocks");
  check_index_vector(starts, "starts");
  TORCH_CHECK(target.dim() == 2 && value.sizes() == target.sizes(),
              "target/value shapes differ");
  TORCH_CHECK(blocks.dim() == 4, "blocks must have shape (B,G,d,d)");
  soc_block_matvec(target, value, starts, blocks);
}

void checked_soc_step_length(
    const torch::Tensor& s,
    const torch::Tensor& z,
    const torch::Tensor& ds,
    const torch::Tensor& dz,
    const torch::Tensor& starts,
    const torch::Tensor& dims,
    torch::Tensor bound) {
  check_cuda_contiguous(s, "s");
  check_same_float_cuda(s, z, "z");
  check_same_float_cuda(s, ds, "ds");
  check_same_float_cuda(s, dz, "dz");
  check_same_float(s, bound, "bound");
  check_index_vector(starts, "starts");
  check_index_vector(dims, "dims");
  TORCH_CHECK(z.sizes() == s.sizes() && ds.sizes() == s.sizes()
              && dz.sizes() == s.sizes(), "SOC step input shapes differ");
  TORCH_CHECK(starts.numel() == dims.numel(), "starts/dims lengths differ");
  TORCH_CHECK(bound.dim() == 1 && bound.size(0) == s.size(0),
              "bound must have shape (B,)");
  soc_step_length(s, z, ds, dz, starts, dims, bound);
}

void checked_soc_combined_offset(
    torch::Tensor output,
    const torch::Tensor& ds,
    const torch::Tensor& dz,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& lam,
    const torch::Tensor& multiplier,
    const torch::Tensor& target) {
  check_cuda_contiguous(output, "output");
  for (const auto& item : {std::pair<const torch::Tensor*, const char*>{&eta, "eta"},
                           {&w, "w"}, {&lam, "lam"},
                           {&multiplier, "multiplier"}, {&target, "target"}}) {
    check_same_float(output, *item.first, item.second);
  }
  check_same_float_cuda(output, ds, "ds");
  check_same_float_cuda(output, dz, "dz");
  check_same_float_cuda(output, z, "z");
  check_index_vector(starts, "starts");
  soc_combined_offset(
      output, ds, dz, z, starts, eta, w, lam, multiplier, target);
}

void checked_soc_centering_offsets(
    torch::Tensor offset,
    torch::Tensor h_tau,
    const torch::Tensor& z,
    const torch::Tensor& starts,
    const torch::Tensor& eta,
    const torch::Tensor& w,
    const torch::Tensor& lam,
    const torch::Tensor& target,
    const torch::Tensor& beta,
    bool write_h_tau) {
  check_cuda_contiguous(offset, "offset");
  for (const auto& item : {std::pair<const torch::Tensor*, const char*>{&h_tau, "h_tau"},
                           {&z, "z"}, {&eta, "eta"}, {&w, "w"},
                           {&lam, "lam"}, {&target, "target"}, {&beta, "beta"}}) {
    check_same_float(offset, *item.first, item.second);
  }
  check_index_vector(starts, "starts");
  soc_centering_offsets(
      offset, h_tau, z, starts, eta, w, lam, target, beta, write_h_tau);
}

void checked_soc_complementarity(
    torch::Tensor output,
    const torch::Tensor& starts,
    const torch::Tensor& lam,
    const torch::Tensor& target) {
  check_cuda_contiguous(output, "output");
  check_same_float(output, lam, "lam");
  check_same_float(output, target, "target");
  check_index_vector(starts, "starts");
  soc_complementarity(output, starts, lam, target);
}

void checked_soc_clamp(
    torch::Tensor s,
    torch::Tensor z,
    const torch::Tensor& starts,
    const torch::Tensor& dims) {
  check_cuda_contiguous(s, "s");
  check_same_float(s, z, "z");
  check_index_vector(starts, "starts");
  check_index_vector(dims, "dims");
  TORCH_CHECK(s.sizes() == z.sizes(), "s/z shapes differ");
  TORCH_CHECK(starts.numel() == dims.numel(), "starts/dims lengths differ");
  soc_clamp(s, z, starts, dims);
}

void checked_soc_shift_to_interior(
    torch::Tensor target,
    const torch::Tensor& source,
    const torch::Tensor& starts,
    const torch::Tensor& dims) {
  check_cuda_contiguous(target, "target");
  check_same_float_cuda(target, source, "source");
  check_index_vector(starts, "starts");
  check_index_vector(dims, "dims");
  TORCH_CHECK(target.dim() == 2 && source.sizes() == target.sizes(),
              "target/source must have the same shape (B,m)");
  TORCH_CHECK(starts.numel() == dims.numel(), "starts/dims lengths differ");
  soc_shift_to_interior(target, source, starts, dims);
}

void checked_hsd_rescale(
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kap) {
  check_cuda_contiguous(x, "x");
  check_same_float(x, s, "s");
  check_same_float(x, z, "z");
  check_same_float(x, tau, "tau");
  check_same_float(x, kap, "kap");
  TORCH_CHECK(x.dim() == 2 && s.dim() == 2 && z.sizes() == s.sizes(),
              "x/s/z must have shapes (B,n)/(B,m)/(B,m)");
  TORCH_CHECK(tau.dim() == 1 && kap.sizes() == tau.sizes(),
              "tau/kap must have shape (B,)");
  TORCH_CHECK(x.size(0) == s.size(0) && x.size(0) == tau.size(0),
              "HSD state batch dimensions differ");
  hsd_rescale(x, s, z, tau, kap);
}

void checked_hsd_rescale_active(
    torch::Tensor x,
    torch::Tensor s,
    torch::Tensor z,
    torch::Tensor tau,
    torch::Tensor kap,
    const torch::Tensor& finished) {
  check_cuda_contiguous(x, "x");
  check_same_float(x, s, "s");
  check_same_float(x, z, "z");
  check_same_float(x, tau, "tau");
  check_same_float(x, kap, "kap");
  check_cuda_contiguous(finished, "finished");
  TORCH_CHECK(finished.scalar_type() == torch::kBool,
              "finished must be bool");
  TORCH_CHECK(x.dim() == 2 && s.dim() == 2 && z.sizes() == s.sizes(),
              "x/s/z must have shapes (B,n)/(B,m)/(B,m)");
  TORCH_CHECK(tau.dim() == 1 && kap.sizes() == tau.sizes(),
              "tau/kap must have shape (B,)");
  TORCH_CHECK(finished.dim() == 1 && finished.size(0) == x.size(0),
              "finished must have shape (B,)");
  TORCH_CHECK(x.size(0) == s.size(0) && x.size(0) == tau.size(0),
              "HSD state batch dimensions differ");
  hsd_rescale_active(x, s, z, tau, kap, finished);
}

void checked_hsd_update_certificates(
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
    double tolerance_rel) {
  check_cuda_contiguous(x, "x");
  for (const auto& item : {
           std::pair<const torch::Tensor*, const char*>{&s, "s"},
           {&z, "z"}, {&tau, "tau"}, {&px, "px"}, {&rx, "rx"},
           {&rz, "rz"}}) {
    check_same_float(x, *item.first, item.second);
  }
  // q, b, d, e and c may be expanded or transposed views. The kernel reads
  // them through their strides, so nothing is copied at every iteration.
  for (const auto& item : {
           std::pair<const torch::Tensor*, const char*>{&q, "q"},
           {&b, "b"}, {&d, "d"}, {&e, "e"}, {&c, "c"}}) {
    check_same_float_cuda(x, *item.first, item.second);
  }
  for (const auto& item : {
           std::pair<const torch::Tensor*, const char*>{&gate, "gate"},
           {&pinf, "pinf"}, {&dinf, "dinf"}}) {
    check_cuda_contiguous(*item.first, item.second);
    TORCH_CHECK(item.first->scalar_type() == torch::kBool,
                item.second, " must be bool");
  }
  TORCH_CHECK(x.dim() == 2 && q.sizes() == x.sizes()
              && d.sizes() == x.sizes() && px.sizes() == x.sizes()
              && rx.sizes() == x.sizes(), "invalid primal shapes");
  TORCH_CHECK(s.dim() == 2 && z.sizes() == s.sizes()
              && b.sizes() == s.sizes() && e.sizes() == s.sizes()
              && rz.sizes() == s.sizes(), "invalid cone shapes");
  TORCH_CHECK(tau.dim() == 1 && c.sizes() == tau.sizes()
              && gate.sizes() == tau.sizes()
              && pinf.sizes() == tau.sizes()
              && dinf.sizes() == tau.sizes(), "invalid batch-vector shapes");
  TORCH_CHECK(x.size(0) == s.size(0) && x.size(0) == tau.size(0),
              "certificate batch dimensions differ");
  hsd_update_certificates(
      x, s, z, tau, px, rx, rz, q, b, d, e, c, gate, pinf, dinf,
      tolerance_abs, tolerance_rel);
}

void checked_hsd_convergence(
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
    double tolerance_feas) {
  check_cuda_contiguous(x, "x");
  for (const auto& item : {
           std::pair<const torch::Tensor*, const char*>{&s, "s"},
           {&z, "z"}, {&tau, "tau"}, {&kap, "kap"}, {&px, "px"},
           {&rx, "rx"}, {&rz, "rz"}, {&mu, "mu"}}) {
    check_same_float(x, *item.first, item.second);
  }
  check_same_float_cuda(x, q, "q");
  check_same_float_cuda(x, b, "b");
  check_cuda_contiguous(converged, "converged");
  TORCH_CHECK(converged.scalar_type() == torch::kBool,
              "converged must be bool");
  TORCH_CHECK(x.dim() == 2 && q.sizes() == x.sizes()
              && px.sizes() == x.sizes() && rx.sizes() == x.sizes(),
              "invalid primal convergence shapes");
  TORCH_CHECK(s.dim() == 2 && z.sizes() == s.sizes()
              && b.sizes() == s.sizes() && rz.sizes() == s.sizes(),
              "invalid cone convergence shapes");
  TORCH_CHECK(tau.dim() == 1 && kap.sizes() == tau.sizes()
              && mu.sizes() == tau.sizes()
              && converged.sizes() == tau.sizes(),
              "invalid convergence batch-vector shapes");
  TORCH_CHECK(x.size(0) == s.size(0) && x.size(0) == tau.size(0),
              "convergence batch dimensions differ");
  TORCH_CHECK(zero_dim >= 0 && zero_dim <= s.size(1),
              "zero cone dimension is invalid");
  TORCH_CHECK(cone_degree >= 0, "cone degree must be nonnegative");
  hsd_convergence(
      x, s, z, tau, kap, px, rx, rz, q, b, mu, converged,
      zero_dim, cone_degree, tolerance_gap_abs, tolerance_gap_rel,
      tolerance_feas);
}

void checked_hsd_pack_affine_rhs(
    torch::Tensor ds_aff, torch::Tensor rhs_aff,
    const torch::Tensor& s, const torch::Tensor& rx,
    const torch::Tensor& rz, const torch::Tensor& q,
    const torch::Tensor& b) {
  check_cuda_contiguous(ds_aff, "ds_aff");
  check_same_float(ds_aff, rhs_aff, "rhs_aff");
  check_same_float(ds_aff, s, "s");
  check_same_float(ds_aff, rx, "rx");
  check_same_float(ds_aff, rz, "rz");
  check_same_float_cuda(ds_aff, q, "q");
  check_same_float_cuda(ds_aff, b, "b");
  TORCH_CHECK(ds_aff.sizes() == s.sizes() && rz.sizes() == s.sizes(),
              "slack shapes differ");
  TORCH_CHECK(rhs_aff.dim() == 3 && rhs_aff.size(0) == s.size(0)
              && rhs_aff.size(1) == rx.size(1) + s.size(1)
              && rhs_aff.size(2) == 2, "invalid affine RHS shape");
  hsd_pack_affine_rhs(ds_aff, rhs_aff, s, rx, rz, q, b);
}

void checked_hsd_recover_affine_ds(
    torch::Tensor ds1, torch::Tensor ds2,
    const torch::Tensor& s, const torch::Tensor& dz1,
    const torch::Tensor& dz2, const torch::Tensor& hs_nn,
    int64_t zero_dim, int64_t nonnegative_dim) {
  check_cuda_contiguous(ds1, "ds1");
  check_same_float(ds1, ds2, "ds2");
  check_same_float(ds1, s, "s");
  check_same_float_cuda(ds1, dz1, "dz1");
  check_same_float_cuda(ds1, dz2, "dz2");
  if (nonnegative_dim > 0) check_same_float(ds1, hs_nn, "hs_nn");
  hsd_recover_affine_ds(
      ds1, ds2, s, dz1, dz2, hs_nn, zero_dim, nonnegative_dim);
}

void checked_hsd_combine_directions(
    torch::Tensor dx, torch::Tensor dz, torch::Tensor ds,
    const torch::Tensor& dx1, const torch::Tensor& dz1,
    const torch::Tensor& ds1, const torch::Tensor& dx2,
    const torch::Tensor& dz2, const torch::Tensor& ds2,
    const torch::Tensor& dtau) {
  check_cuda_contiguous(dx, "dx");
  for (const auto& item : {dz, ds, dtau})
    check_same_float(dx, item, "direction tensor");
  for (const auto& item : {dx1, dz1, ds1, dx2, dz2, ds2})
    check_same_float_cuda(dx, item, "direction input");
  hsd_combine_directions(
      dx, dz, ds, dx1, dz1, ds1, dx2, dz2, ds2, dtau);
}

void checked_hsd_corrector_offsets(
    torch::Tensor ds_comb, torch::Tensor sigma,
    torch::Tensor m_scale, torch::Tensor kap_comb,
    const torch::Tensor& alpha_aff, const torch::Tensor& mu,
    const torch::Tensor& dtau_aff, const torch::Tensor& dkap_aff,
    const torch::Tensor& tau, const torch::Tensor& kap,
    const torch::Tensor& s, const torch::Tensor& z,
    const torch::Tensor& ds_aff, const torch::Tensor& dz_aff,
    int64_t zero_dim, int64_t nonnegative_dim,
    bool first_iteration) {
  check_cuda_contiguous(ds_comb, "ds_comb");
  for (const auto& item : {sigma, m_scale, kap_comb, alpha_aff, mu,
                           dtau_aff, dkap_aff, tau, kap, s, z,
                           ds_aff, dz_aff})
    check_same_float(ds_comb, item, "corrector tensor");
  hsd_corrector_offsets(
      ds_comb, sigma, m_scale, kap_comb, alpha_aff, mu, dtau_aff,
      dkap_aff, tau, kap, s, z, ds_aff, dz_aff, zero_dim,
      nonnegative_dim, first_iteration);
}

void checked_hsd_pack_combined_rhs(
    torch::Tensor rhs, const torch::Tensor& ds_comb,
    const torch::Tensor& rx, const torch::Tensor& rz,
    const torch::Tensor& sigma) {
  check_cuda_contiguous(rhs, "rhs");
  for (const auto& item : {ds_comb, rx, rz, sigma})
    check_same_float(rhs, item, "combined RHS tensor");
  hsd_pack_combined_rhs(rhs, ds_comb, rx, rz, sigma);
}

void checked_hsd_step_bound(
    torch::Tensor alpha, const torch::Tensor& s,
    const torch::Tensor& z, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& tau,
    const torch::Tensor& kap, const torch::Tensor& dtau,
    const torch::Tensor& dkap, const torch::Tensor& cone_bound,
    const torch::Tensor& finished, int64_t zero_dim,
    int64_t nonnegative_dim, double step_fraction,
    bool mask_finished) {
  check_cuda_contiguous(alpha, "alpha");
  for (const auto& item : {s, z, ds, dz, tau, kap, dtau, dkap,
                           cone_bound})
    check_same_float(alpha, item, "step tensor");
  check_cuda_contiguous(finished, "finished");
  TORCH_CHECK(finished.scalar_type() == torch::kBool,
              "finished must be bool");
  hsd_step_bound(
      alpha, s, z, ds, dz, tau, kap, dtau, dkap, cone_bound,
      finished, zero_dim, nonnegative_dim, step_fraction, mask_finished);
}

void checked_hsd_update_state(
    torch::Tensor x, torch::Tensor s, torch::Tensor z,
    torch::Tensor tau, torch::Tensor kap,
    const torch::Tensor& dx, const torch::Tensor& ds,
    const torch::Tensor& dz, const torch::Tensor& dtau,
    const torch::Tensor& dkap, const torch::Tensor& alpha,
    const torch::Tensor& finished, int64_t zero_dim,
    int64_t nonnegative_dim) {
  check_cuda_contiguous(x, "x");
  for (const auto& item : {s, z, tau, kap, dx, ds, dz, dtau, dkap, alpha})
    check_same_float(x, item, "state tensor");
  check_cuda_contiguous(finished, "finished");
  TORCH_CHECK(finished.scalar_type() == torch::kBool,
              "finished must be bool");
  hsd_update_state(
      x, s, z, tau, kap, dx, ds, dz, dtau, dkap, alpha, finished,
      zero_dim, nonnegative_dim);
}

void checked_soc_ruiz_geomean(
    torch::Tensor e_step,
    const torch::Tensor& nonzero,
    const torch::Tensor& starts,
    const torch::Tensor& dims) {
  check_cuda_contiguous(e_step, "e_step");
  check_cuda_contiguous(nonzero, "nonzero");
  check_index_vector(starts, "starts");
  check_index_vector(dims, "dims");
  TORCH_CHECK(e_step.dim() == 1 || e_step.dim() == 2,
              "e_step must have shape (m,) or (B,m)");
  TORCH_CHECK(nonzero.sizes() == e_step.sizes(),
              "nonzero shape must match e_step");
  TORCH_CHECK(nonzero.scalar_type() == torch::kBool,
              "nonzero must be bool");
  TORCH_CHECK(starts.numel() == dims.numel(),
              "starts/dims lengths differ");
  soc_ruiz_geomean(e_step, nonzero, starts, dims);
}

std::vector<torch::Tensor> checked_ruiz_shared_sparse(
    const torch::Tensor& p,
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
    bool p_is_zero) {
  check_cuda_contiguous(a_values, "a_values");
  check_same_float(a_values, p, "p");
  check_same_float(a_values, q, "q");
  check_same_float(a_values, b, "b");
  check_index_vector(a_rows, "a_rows");
  check_index_vector(a_cols, "a_cols");
  check_index_vector(soc_starts, "soc_starts");
  check_index_vector(soc_dims, "soc_dims");
  TORCH_CHECK(a_values.dim() == 1, "a_values must have shape (nnz,)");
  TORCH_CHECK((p_is_zero && p.numel() == 0) ||
                  (p.dim() == 2 && p.size(0) == n && p.size(1) == n),
              "p must be an empty structural-zero sentinel or have shape "
              "(n,n)");
  TORCH_CHECK(a_rows.numel() == a_values.numel()
              && a_cols.numel() == a_values.numel(),
              "A sparse arrays have different lengths");
  TORCH_CHECK(q.dim() == 2 && q.size(1) == n,
              "q must have shape (B,n)");
  TORCH_CHECK(b.dim() == 2 && b.size(0) == q.size(0) && b.size(1) == m,
              "b must have shape (B,m)");
  TORCH_CHECK(soc_starts.numel() == soc_dims.numel(),
              "SOC starts/dims lengths differ");
  TORCH_CHECK(max_iter >= 0, "max_iter must be nonnegative");
  TORCH_CHECK(min_scale > 0.0 && max_scale >= min_scale,
              "invalid Ruiz scale bounds");
  return ruiz_shared_sparse(
      p, torch::empty({0}, a_rows.options()),
      torch::empty({0}, a_cols.options()),
      a_values, a_rows, a_cols, q, b, soc_starts, soc_dims,
      m, n, max_iter, min_scale, max_scale, p_is_zero);
}

void bind_solver(py::module_& module) {
  using namespace grakone;
  // RuntimeError subclass with arguments
  // (message, failed rows as a bool tensor, iterations, residuals).
  static PyObject* centering_failure = nullptr;
  const std::string failure_name =
      module.attr("__name__").cast<std::string>() + ".CenteringFailure";
  centering_failure =
      PyErr_NewException(failure_name.c_str(), PyExc_RuntimeError, nullptr);
  module.attr("CenteringFailure") =
      py::reinterpret_borrow<py::object>(centering_failure);
  py::register_exception_translator([](std::exception_ptr pointer) {
    try {
      if (pointer) std::rethrow_exception(pointer);
    } catch (const CenteringFailure& failure) {
      PyErr_SetObject(
          centering_failure,
          py::make_tuple(failure.what(), failure.failed, failure.iterations,
                         failure.merit).ptr());
    }
  });
  module.def(
      "cudss_version",
      [] { return py::make_tuple(CUDSS_VERSION, cudss_loaded_version()); },
      "(compiled, loaded) cuDSS version as major*10000 + minor*100 + patch");
  module.def("hsd_affine_border_", &hsd_affine_border,
             py::arg("x"), py::arg("z"), py::arg("tau"),
             py::arg("kap"), py::arg("px"), py::arg("q"), py::arg("b"),
             py::arg("dx1"), py::arg("dz1"), py::arg("p_dx1"),
             py::arg("dx2"), py::arg("dz2"), py::arg("p_dx2"),
             py::arg("difference"), py::arg("p_difference"),
             py::arg("r_tau"), py::arg("tau_denominator"),
             py::arg("d_tau"), py::arg("d_kap"),
             py::arg("denominator_floor") = 1e-14);
  module.def("hsd_combined_border_", &hsd_combined_border,
             py::arg("x"), py::arg("tau"), py::arg("kap"),
             py::arg("px"), py::arg("q"), py::arg("b"), py::arg("dx"),
             py::arg("dz"), py::arg("p_dx"), py::arg("sigma"),
             py::arg("kap_combined"), py::arg("r_tau"),
             py::arg("tau_denominator"), py::arg("d_tau"),
             py::arg("d_kap"));
  py::class_<Program, std::shared_ptr<Program>>(
      module, "Program")
      .def(py::init<torch::Tensor, torch::Tensor, int64_t, int64_t,
                    int64_t, int64_t, int64_t, int64_t, torch::Tensor,
                    torch::Tensor, torch::Tensor, torch::Tensor,
                    torch::Tensor, std::vector<torch::Tensor>,
                    std::vector<int64_t>, std::vector<torch::Tensor>,
                    std::vector<torch::Tensor>, std::vector<torch::Tensor>,
                    std::vector<torch::Tensor>, torch::Tensor,
                    torch::Tensor, torch::Tensor, py::dict>(),
           py::arg("row_offsets"), py::arg("column_indices"),
           py::arg("dimension"), py::arg("primal_dimension"),
           py::arg("cone_dimension"), py::arg("zero_dimension"),
           py::arg("nonnegative_dimension"), py::arg("cone_degree"),
           py::arg("hs_positions"), py::arg("hs_diagonal_positions"),
           py::arg("hs_diagonal_rows"), py::arg("soc_starts"),
           py::arg("soc_dims"), py::arg("soc_group_starts"),
           py::arg("soc_group_dims"), py::arg("soc_csr_positions"),
           py::arg("soc_cone_slots"), py::arg("soc_local_rows"),
           py::arg("soc_local_columns"), py::arg("full_row_offsets"),
           py::arg("full_column_indices"),
           py::arg("full_value_positions"),
           py::arg("operator_metadata"))
      .def("create_tape", &Program::create_tape,
           py::arg("values"), py::arg("batch_size"),
           py::arg("refinement_steps") = 3,
           py::arg("pivot_epsilon") = 1e-12)
      .def("forward_hsd", &Program::forward_hsd,
           py::arg("p"), py::arg("a_values"), py::arg("q"),
           py::arg("b"), py::arg("p_is_zero"), py::arg("options"),
           py::arg("prepare_backward"));

  py::class_<SolveTape, std::shared_ptr<SolveTape>>(
      module, "SolveTape")
      .def("initialize_hsd", &SolveTape::initialize_hsd,
           py::arg("q"), py::arg("b"), py::arg("linear_program"))
      .def("backward_hsd", &SolveTape::backward_hsd,
           py::arg("dl_dx"), py::arg("cudss_refinement_steps"),
           py::arg("cudss_refinement_tolerance"),
           py::arg("full_refinement_steps"),
           py::arg("full_refinement_tolerance"),
           py::arg("return_dp") = true)
      .def("factor", &SolveTape::factor)
      .def("solve", &SolveTape::solve)
      .def("set_refinement", &SolveTape::set_refinement,
           py::arg("max_steps"), py::arg("tolerance"))
      .def_property_readonly("stats", &SolveTape::stats);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  bind_solver(module);
  module.def(
      "guarded_residual", &checked_guarded_residual,
      "rhs - K x, and its largest entry for each right-hand side");
  module.def(
      "scatter_soc_blocks_", &checked_scatter_soc_blocks,
      "Write minus the blocks of the SOCs of one dimension to the KKT values");
  module.def(
      "assemble_soc_scaling_implicit_",
      &assemble_soc_scaling_implicit,
      "Write -(H + epsilon I) of the SOCs of one dimension to the KKT values");
  module.def("soc_nt_scaling_out", &checked_soc_nt_scaling,
             "NT scaling eta, w, lambda and H of the SOCs of one dimension");
  module.def("soc_apply_h_", &checked_soc_apply_h,
             "target += alpha H value for the SOCs of one dimension");
  module.def("soc_block_matvec_", &checked_soc_block_matvec,
             "target = blocks value for the SOCs of one dimension");
  module.def("soc_step_length_out", &checked_soc_step_length,
             "Largest step that leaves s and z in every SOC");
  module.def("soc_combined_offset_", &checked_soc_combined_offset,
             "Offset of the combined step for the SOCs of one dimension");
  module.def("soc_centering_offsets_", &checked_soc_centering_offsets,
             "Offset of a centering step, and its tau term, for the SOCs of "
             "one dimension");
  module.def("soc_complementarity_", &checked_soc_complementarity,
             "lambda o lambda - target e for the SOCs of one dimension");
  module.def("soc_clamp_", &checked_soc_clamp,
             "Raise s0 and z0 of every SOC above the norm of the tail");
  module.def("soc_shift_to_interior_", &checked_soc_shift_to_interior,
             "Copy every SOC, shifted into the interior");
  module.def("hsd_rescale_", &checked_hsd_rescale,
             "Divide x, s, z, tau and kappa by max(tau, kappa) in the rows "
             "where that exceeds 100");
  module.def("hsd_rescale_active_", &checked_hsd_rescale_active,
             "hsd_rescale_ for the rows that have not finished");
  module.def("hsd_update_certificates_", &checked_hsd_update_certificates,
             "Primal and dual infeasibility tests of the rows in gate");
  module.def("hsd_convergence_out", &checked_hsd_convergence,
             "mu and the convergence test of every row");
  module.def("hsd_pack_affine_rhs_", &checked_hsd_pack_affine_rhs,
             "Right-hand sides of the affine step and of the tau column");
  module.def("hsd_recover_affine_ds_", &checked_hsd_recover_affine_ds,
             "ds of the affine step and of the tau column, without the "
             "H dz term of the SOCs");
  module.def("hsd_combine_directions_", &checked_hsd_combine_directions,
             "The step: the first solution plus dtau times the second");
  module.def("hsd_corrector_offsets_", &checked_hsd_corrector_offsets,
             "sigma, and the offsets of the combined step for kappa and the "
             "nonnegative cone");
  module.def("hsd_pack_combined_rhs_", &checked_hsd_pack_combined_rhs,
             "Right-hand side of the combined step");
  module.def("hsd_step_bound_out", &checked_hsd_step_bound,
             "Step length allowed by the cones, tau and kappa");
  module.def("hsd_update_state_", &checked_hsd_update_state,
             "Take the step alpha in the rows that have not finished");
  module.def("soc_ruiz_geomean_", &checked_soc_ruiz_geomean,
             "Replace the row scales of every SOC by their geometric mean");
  module.def("ruiz_shared_sparse", &checked_ruiz_shared_sparse,
             "Ruiz equilibration when the batch shares P and a sparse A");
}
