"""Batched second-order-cone operations.

Every function takes one cone for all B problems of a batch at once. The ori
method and the grouped cone arithmetic in ``soc_grouped`` use them.
"""
import torch


# ===================================================================
# SOC batched operations
# ===================================================================

def _batch_soc_scaling(s_soc, z_soc, B, d, device, dtype):
    """Compute NT scaling for a SOC cone, batched over B problems.

    Args:
        s_soc: (B, d) — slack variable in SOC
        z_soc: (B, d) — dual variable in SOC

    Returns:
        eta: (B,), w: (B, d), lam: (B, d), Hs: (B, d, d)
    """
    s0 = s_soc[:, 0]        # (B,)
    s1 = s_soc[:, 1:]       # (B, d-1)
    z0 = z_soc[:, 0]        # (B,)
    z1 = z_soc[:, 1:]       # (B, d-1)

    s1_norm = torch.linalg.norm(s1, dim=1)  # (B,)
    z1_norm = torch.linalg.norm(z1, dim=1)  # (B,)

    # det(s) = s0^2 - ||s1||^2, use stable form
    gamma_s = ((s0 - s1_norm) * (s0 + s1_norm)).clamp(min=1e-14)
    gamma_z = ((z0 - z1_norm) * (z0 + z1_norm)).clamp(min=1e-14)

    sscale = torch.sqrt(gamma_s)  # (B,)
    zscale = torch.sqrt(gamma_z)  # (B,)
    eta = torch.sqrt(sscale / zscale)  # (B,)

    # w = s/sscale + J*z/zscale, J = diag(1, -1, ..., -1)
    w = torch.empty(B, d, dtype=dtype, device=device)
    w[:, 0] = s0 / sscale + z0 / zscale
    w[:, 1:] = s1 / sscale.unsqueeze(1) - z1 / zscale.unsqueeze(1)

    # Normalize: w0^2 - ||w1||^2 = 1
    w1_norm = torch.linalg.norm(w[:, 1:], dim=1)  # (B,)
    w_res = ((w[:, 0] - w1_norm) * (w[:, 0] + w1_norm)).clamp(min=1e-14)
    w = w / torch.sqrt(w_res).unsqueeze(1)

    # Force normalization for stability
    w[:, 0] = torch.sqrt(1.0 + (w[:, 1:] * w[:, 1:]).sum(dim=1))

    # lam from s and z directly, without a multiplication by W
    gamma = 0.5 * torch.sqrt(w_res)
    lam = torch.empty(B, d, dtype=dtype, device=device)
    lam[:, 0] = gamma
    denom = s0 / sscale + z0 / zscale + 2.0 * gamma
    lam[:, 1:] = ((gamma + z0 / zscale) / sscale).unsqueeze(1) * s1 \
               + ((gamma + s0 / sscale) / zscale).unsqueeze(1) * z1
    lam[:, 1:] = lam[:, 1:] / denom.unsqueeze(1)
    lam = lam * torch.sqrt(sscale * zscale).unsqueeze(1)

    # Hs = eta^2 * (2*w*w' - J)
    # J = diag(1, -1, ..., -1)
    J_diag = -torch.ones(d, dtype=dtype, device=device)
    J_diag[0] = 1.0
    J_mat = torch.diag(J_diag).unsqueeze(0)  # (1, d, d)

    # 2*w*w': (B, d, 1) @ (B, 1, d) = (B, d, d)
    ww = 2.0 * torch.bmm(w.unsqueeze(2), w.unsqueeze(1))
    Hs = (eta * eta).unsqueeze(1).unsqueeze(2) * (ww - J_mat)  # (B, d, d)

    return eta, w, lam, Hs


def _batch_soc_scaling_rescaled(s_soc, z_soc, B, d, device, dtype):
    """NT scaling that the 1e-14 floor in ``_batch_soc_scaling`` cannot change.

    That function raises det(s) and det(z) to at least 1e-14. On the central
    path det(s)*det(z) = mu**2, so with a small barrier parameter, or for a
    cone whose dual is small (a 1e-6 norm penalty, for example), a regular
    point has a determinant below that, and the result would be the scaling of
    a different point. Multiplying ``s`` and ``z`` by one positive scalar
    leaves eta, w and H unchanged and only scales lambda, which is divided
    back.
    """
    s_norm = torch.linalg.vector_norm(s_soc[:, 1:], dim=1)
    z_norm = torch.linalg.vector_norm(z_soc[:, 1:], dim=1)
    det_s = (s_soc[:, 0] - s_norm) * (s_soc[:, 0] + s_norm)
    det_z = (z_soc[:, 0] - z_norm) * (z_soc[:, 0] + z_norm)
    min_det = torch.minimum(det_s, det_z).clamp(min=1e-300)
    common_scale = torch.sqrt(
        torch.clamp(1e-8 / min_det, min=1.0, max=1e200))
    eta, w, lam_scaled, hs = _batch_soc_scaling(
        s_soc * common_scale.unsqueeze(1),
        z_soc * common_scale.unsqueeze(1), B, d, device, dtype)
    return eta, w, lam_scaled / common_scale.unsqueeze(1), hs


def _batch_soc_mul_W(x, eta, w):
    """Compute W * x for SOC, batched. x: (B, d), eta: (B,), w: (B, d)."""
    x0 = x[:, 0]       # (B,)
    x1 = x[:, 1:]      # (B, d-1)
    w0 = w[:, 0]        # (B,)
    w1 = w[:, 1:]       # (B, d-1)

    zeta = (w1 * x1).sum(dim=1)  # (B,)
    c = x0 + zeta / (1.0 + w0)   # (B,)

    y = torch.empty_like(x)
    y[:, 0] = eta * (w0 * x0 + zeta)
    y[:, 1:] = eta.unsqueeze(1) * (x1 + c.unsqueeze(1) * w1)
    return y


def _batch_soc_mul_Winv(x, eta, w):
    """Compute W^{-1} * x for SOC, batched. x: (B, d), eta: (B,), w: (B, d)."""
    x0 = x[:, 0]
    x1 = x[:, 1:]
    w0 = w[:, 0]
    w1 = w[:, 1:]

    zeta = (w1 * x1).sum(dim=1)  # (B,)
    c = -x0 + zeta / (1.0 + w0)  # (B,)

    y = torch.empty_like(x)
    y[:, 0] = (1.0 / eta) * (w0 * x0 - zeta)
    y[:, 1:] = (1.0 / eta).unsqueeze(1) * (x1 + c.unsqueeze(1) * w1)
    return y


def _batch_soc_jordan_product(x, y):
    """Jordan product x o y in SOC, batched. x, y: (B, d). Returns (B, d)."""
    result = torch.empty_like(x)
    # result[0] = x . y (dot product per batch)
    result[:, 0] = (x * y).sum(dim=1)
    # result[1:] = x0*y1 + y0*x1
    result[:, 1:] = x[:, 0:1] * y[:, 1:] + y[:, 0:1] * x[:, 1:]
    return result


def _batch_soc_step_length(x, dx):
    """Compute max alpha s.t. x + alpha*dx in SOC, batched.

    x: (B, d), dx: (B, d). Returns (B,).

    Solves: a*alpha^2 + b*alpha + c >= 0 where
        a = dx0^2 - ||dx1||^2
        b = 2*(x0*dx0 - x1'dx1)
        c = x0^2 - ||x1||^2  (>= 0 since x in interior)
    """
    x0 = x[:, 0]      # (B,)
    x1 = x[:, 1:]     # (B, d-1)
    dx0 = dx[:, 0]    # (B,)
    dx1 = dx[:, 1:]   # (B, d-1)

    dx1_sq = (dx1 * dx1).sum(dim=1)     # (B,)
    x1dx1 = (x1 * dx1).sum(dim=1)       # (B,)
    x1_sq = (x1 * x1).sum(dim=1)        # (B,)

    a = dx0 * dx0 - dx1_sq              # (B,)
    b = 2.0 * (x0 * dx0 - x1dx1)        # (B,)
    c = (x0 * x0 - x1_sq).clamp(min=0)  # (B,)

    disc = b * b - 4.0 * a * c           # (B,)

    INF = torch.tensor(1e30, dtype=x.dtype, device=x.device)

    # When disc < 0: no real roots, always feasible -> inf
    # When disc >= 0: find smallest positive root
    sqrt_disc = torch.sqrt(disc.clamp(min=0))

    # Stable quadratic formula
    # q = -0.5 * (b + sign(b)*sqrt_disc)
    q = -0.5 * (b + torch.where(b >= 0, sqrt_disc, -sqrt_disc))

    # Two candidate roots: r1 = q/a, r2 = c/q
    # Use inf when a denominator is negligible relative to its operands.  An
    # absolute floor would report "no boundary" for a cone with small entries.
    dx_sq = dx0 * dx0 + dx1_sq
    x_sq = x0 * x0 + x1_sq
    r1 = torch.where(a.abs() > 1e-14 * dx_sq, q / a, INF)
    r2 = torch.where(q.abs() > 1e-14 * torch.sqrt(x_sq * dx_sq), c / q, INF)

    # We want smallest positive root
    # If root <= 0, treat as inf
    r1 = torch.where(r1 > 0, r1, INF)
    r2 = torch.where(r2 > 0, r2, INF)
    alpha = torch.minimum(r1, r2)

    # If disc < 0, set to inf (no constraint)
    alpha = torch.where(disc < 0, INF, alpha)

    # Keep the head nonnegative too: if x[0] >= 0 and dx[0] < 0, cap alpha so
    # that x[0] + alpha*dx[0] >= 0
    cap = torch.where((x0 >= 0) & (dx0 < 0), -x0 / dx0, INF)
    alpha = torch.minimum(alpha, cap)

    return alpha


def _batch_shift_soc_to_interior(target, soc_sl, v):
    """Shift SOC variables into interior, batched. target: (B, m), v: (B, d)."""
    # v[:, 0] is the t component, v[:, 1:] is the x component
    x_norm = torch.linalg.norm(v[:, 1:], dim=1)  # (B,)
    margin = v[:, 0] - x_norm  # (B,)
    tgt = torch.maximum(torch.ones_like(margin), (margin.clamp(min=0) * 0.1))  # (B,)

    result = v.clone()
    # If margin <= 0: result[0] = x_norm + (-margin) + tgt
    needs_big_shift = margin <= 0
    result[:, 0] = torch.where(needs_big_shift,
                                x_norm + (-margin) + tgt,
                                result[:, 0])
    # If 0 < margin < tgt: result[0] = v[0] + (tgt - margin)
    needs_small_shift = (~needs_big_shift) & (margin < tgt)
    result[:, 0] = torch.where(needs_small_shift,
                                v[:, 0] + (tgt - margin),
                                result[:, 0])
    target[:, soc_sl] = result


# ===================================================================
# Slack offset from the scaled complementarity residual
# ===================================================================


def _batch_soc_recover_slack_offset(ds, eta, w, lam, z_soc):
    """Compute Wᵀ(λ⁻¹ ∘ ds) from z directly.

    More stable than forming λ⁻¹, taking the Jordan product and multiplying by
    W, because λ⁻¹ is never computed; it is ill-conditioned when det(λ) is
    small.
    """
    z0 = z_soc[:, 0]; z1 = z_soc[:, 1:]
    w0 = w[:, 0]; w1 = w[:, 1:]
    lam0 = lam[:, 0]; ds0 = ds[:, 0]; ds1 = ds[:, 1:]

    resz = (z0 * z0 - (z1 * z1).sum(dim=1)).clamp(min=1e-30)
    lam1_ds1 = (lam[:, 1:] * ds1).sum(dim=1)
    w1_ds1 = (w1 * ds1).sum(dim=1)

    out = -z_soc.clone()
    out[:, 0] = z0
    c = lam0 * ds0 - lam1_ds1
    out = out * (c / resz).unsqueeze(1)
    out[:, 0] = out[:, 0] + eta * w1_ds1
    out[:, 1:] = out[:, 1:] + eta.unsqueeze(1) * (
        ds1 + (w1_ds1 / (1.0 + w0)).unsqueeze(1) * w1)
    out = out / lam0.unsqueeze(1)
    return out
