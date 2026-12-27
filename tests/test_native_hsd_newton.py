"""The kernels of the HSD Newton step against the same formulas in PyTorch."""

import unittest

import torch

from grakone.core.extension import load_extension


class NativeHSDNewtonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA unavailable")
        cls.native = load_extension()
        if cls.native is None:
            raise unittest.SkipTest("native extension unavailable")

    def setUp(self):
        torch.manual_seed(731)
        self.device = torch.device("cuda")
        self.dtype = torch.float64
        self.B, self.n, self.m = 7, 11, 13
        self.nz, self.nl = 3, 6

    def rand(self, *shape):
        return torch.randn(*shape, device=self.device, dtype=self.dtype)

    def assert_close(self, got, expected, rtol=2e-15, atol=2e-15):
        torch.testing.assert_close(got, expected, rtol=rtol, atol=atol)

    def test_affine_rhs_and_strided_recovery(self):
        s, rx, rz = self.rand(self.B, self.m), self.rand(self.B, self.n), self.rand(self.B, self.m)
        q, b = self.rand(self.B, self.n), self.rand(self.B, self.m)
        ds_aff = torch.empty_like(s)
        rhs = self.rand(self.B, self.n + self.m, 2)
        self.native.hsd_pack_affine_rhs_(ds_aff, rhs, s, rx, rz, q, b)
        self.assert_close(ds_aff, s)
        self.assert_close(rhs[:, :self.n, 0], rx)
        self.assert_close(rhs[:, self.n:, 0], s - rz)
        self.assert_close(rhs[:, :self.n, 1], -q)
        self.assert_close(rhs[:, self.n:, 1], b)

        packed = self.rand(self.B, self.m, 2)
        dz1, dz2 = packed[:, :, 0], packed[:, :, 1]
        hs = torch.rand(self.B, self.nl, device=self.device, dtype=self.dtype) + 0.2
        ds1, ds2 = torch.empty_like(s), torch.empty_like(s)
        self.native.hsd_recover_affine_ds_(
            ds1, ds2, s, dz1, dz2, hs, self.nz, self.nl)
        expected1, expected2 = -s.clone(), torch.zeros_like(s)
        sl = slice(self.nz, self.nz + self.nl)
        expected1[:, sl] -= hs * dz1[:, sl]
        expected2[:, sl] = -hs * dz2[:, sl]
        self.assert_close(ds1, expected1)
        self.assert_close(ds2, expected2)

    def test_direction_corrector_and_combined_rhs(self):
        packed_x = self.rand(self.B, self.n, 2)
        packed_z = self.rand(self.B, self.m, 2)
        dx1, dx2 = packed_x[:, :, 0], packed_x[:, :, 1]
        dz1, dz2 = packed_z[:, :, 0], packed_z[:, :, 1]
        ds1, ds2 = self.rand(self.B, self.m), self.rand(self.B, self.m)
        dt = self.rand(self.B)
        dx, dz, ds = torch.empty_like(dx1), torch.empty_like(ds1), torch.empty_like(ds1)
        self.native.hsd_combine_directions_(
            dx, dz, ds, dx1, dz1, ds1, dx2, dz2, ds2, dt)
        self.assert_close(dx, dx1 + dt[:, None] * dx2)
        self.assert_close(dz, dz1 + dt[:, None] * dz2)
        self.assert_close(ds, ds1 + dt[:, None] * ds2)

        alpha = torch.rand(self.B, device=self.device, dtype=self.dtype)
        mu = torch.rand_like(alpha) + 0.1
        dk, tau, kap = self.rand(self.B), torch.rand_like(alpha) + 1, torch.rand_like(alpha) + 1
        s, z = torch.rand(self.B, self.m, device=self.device, dtype=self.dtype) + 1, torch.rand(self.B, self.m, device=self.device, dtype=self.dtype) + 1
        ds_comb = torch.empty_like(s)
        sigma, multiplier, kap_comb = torch.empty_like(alpha), torch.empty_like(alpha), torch.empty_like(alpha)
        self.native.hsd_corrector_offsets_(
            ds_comb, sigma, multiplier, kap_comb, alpha, mu, dt, dk,
            tau, kap, s, z, ds, dz, self.nz, self.nl, True)
        expected_sigma = (1 - alpha) ** 3
        expected = torch.zeros_like(s)
        sl = slice(self.nz, self.nz + self.nl)
        expected[:, sl] = s[:, sl] + (
            alpha[:, None] * ds[:, sl] * dz[:, sl]
            - expected_sigma[:, None] * mu[:, None]) / z[:, sl]
        self.assert_close(sigma, expected_sigma)
        self.assert_close(multiplier, alpha)
        self.assert_close(ds_comb, expected)
        self.assert_close(
            kap_comb, -expected_sigma * mu + alpha * dt * dk + tau * kap)

        rx, rz = self.rand(self.B, self.n), self.rand(self.B, self.m)
        rhs = torch.empty(self.B, self.n + self.m, device=self.device, dtype=self.dtype)
        self.native.hsd_pack_combined_rhs_(rhs, ds_comb, rx, rz, sigma)
        self.assert_close(rhs[:, :self.n], (1 - sigma[:, None]) * rx)
        self.assert_close(
            rhs[:, self.n:], ds_comb - (1 - sigma[:, None]) * rz)

    def test_step_bound_and_sticky_update(self):
        s = torch.rand(self.B, self.m, device=self.device, dtype=self.dtype) + 0.5
        z = torch.rand_like(s) + 0.5
        ds, dz = self.rand(self.B, self.m), self.rand(self.B, self.m)
        tau, kap = torch.rand(self.B, device=self.device, dtype=self.dtype) + 0.5, torch.rand(self.B, device=self.device, dtype=self.dtype) + 0.5
        dt, dk = self.rand(self.B), self.rand(self.B)
        cone_bound = torch.rand(self.B, device=self.device, dtype=self.dtype) * 2
        finished = torch.tensor(
            [False, True, False, False, True, False, False],
            device=self.device)
        alpha = torch.empty_like(tau)
        self.native.hsd_step_bound_out(
            alpha, s, z, ds, dz, tau, kap, dt, dk, cone_bound,
            finished, self.nz, self.nl, 0.99, True)
        inf = torch.tensor(1e30, device=self.device, dtype=self.dtype)
        sl = slice(self.nz, self.nz + self.nl)
        expected = torch.minimum(
            torch.where(dz[:, sl] < 0, -z[:, sl] / dz[:, sl], inf).amin(1),
            torch.where(ds[:, sl] < 0, -s[:, sl] / ds[:, sl], inf).amin(1))
        expected = torch.minimum(expected, cone_bound)
        expected = torch.minimum(expected, torch.where(dt < 0, -tau / dt, inf))
        expected = torch.minimum(expected, torch.where(dk < 0, -kap / dk, inf))
        expected = expected.clamp(max=1) * 0.99
        expected = torch.where(finished, torch.zeros_like(expected), expected)
        self.assert_close(alpha, expected)

        x, sx, zx = self.rand(self.B, self.n), s.clone(), z.clone()
        old = tuple(v.clone() for v in (x, sx, zx, tau, kap))
        dx = self.rand(self.B, self.n)
        self.native.hsd_update_state_(
            x, sx, zx, tau, kap, dx, ds, dz, dt, dk, alpha, finished,
            self.nz, self.nl)
        active = ~finished
        ex = old[0].clone(); ex[active] += alpha[active, None] * dx[active]
        es = old[1].clone(); es[active] += alpha[active, None] * ds[active]
        ez = old[2].clone(); ez[active] += alpha[active, None] * dz[active]
        es[:, sl] = torch.where(active[:, None], es[:, sl].clamp(min=1e-14), old[1][:, sl])
        ez[:, sl] = torch.where(active[:, None], ez[:, sl].clamp(min=1e-14), old[2][:, sl])
        et = old[3].clone(); et[active] = (et[active] + alpha[active] * dt[active]).clamp(min=1e-14)
        ek = old[4].clone(); ek[active] = (ek[active] + alpha[active] * dk[active]).clamp(min=1e-14)
        for got, ref in zip((x, sx, zx, tau, kap), (ex, es, ez, et, ek)):
            self.assert_close(got, ref)

    def test_homogeneous_border_reductions_honor_input_strides(self):
        # The parameter map returns q and b as transposed views; the solver has
        # to read them through their strides.
        x, z = self.rand(self.B, self.n), self.rand(self.B, self.m)
        tau = torch.rand(self.B, device=self.device, dtype=self.dtype) + 0.5
        kap = torch.rand_like(tau) + 0.5
        px = self.rand(self.B, self.n)
        q = self.rand(self.n, self.B).transpose(0, 1)
        b = self.rand(self.m, self.B).transpose(0, 1)
        self.assertFalse(q.is_contiguous())
        self.assertFalse(b.is_contiguous())
        packed = self.rand(self.B, 2, self.n + self.m)
        dx1 = packed[:, 0, :self.n]
        dz1 = packed[:, 0, self.n:]
        dx2 = packed[:, 1, :self.n]
        dz2 = packed[:, 1, self.n:]
        p_dx1, p_dx2 = self.rand(self.B, self.n), self.rand(self.B, self.n)
        difference, p_difference = self.rand(self.B, self.n), self.rand(self.B, self.n)
        outputs = [
            torch.empty(self.B, device=self.device, dtype=self.dtype)
            for _ in range(4)
        ]
        self.native.hsd_affine_border_(
            x, z, tau, kap, px, q, b, dx1, dz1, p_dx1, dx2, dz2,
            p_dx2, difference, p_difference, *outputs, 1e-14)
        xi = x / tau.unsqueeze(1)
        r_tau = ((q * x).sum(1) + (b * z).sum(1) + kap
                 + (x * px).sum(1) / tau)
        numerator = (r_tau - kap + (q * dx1).sum(1)
                     + (b * dz1).sum(1) + 2 * (xi * p_dx1).sum(1))
        denominator = (kap / tau - (q * dx2).sum(1)
                       - (b * dz2).sum(1)
                       + (difference * p_difference).sum(1)
                       - (dx2 * p_dx2).sum(1))
        denominator = torch.where(
            denominator.abs() < 1e-14,
            torch.full_like(denominator, 1e-14), denominator)
        dtau = numerator / denominator
        references = (
            r_tau, denominator, dtau,
            -(kap * tau + kap * dtau) / tau,
        )
        for got, expected in zip(outputs, references):
            self.assert_close(got, expected, rtol=2e-13, atol=2e-13)

        sigma = torch.rand_like(tau)
        kap_combined = self.rand(self.B)
        p_dx = self.rand(self.B, self.n)
        combined = [
            torch.empty(self.B, device=self.device, dtype=self.dtype)
            for _ in range(2)
        ]
        self.native.hsd_combined_border_(
            x, tau, kap, px, q, b, dx1, dz1, p_dx, sigma,
            kap_combined, outputs[0], outputs[1], *combined)
        combined_numerator = (
            (1 - sigma) * references[0] - kap_combined / tau
            + (q * dx1).sum(1) + (b * dz1).sum(1)
            + 2 * (xi * p_dx).sum(1))
        combined_dtau = combined_numerator / references[1]
        combined_references = (
            combined_dtau,
            -(kap_combined + kap * combined_dtau) / tau,
        )
        for got, expected in zip(combined, combined_references):
            self.assert_close(got, expected, rtol=2e-13, atol=2e-13)


if __name__ == "__main__":
    unittest.main()
