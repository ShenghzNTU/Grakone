"""cuDSS runs on the stream of its analysis; the solver orders it with the
stream the caller is on."""
import unittest

import torch

from grakone.core.solve import solve_batch
from grakone.settings import Settings


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class StreamOrderTests(unittest.TestCase):
    def setUp(self):
        # min 0.5 x'Px + q'x  subject to  sum(x) = 1,  x >= 0.
        n, batch = 60, 64
        opts = dict(device="cuda", dtype=torch.double)
        generator = torch.Generator(device="cuda").manual_seed(0)
        root = torch.empty(n, n, **opts).normal_(generator=generator)
        self.p = root @ root.T / n + torch.eye(n, **opts)
        self.a = torch.cat([torch.ones(1, n, **opts), -torch.eye(n, **opts)])
        self.cones = [("z", 1), ("l", n)]
        self.q = torch.empty(batch, n, **opts).normal_(generator=generator)
        self.b = torch.zeros(batch, n + 1, **opts)
        self.b[:, 0] = 1
        self.upstream = torch.empty(batch, n, **opts).normal_(
            generator=generator)
        torch.cuda.synchronize()

    def gradient(self, method, forward_stream, backward_stream):
        with torch.cuda.stream(forward_stream):
            x, *_, status, info = solve_batch(
                self.p, self.q, self.a, self.b, self.cones, Settings(),
                method=method)
            self.assertTrue(bool((status == 0).all()))
        with torch.cuda.stream(backward_stream):
            dq, db = info["backward_fn"](self.upstream, info)
        torch.cuda.synchronize()
        return x, dq, db

    def test_backward_on_another_stream_than_forward(self):
        # Unordered, the adjoint solve of the HSD method reads a right-hand
        # side that is not written yet: its gradient is wrong by orders of
        # magnitude, with no error.
        first, second = torch.cuda.Stream(), torch.cuda.Stream()
        for method in ("hsd", "ori"):
            with self.subTest(method=method):
                expected = self.gradient(method, first, first)
                for _ in range(3):
                    actual = self.gradient(method, first, second)
                    for left, right in zip(actual, expected):
                        torch.testing.assert_close(
                            left, right, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
