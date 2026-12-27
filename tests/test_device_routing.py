"""A layer solves on the CUDA device of its inputs, or on the one named.

Most of these checks need one GPU only. The last one runs a layer on a
second GPU and is skipped where there is none.
"""
import contextlib
import traceback
import unittest
from unittest.mock import Mock, patch

import cvxpy as cp
import numpy as np
from scipy.sparse import csc_matrix
import torch

from grakone import GrakoneLayer
from grakone.core.solve import solve_batch
from grakone.core.cudss_kkt import CuDSSKKT

CUDA = torch.cuda.is_available()
FACTORIES = (
    'zeros', 'ones', 'empty', 'full', 'tensor', 'as_tensor', 'arange', 'eye',
    'randn', 'rand', 'zeros_like', 'ones_like', 'empty_like', 'full_like',
    'sparse_csr_tensor', 'sparse_coo_tensor')


def _qp_layer():
    """min 0.5 x'x + q'x over the simplex."""
    x = cp.Variable(3)
    q = cp.Parameter(3)
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
        [x >= 0, cp.sum(x) == 1])
    return GrakoneLayer(problem, parameters=[q], variables=[x])


def _lp_layer():
    """min q'x over the box 0 <= x <= 1 with one coupling row."""
    x = cp.Variable(3)
    q = cp.Parameter(3)
    problem = cp.Problem(
        cp.Minimize(q @ x), [x >= 0, x <= 1, cp.sum(x) <= 2])
    return GrakoneLayer(problem, parameters=[q], variables=[x])


def _socp_layer():
    """min q'x + ||x - c||_2 over a ball."""
    x = cp.Variable(3)
    q = cp.Parameter(3)
    center = np.array([0.3, -0.2, 0.1])
    problem = cp.Problem(
        cp.Minimize(q @ x + cp.norm(x - center, 2)), [cp.norm(x, 2) <= 1])
    return GrakoneLayer(problem, parameters=[q], variables=[x])


def _values(device='cuda', **options):
    return torch.tensor(
        [[-1.0, 0.5, 1.0], [-0.5, 0.2, 0.8]], dtype=torch.float64,
        device=device, **options)


def _tensor_on(device):
    """Stands for a tensor on a device this machine may not have."""
    stub = Mock(spec=torch.Tensor)
    stub.device = torch.device(device)
    return stub


@contextlib.contextmanager
def _bare_cuda_requests():
    """Collect tensor creations and moves that ask for 'cuda' with no index.

    Such a request lands on the GPU that is current at that moment. On a
    machine with one GPU that is always the right one, so the mistake shows
    only on a machine with several. Asking the question of the request,
    not of the result, makes it visible here too.
    """
    found = []

    def is_bare(device):
        if not isinstance(device, (str, torch.device)):
            return False
        try:
            device = torch.device(device)
        except RuntimeError:
            return False
        return device.type == 'cuda' and device.index is None

    def watched(name, original):
        def call(*args, **kwargs):
            bare = is_bare(kwargs.get('device'))
            if name == 'to':
                # tensor.to('cuda')
                bare = bare or any(is_bare(value) for value in args[1:])
            elif name == 'cuda':
                # tensor.cuda() names no device at all
                requested = kwargs.get(
                    'device', args[1] if len(args) > 1 else None)
                bare = requested is None or is_bare(requested)
            if bare:
                caller = traceback.extract_stack(limit=2)[0]
                found.append(f"{name} at {caller.filename}:{caller.lineno}")
            return original(*args, **kwargs)
        return call

    with contextlib.ExitStack() as stack:
        for name in FACTORIES:
            stack.enter_context(patch.object(
                torch, name, watched(name, getattr(torch, name))))
        for name in ('to', 'cuda'):
            stack.enter_context(patch.object(
                torch.Tensor, name,
                watched(name, getattr(torch.Tensor, name))))
        yield found


class DeviceChoiceTests(unittest.TestCase):
    """Which device a call solves on. No GPU is touched."""

    def resolve(self, parameters, solver_args, visible=2):
        with patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'device_count',
                             return_value=visible), \
                patch.object(torch.cuda, 'current_device', return_value=0):
            return GrakoneLayer._resolve_device(parameters, solver_args)

    def test_named_device_keeps_its_index(self):
        self.assertEqual(
            self.resolve((torch.zeros(3),), {'device': 'cuda:1'}),
            torch.device('cuda:1'))

    def test_device_of_the_inputs_is_used(self):
        self.assertEqual(
            self.resolve((_tensor_on('cuda:1'), torch.zeros(3)), {}),
            torch.device('cuda:1'))

    def test_inputs_on_two_devices_need_a_named_device(self):
        parameters = (_tensor_on('cuda:0'), _tensor_on('cuda:1'))
        with self.assertRaisesRegex(ValueError, 'several CUDA devices'):
            self.resolve(parameters, {})
        self.assertEqual(
            self.resolve(parameters, {'device': 'cuda:1'}),
            torch.device('cuda:1'))

    def test_cpu_inputs_use_the_current_device_with_its_index(self):
        self.assertEqual(
            self.resolve((torch.zeros(3),), {}), torch.device('cuda:0'))
        self.assertEqual(
            self.resolve((torch.zeros(3),), {'device': 'cuda'}),
            torch.device('cuda:0'))

    def test_unusable_devices_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'CUDA device'):
            self.resolve((torch.zeros(3),), {'device': 'cpu'})
        with self.assertRaisesRegex(ValueError, 'only 1 CUDA'):
            self.resolve((torch.zeros(3),), {'device': 'cuda:1'}, visible=1)

    def test_parameter_maps_are_kept_per_device(self):
        layer = _qp_layer()
        self.assertEqual(layer._parameter_map_cache, {})
        maps = [object(), object()]
        with patch('grakone.core.gpu_param_map.GPUParamMap',
                   side_effect=maps) as constructor:
            first = layer._parameter_map(torch.device('cuda:0'))
            again = layer._parameter_map('cuda:0')
            second = layer._parameter_map(torch.device('cuda:1'))
        self.assertIs(first, maps[0])
        self.assertIs(again, maps[0])
        self.assertIs(second, maps[1])
        self.assertEqual(
            [call.kwargs['device'] for call in constructor.call_args_list],
            [torch.device('cuda:0'), torch.device('cuda:1')])

    def test_scipy_patterns_take_the_device_they_are_given(self):
        p_pattern = csc_matrix(np.eye(2))
        a_pattern = csc_matrix(np.ones((1, 2)))
        with patch.object(CuDSSKKT, '_build_assembly_maps'), \
                patch.object(CuDSSKKT, '_build_native_operator_maps'), \
                patch.object(CuDSSKKT, '_setup_cudss'), \
                patch('grakone.core.cudss_kkt.torch.zeros',
                      return_value=object()):
            kkt = CuDSSKKT(
                p_pattern, a_pattern, [('l', 1)], 1,
                device=torch.device('cuda:1'), dtype=torch.float32)
        self.assertEqual(kkt.device, torch.device('cuda:1'))
        self.assertEqual(kkt.dtype, torch.float32)
        with self.assertRaisesRegex(ValueError, 'CUDA device'):
            CuDSSKKT(p_pattern, a_pattern, [('l', 1)], 1, device='cpu')
        # No device to take from the data and none given: an error, not a
        # guess of the current GPU.
        with self.assertRaisesRegex(ValueError, 'needs device='):
            CuDSSKKT(p_pattern, a_pattern, [('l', 1)], 1)


@unittest.skipUnless(CUDA, 'CUDA required')
class OneGpuTests(unittest.TestCase):
    def test_layer_is_put_on_a_gpu_by_its_first_call(self):
        layer = _qp_layer()
        self.assertEqual(layer._parameter_map_cache, {})
        value = _values()
        layer(value)
        self.assertEqual(
            list(layer._parameter_map_cache), [(value.device, torch.float64)])
        self.assertEqual(
            list(layer._variable_map_cache), [(value.device, torch.float64)])
        named, = layer(value, solver_args={'device': str(value.device)})
        default, = layer(value)
        torch.testing.assert_close(named, default, atol=1e-6, rtol=0)
        self.assertEqual(len(layer._parameter_map_cache), 1)

    def test_parameter_map_keeps_the_index_of_its_device(self):
        from grakone.core.gpu_param_map import GPUParamMap

        layer = _qp_layer()
        with _bare_cuda_requests() as found:
            mapped = GPUParamMap(
                layer.compiler, layer.param_ids, layer.param_order)
        current = torch.device('cuda', torch.cuda.current_device())
        self.assertEqual(mapped.device, current)
        self.assertEqual(mapped.q_gpu.device, current)
        self.assertEqual(found, [])

    def test_cpu_parameters_are_solved_on_the_gpu(self):
        """The parameter and the solve are then on different devices."""
        for build in (_qp_layer, _lp_layer, _socp_layer):
            for method in ('hsd', 'ori'):
                with self.subTest(layer=build.__name__, method=method):
                    layer = build()
                    arguments = {'method': method}
                    on_gpu = _values(requires_grad=True)
                    expected, = layer(on_gpu, solver_args=arguments)
                    expected.square().sum().backward()

                    on_cpu = _values('cpu', requires_grad=True)
                    solution, = layer(on_cpu, solver_args=arguments)
                    solution.square().sum().backward()
                    self.assertEqual(solution.device, on_gpu.device)
                    self.assertEqual(on_cpu.grad.device, torch.device('cpu'))
                    torch.testing.assert_close(
                        solution, expected, atol=1e-6, rtol=0)
                    torch.testing.assert_close(
                        on_cpu.grad, on_gpu.grad.cpu(), atol=1e-5, rtol=0)

                    with torch.no_grad():
                        inference, = layer(
                            _values('cpu'), solver_args=arguments)
                    self.assertEqual(inference.device, on_gpu.device)
                    torch.testing.assert_close(
                        inference, expected, atol=1e-6, rtol=0)

    def test_gradient_has_the_dtype_of_its_parameter(self):
        layer = _qp_layer()
        double = _values(requires_grad=True)
        layer(double)[0].square().sum().backward()
        single = _values().float().requires_grad_(True)
        layer(single)[0].square().sum().backward()
        self.assertEqual(single.grad.dtype, torch.float32)
        torch.testing.assert_close(
            single.grad, double.grad.float(), atol=1e-5, rtol=0)

    def test_no_tensor_is_requested_on_an_unnamed_gpu(self):
        """Layers and direct solves, both methods, with and without SOC."""
        device = torch.device('cuda', torch.cuda.current_device())
        for build in (_qp_layer, _lp_layer, _socp_layer):
            for method in ('hsd', 'ori'):
                value = _values(device, requires_grad=True)
                with self.subTest(layer=build.__name__, method=method), \
                        _bare_cuda_requests() as found:
                    layer = build()
                    solution, = layer(value, solver_args={'method': method})
                    solution.square().sum().backward()
                    with torch.no_grad():
                        layer(value.detach().cpu(),
                              solver_args={'method': method})
                    self.assertEqual(found, [])

        # Direct solves of min 0.5 x'Px + q'x over x >= 0. With P = 0 the
        # KKT pattern is handed over as a scipy matrix, which has no device.
        options = dict(dtype=torch.float64, device=device)
        a = -torch.eye(2, **options)
        b = torch.zeros(2, 2, **options)
        problems = {
            'qp': (torch.eye(2, **options),
                   torch.tensor([[1.0, -2.0], [-1.0, 0.5]], **options)),
            'lp': (torch.zeros(2, 2, **options),
                   torch.tensor([[1.0, 2.0], [1.0, 0.5]], **options)),
        }
        for name, (p, q) in problems.items():
            for method in ('hsd', 'ori'):
                with self.subTest(direct=name, method=method), \
                        _bare_cuda_requests() as found:
                    solve_batch(p, q, a, b, [('l', 2)], method=method)
                    self.assertEqual(found, [])

    def test_the_check_above_sees_an_unnamed_gpu(self):
        with _bare_cuda_requests() as found:
            torch.zeros(1, device='cuda')
            torch.zeros(1).to('cuda')
            torch.zeros(1).cuda()
            torch.zeros(1, device='cuda:0').to(torch.float32)
            torch.zeros(1).to(torch.device('cuda', 0))
        self.assertEqual([entry.split(' ')[0] for entry in found],
                         ['zeros', 'to', 'cuda'])


@unittest.skipUnless(CUDA and torch.cuda.device_count() > 1,
                     'two CUDA devices are required')
class TwoGpuTests(unittest.TestCase):
    def test_layers_solve_on_the_gpu_that_is_not_current(self):
        current = torch.cuda.current_device()
        here = torch.device('cuda', current)
        other = torch.device(
            'cuda', (current + 1) % torch.cuda.device_count())
        for build in (_qp_layer, _lp_layer, _socp_layer):
            for method in ('hsd', 'ori'):
                with self.subTest(layer=build.__name__, method=method):
                    layer = build()
                    arguments = {'method': method}
                    first = _values(here, requires_grad=True)
                    expected, = layer(first, solver_args=arguments)
                    expected.square().sum().backward()

                    second = _values(other, requires_grad=True)
                    solution, = layer(second, solver_args=arguments)
                    solution.square().sum().backward()
                    self.assertEqual(solution.device, other)
                    self.assertEqual(second.grad.device, other)
                    torch.testing.assert_close(
                        solution.cpu(), expected.cpu(), atol=1e-6, rtol=0)
                    torch.testing.assert_close(
                        second.grad.cpu(), first.grad.cpu(),
                        atol=1e-5, rtol=0)
                    self.assertEqual(
                        set(layer._parameter_map_cache),
                        {(here, torch.float64), (other, torch.float64)})

                    # Inputs on the current GPU, solved on the other one.
                    moved = _values(here, requires_grad=True)
                    solution, = layer(
                        moved,
                        solver_args={**arguments, 'device': str(other)})
                    solution.square().sum().backward()
                    self.assertEqual(solution.device, other)
                    self.assertEqual(moved.grad.device, here)
                    torch.testing.assert_close(
                        moved.grad, first.grad, atol=1e-5, rtol=0)

                    with torch.no_grad():
                        inference, = layer(
                            _values(other), solver_args=arguments)
                    self.assertEqual(inference.device, other)
                    torch.testing.assert_close(
                        inference.cpu(), expected.cpu(), atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
