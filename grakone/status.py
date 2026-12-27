"""Per-sample solver status codes and the errors a solve raises.

The batched solver returns a (B,) int8 tensor of the status codes. The layer
raises SolverError by default when a batch contains infeasible or unbounded
samples (pass solver_args={'raise_on_error': False} to opt out), and
CenteringFailure when the point for the backward pass could not be reached.
"""

SOLVED = 0
MAX_ITERATIONS = 1
PRIMAL_INFEASIBLE = 2
DUAL_INFEASIBLE = 3

STATUS_NAMES = ('solved', 'max_iterations', 'primal_infeasible',
                'dual_infeasible')


class SolverError(RuntimeError):
    """A solve failed. Raised as such for infeasible or unbounded samples."""


class CenteringFailure(SolverError):
    """The centering before the backward pass did not finish.

    ``rows`` lists the batch rows that were left unfinished, ``steps`` is the
    number of centering iterations completed, and ``residuals`` holds the
    centering residual of each of those rows. The other rows of the batch
    had finished; solving them again without the failed rows succeeds.
    """
    def __init__(self, message, failed, iterations, merit):
        super().__init__(message)
        self.rows = failed.nonzero(as_tuple=False).flatten().tolist()
        self.steps = iterations
        self.residuals = merit[failed].detach().cpu().tolist()
