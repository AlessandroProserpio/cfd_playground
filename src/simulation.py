import numpy as np
from numpy.typing import NDArray
from typing import Callable, Any

from operators import Array
from integrators import G

Stepper = Callable[..., Array]


def simulate(
    U0: Array,
    dt: float,
    T: float,
    rhs: G,
    stepper: Stepper,
    **params: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve a time-dependent PDE using the Method of Lines.

    Parameters
    ----------
    U0 : Array
        Initial condition sampled on the spatial grid.
    dt : float
        Time step.
    T : float
        Final simulation time.
    rhs : callable
        Spatially discretised PDE right-hand side.
    stepper : callable
        Time integration routine (Euler, RK4, etc.).
    **params
        Additional parameters passed to the PDE.

    Returns
    -------
    times : np.ndarray
        Array of time values.
    history : np.ndarray
        Solution snapshots at every stored time step.
    """

    U = U0.copy()

    history = [U.copy()]

    Nt = int(T / dt)

    for _ in range(Nt):
        U = stepper(
            U,
            dt,
            rhs,
            **params,
        )

        history.append(U.copy())

    times = np.arange(len(history)) * dt

    return times, np.array(history)

def compute_error(
    history: np.ndarray,
    exact_solution,
    x: np.ndarray,
    times: np.ndarray,
    dx: float,
    **params,
) -> np.ndarray:

    """
    Compute the discrete L² error at each time step.

    Parameters
    ----------
    history : np.ndarray
        Numerical solution history.
    exact_solution : callable
        Exact solution function.
    x : np.ndarray
        Spatial grid.
    times : np.ndarray
        Time values.
    dx : float
        Mesh spacing.
    **params
        Additional parameters required by the exact solution.

    Returns
    -------
    np.ndarray
        Array containing the error at each time step.
    """

    errors = []

    for n, t in enumerate(times):

        U_exact = exact_solution(
            x,
            t,
            **params,
        )

        error = np.sqrt(
            dx * np.sum(
                (history[n] - U_exact) ** 2
            )
        )

        errors.append(error)

    return np.array(errors)
