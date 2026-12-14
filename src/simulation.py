import numpy as np
from numpy.typing import NDArray
from typing import Callable, Any
from integrators import euler_step, RK_step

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


def cfl_sweep(
    U0: Array,
    x: Array,
    dt_values: Array,
    T: float,
    rhs: G,
    exact_solution: Callable,
    dx: float,
) -> tuple[Array, Array]:
    """
    Compute the final L2 errors of Euler and RK4 for different timesteps.

    Parameters
    ----------
    U0 : Array
        Initial condition sampled on the spatial grid.
    x : Array
        Spatial grid.
    dt_values : Array
        Array of timesteps to investigate.
    T : float
        Final simulation time.
    rhs : RHS
        Spatially discretised PDE right-hand side, with
        physical parameters already fixed.
    exact_solution : Callable
        Exact solution with signature exact_solution(x, t).
    dx : float
        Spatial mesh size.

    Returns
    -------
    errors_euler : Array
        Final discrete L2 errors for Forward Euler.
    errors_rk : Array
        Final discrete L2 errors for RK4.
    """

    errors_euler = []
    errors_rk = []

    for dt in dt_values:

        times_euler, history_euler = simulate(
            U0, dt, T, rhs, euler_step
        )

        times_rk, history_rk = simulate(
            U0, dt, T, rhs, RK_step
        )

        error_euler = compute_error(
            history_euler,
            exact_solution,
            x,
            times_euler,
            dx,
        )

        error_rk = compute_error(
            history_rk,
            exact_solution,
            x,
            times_rk,
            dx,
        )

        errors_euler.append(error_euler[-1])
        errors_rk.append(error_rk[-1])

    return np.array(errors_euler), np.array(errors_rk)


def amplification_sweep(
    U0: Array,
    dt_values: Array,
    T: float,
    rhs: G,
    stepper: Stepper,
    dx: float,
) -> list[tuple[Array, Array]]:
    """
    Compute the relative L2 amplification for different timesteps.

    Parameters
    ----------
    U0 : Array
        Initial condition sampled on the spatial grid.
    dt_values : Array
        Timesteps to investigate.
    T : float
        Final simulation time.
    rhs : RHS
        Spatially discretised PDE right-hand side, with
        physical parameters already fixed.
    stepper : Stepper
        Time integration method (Euler or RK4).
    dx : float
        Spatial mesh size.

    Returns
    -------
    list[tuple[Array, Array]]
        List containing (times, amplification) for each timestep,
        in the same order as dt_values.
    """

    results = []

    for dt in dt_values:

        times, history = simulate(
            U0,
            float(dt),
            T,
            rhs,
            stepper,
        )

        norms = np.sqrt(
            dx * np.sum(history**2, axis=1)
        )

        amplification = norms / norms[0]

        results.append((times, amplification))

    return results