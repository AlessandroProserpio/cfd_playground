import numpy as np
import matplotlib.pyplot as plt

from matplotlib.axes import Axes

def plot_snapshots(
    x: np.ndarray,
    times: np.ndarray,
    history: np.ndarray,
    ax=None,
    n_curves: int = 5,
    title: str = "",
) -> Axes:
    """
    Plot solution snapshots.

    Parameters
    ----------
    x : np.ndarray
        Spatial grid.
    times : np.ndarray
        Time values.
    history : np.ndarray
        Solution history.
    ax : matplotlib.axes.Axes, optional
        Axis on which to draw the plot.
    n_curves : int
        Number of snapshots to display.
    title : str
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes
        Axis containing the plot.
    """

    if ax is None:
        fig, ax = plt.subplots()

    indices = np.linspace(
        0,
        len(times) - 1,
        n_curves,
        dtype=int,
    )

    for i in indices:
        ax.plot(
            x,
            history[i],
            label=f"t={times[i]:.2f}",
        )

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u(x,t)$")
    ax.set_title(title)
    ax.legend()

    return ax


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes


def plot_error(
    times_euler: np.ndarray,
    error_euler: np.ndarray,
    times_rk: np.ndarray,
    error_rk: np.ndarray,
    ax: Axes | None = None,
    stride: int = 10,
    title: str = "Error evolution",
) -> Axes:
    """
    Plot the evolution of the discrete L2 error for Euler and RK4.

    Parameters
    ----------
    times_euler : np.ndarray
        Time values for the Euler simulation.
    error_euler : np.ndarray
        L2 error of the Euler solution at each stored time.
    times_rk : np.ndarray
        Time values for the RK4 simulation.
    error_rk : np.ndarray
        L2 error of the RK4 solution at each stored time.
    ax : Axes, optional
        Axis on which to draw the plot.
        If None, a new figure and axis are created.
    stride : int, optional
        Plot every stride-th data point. Default is 10.
    title : str, optional
        Title of the plot.

    Returns
    -------
    Axes
        Axis containing the error curves.
    """

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        times_euler[::stride],
        error_euler[::stride],
        label="Euler",
    )

    ax.plot(
        times_rk[::stride],
        error_rk[::stride],
        label="RK",
    )

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$L^2$ error")
    ax.set_title(title)
    ax.legend()

    return ax


def plot_cfl_errors(
    lambda_values: np.ndarray,
    errors_euler: np.ndarray,
    errors_rk: np.ndarray,
    ax: Axes | None = None,
    threshold_euler: float | None = None,
    threshold_rk: float | None = None,
    title: str = "Error vs dimensionless timestep",
) -> Axes:
    """
    Plot final L2 errors against a dimensionless timestep parameter.

    Parameters
    ----------
    lambda_values : Array
        Dimensionless timestep values.
    errors_euler : Array
        Final L2 errors for Euler.
    errors_rk : Array
        Final L2 errors for RK4.
    ax : Axes, optional
        Axis on which to draw the plot.
    threshold_euler : float, optional
        Theoretical stability threshold for Euler.
    threshold_rk : float, optional
        Theoretical stability threshold for RK4.
    title : str, optional
        Figure title.

    Returns
    -------
    Axes
        Axis containing the plot.
    """

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    ax.semilogy(
        lambda_values,
        errors_euler,
        "o-",
        label="Euler",
    )

    ax.semilogy(
        lambda_values,
        errors_rk,
        "o-",
        label="RK",
    )

    if threshold_euler is not None:
        ax.axvline(
            threshold_euler,
            color="tab:blue",
            linestyle="--",
            label=fr"Euler threshold: $\lambda={threshold_euler:.3f}$",
        )

    if threshold_rk is not None:
        ax.axvline(
            threshold_rk,
            color="tab:orange",
            linestyle="--",
            label=fr"RK threshold: $\lambda={threshold_rk:.3f}$",
        )

    ax.set_xlabel(r"Dimensionless timestep $\lambda$")
    ax.set_ylabel(r"Final $L^2$ error")
    ax.set_title(title)
    ax.legend()

    return ax