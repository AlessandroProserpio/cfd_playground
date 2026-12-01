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

def plot_error(
    times: np.ndarray,
    error_euler: np.ndarray,
    error_rk: np.ndarray,
    ax=None,
) -> Axes:
    """
    Plot the evolution of the L² error for the Euler and RK4 schemes.

    Parameters
    ----------
    times : np.ndarray
        Array of time values at which the numerical solution
        has been stored.
    error_euler : np.ndarray
        Discrete L² error of the Forward Euler solution at
        each stored time.
    error_rk : np.ndarray
        Discrete L² error of the RK4 solution at each
        stored time.
    ax : matplotlib.axes.Axes, optional
        Axis on which to draw the plot. If None, a new figure
        and axis are created.

    Returns
    -------
    matplotlib.axes.Axes
        Axis containing the generated plot.

    Notes
    -----
    The error displayed is the discrete L² norm

    .. math::

        \|u_h - u\|_{L^2}
        \approx
        \sqrt{
            \Delta x
            \sum_i
            (u_i - u(x_i))^2
        },

    where u_h denotes the numerical solution and
    u the exact solution.
    """

    if ax is None:
        _, ax = plt.subplots()

    ax.plot(
        times,
        error_euler,
        label="Euler",
    )

    ax.plot(
        times,
        error_rk,
        label="RK4",
    )

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$L^2$ error")
    ax.set_title("Error evolution")
    ax.legend()

    return ax
