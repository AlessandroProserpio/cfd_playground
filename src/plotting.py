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