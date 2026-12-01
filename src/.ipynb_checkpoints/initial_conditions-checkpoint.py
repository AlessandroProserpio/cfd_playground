import numpy as np

def gaussian_ic(
    x: np.ndarray,
    centre: float,
    width: float,
) -> np.ndarray:
    """
    Generate a Gaussian initial condition.

    Parameters
    ----------
    x : np.ndarray
        Spatial grid.
    centre : float
        Centre of the Gaussian.
    width : float
        Width parameter.

    Returns
    -------
    np.ndarray
        Values of the Gaussian on the grid.
    """

    return np.exp(
        -width * (x - centre) ** 2
    )
