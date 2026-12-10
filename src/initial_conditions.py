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


def sinusoidal_ic(
    x: np.ndarray,
    k: float,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """
    Generate a sinusoidal initial condition.

    Parameters
    ----------
    x : Array
        Spatial grid.
    k : float
        Angular wavenumber.
    amplitude : float, optional
        Amplitude of the wave. Default is 1.
    phase : float, optional
        Phase shift in radians. Default is 0.

    Returns
    -------
    Array
        Sinusoidal initial condition evaluated on the grid.
    """
    return amplitude * np.sin(k * x + phase)