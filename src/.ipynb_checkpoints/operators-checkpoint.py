 #### This file contains the discretised space derivatives
import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

# Discretised space derivatives up to order 3
def Dx(U: Array, dx: np.float64) -> Array:
    """
    First spatial derivative; periodic BC.
    """
    return (np.roll(U, -1) - np.roll(U, 1)) / (2*dx)

def Dxx(U: Array, dx: np.float64) -> Array:
    """
    Second spatial derivative; periodic BC.
    """
    return (np.roll(U, -1)
            -2 * U
            + np.roll(U, 1)) / (dx**2)

def Dxxx(U: Array, dx: np.float64) -> Array:
    """
    Third spatial derivative; periodic BC.
    """
    return (np.roll(U, -2)
            - 2 * np.roll(U, -1)
            + 2 * np.roll(U, 1)
            - np.roll(U, 2)
           ) / (2 * dx**3)