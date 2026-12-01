"""
Definition of PDEs right-hand side after spatial discretisation
"""

from operators import Dx, Dxx, Dxxx
from operators import Array

def advection_rhs(U: Array,
                  dx: float,
                  c: float) -> Array:
    return -c * Dx(U, dx)

def diffusion_rhs(U: Array,
                  dx: float,
                  nu: float) -> Array:
    return -nu * Dxx(U, dx)

def burgers_rhs(U: Array,
                dx: float,
                nu: float) -> Array:
    return - U * Dx(U, dx) + nu * Dxx(U, dx)

def kdv_rhs(U: Array,
            dx: float) -> Array:
    return - 6 * U * Dx(U, dx) - Dxxx(U, dx)

