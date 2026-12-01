, **paramsfrom typing import Callable
from operators import Array

G = Callable[..., Array]

# Euler method
def euler_step(U: Array,
               dt: float,
               G: G,
              **params: float) -> Array:
    return U + dt * G(U, **params)

#Runge-Kutta
def RK_step(U: Array,
            dt: float,
            G: G,
           **params: float) -> Array:
    k1 = G(U, **params)
    k2 = G(U + 0.5 * dt * k1, **params)
    k3 = G(U + 0.5 * dt * k2, **params)
    k4 = G(U + dt * k3, **params)

    return U + dt / 6. * (k1 + 2*k2 + 2*k3 + k4)