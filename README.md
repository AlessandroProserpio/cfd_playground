# CFD Playground

A personal project aimed at developing a computational understanding of computational fluid dynamics.

The repository follows a bottom-up approach: beginning with the numerical solution of simple model equations and progressively moving towards more sophisticated CFD techniques.

## Objectives

- Understand the Method of Lines.
- Study stability and the CFL condition.
- Implement classical time integration methods.
- Explore finite difference and finite volume discretisations.
- Investigate nonlinear and dispersive PDEs.
- Progress towards incompressible Navier-Stokes solvers.

## Current Topics

### Notebook 1: The CFL Condition

Study of stability restrictions for explicit time-stepping methods applied to:

- Linear advection
- Diffusion
- Burgers' equation
- Korteweg-de Vries (KdV)

The notebook introduces:

- Spatial finite differences
- Periodic boundary conditions
- Method of Lines
- Forward Euler
- Classical Runge-Kutta (RK4)
- Numerical stability and CFL constraints

## Planned Topics

### Numerical PDEs

- Consistency, stability and convergence
- Von Neumann analysis
- Numerical diffusion
- Numerical dispersion
- Shock formation

### Discretisation Methods

- Finite differences
- Finite volumes
- Finite elements
- Spectral methods

### Fluid Dynamics

- Incompressible Navier-Stokes
- Pressure projection methods
- Lid-driven cavity flow
- Channel flow
- Turbulence modelling

## Repository Structure

```text
notebooks/
    01_CFL_condition.ipynb
    ...

src/
    operators.py
    integrators.py
    pdes.py
    initial_conditions.py
    simulation.py
    plotting.py
