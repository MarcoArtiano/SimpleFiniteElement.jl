# SimpleFiniteElement.jl

SimpleFiniteElement.jl is a small finite element code for teaching. It solves the
Poisson equation in 1D with linear Lagrange elements and is organized in the same way as
research codes such as [Trixi.jl](https://github.com/trixi-framework/Trixi.jl):
a mesh, a basis on the reference element, and operators applied on each element.

All operators are applied **element by element**: for every element, we gather the
values of its nodes, apply the element matrix, and add the result to its nodes.
No global matrix is assembled.

## Contents

- [The finite element method in 1D](@ref): weak form, hat functions, element matrices,
  and how the code computes everything element by element.
- [Reference](@ref): docstrings of all functions and types.

## Quick start

The Poisson equation ``-u'' = \pi^2 \sin(\pi x)`` on ``[0, 1]`` with ``u(0) = 0`` and
``u(1) = 1``, whose exact solution is ``u(x) = \sin(\pi x) + x``:

```julia
using SimpleFiniteElement

solution_exact(x) = sinpi(x) + x
source(x) = pi^2 * sinpi(x)

mesh = CartesianMesh1D(0.0, 1.0; n_elements = 16)
basis = LagrangeBasis(polydeg = 1)
u = solve_poisson(mesh, basis, source;
                  boundary_conditions = (x_neg = Dirichlet(solution_exact),
                                         x_pos = Dirichlet(solution_exact)))
maximum(abs, u .- solution_exact.(mesh.coordinates))
```

More examples are in the folder `examples/`.

## Structure of the code

| File | Content |
|:-----|:--------|
| `src/meshes/cartesian_mesh_1d.jl` | `CartesianMesh1D`: node coordinates and the nodes of each element |
| `src/basis/lagrange_basis.jl` | `LagrangeBasis`: reference mass and stiffness matrices on ``[0, 1]`` |
| `src/boundary_conditions.jl` | `Dirichlet` |
| `src/local_operators.jl` | element-by-element application of the stiffness matrix and the load vector |
| `src/poisson.jl` | `solve_poisson` with a matrix-free conjugate gradient method |
