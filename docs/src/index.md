# SimpleFiniteElement.jl

SimpleFiniteElement.jl is a small finite element code for teaching. It solves the
Poisson equation in 1D with linear, quadratic, or cubic elements and in 2D with
bilinear, biquadratic, or bicubic elements on Cartesian meshes, and it is organized in the same way as
research codes such as [Trixi.jl](https://github.com/trixi-framework/Trixi.jl):
a mesh, a basis on the reference element, and operators applied on each element.

The nodal values are stored **element by element**, and all operators are applied
element by element: every element applies its element matrix to its own values, and
the direct stiffness summation adds the contributions at the nodes shared by several
elements. No global matrix is assembled.

## Contents

- [The finite element method in 1D](@ref): weak form, hat functions, element matrices,
  and how the code computes everything element by element.
- [The finite element method in 2D](@ref): bilinear elements, element matrices from
  the 1D ones, and the summation at edges and vertices.
- [Reference](@ref): docstrings of all functions and types.

## Quick start

The Poisson equation ``-u'' = \pi^2 \sin(\pi x)`` on ``[0, 1]`` with ``u(0) = 0`` and
``u(1) = 1``, whose exact solution is ``u(x) = \sin(\pi x) + x``:

```julia
using SimpleFiniteElement

solution_exact(x) = sinpi(x) + x
source_terms(x) = pi^2 * sinpi(x)

mesh = CartesianMesh1D(0.0, 1.0; n_elements = 16)
basis = LagrangeBasis(polydeg = 1)
u = solve_poisson(mesh, basis; source_terms,
                  boundary_conditions = (x_neg = Dirichlet(solution_exact),
                                         x_pos = Dirichlet(solution_exact)))
maximum(abs, u .- solution_exact.(node_coordinates(mesh, basis)))
```

More examples are in the folder `examples/`.

## Structure of the code

| File | Content |
|:-----|:--------|
| `src/meshes/cartesian_mesh_1d.jl` | `CartesianMesh1D`: coordinates of the element end points and the element length `dx` |
| `src/meshes/cartesian_mesh_2d.jl` | `CartesianMesh2D`: coordinates of the element edges in x and y, `dx`, `dy`, and `element_index` |
| `src/basis/lagrange_basis.jl` | `LagrangeBasis`: reference mass and stiffness matrices on ``[0, 1]`` |
| `src/element_layout.jl`, `src/element_layout_2d.jl` | `node_coordinates`, `direct_stiffness_summation!`, and `inner_product` |
| `src/boundary_conditions.jl`, `src/boundary_conditions_2d.jl` | `Dirichlet`, `set_boundary_values!`, and `set_boundary_zero!` |
| `src/local_operators.jl`, `src/local_operators_2d.jl` | `calc_stiffness_term!`, `calc_mass_term!`, and `calc_source_term!`, element by element |
| `src/poisson.jl` | `solve_poisson`, `rhs!`, and the matrix-free conjugate gradient method |
