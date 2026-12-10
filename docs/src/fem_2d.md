# The finite element method in 2D

This page extends [The finite element method in 1D](@ref) to the Poisson equation on a
rectangle with bilinear (Q1) elements. The solver, `rhs!`, and the conjugate gradient
method are the same as in 1D; only the mesh, the element operators, the summation at
shared nodes, and the boundary conditions are new.

## Notation

The uniform mesh of ``[a_x, b_x] \times [a_y, b_y]`` has the nodes ``(x_i, y_j)`` with
``x_i = a_x + i \, \Delta x``, ``i \in \{0, \dots, N_x\}``, and
``y_j = a_y + j \, \Delta y``, ``j \in \{0, \dots, N_y\}``, and the ``N_x N_y`` elements
```math
\Omega_{e_x, e_y} = [x_{e_x}, x_{e_x + 1}] \times [y_{e_y}, y_{e_y + 1}],
```
all of size ``\Delta x \times \Delta y`` (`mesh.dx`, `mesh.dy`).

!!! note "Element numbers in Julia"
    `CartesianMesh2D((a_x, a_y), (b_x, b_y); n_elements = (N_x, N_y))` numbers the
    elements row by row: the element ``\Omega_{e_x, e_y}`` has the indices
    `(ex, ey) = (e_x + 1, e_y + 1)` and the number
    `element_index(ex, ey, mesh) = ex + (ey - 1) * N_x`.

## Weak form

The Poisson equation with Dirichlet boundary conditions,
```math
-\Delta u = f \quad \text{in } \Omega, \qquad u = g \quad \text{on } \partial\Omega,
```
gives, after multiplying by a test function ``v`` with ``v = 0`` on ``\partial\Omega``
and integrating by parts, the weak form
```math
a(u, v) := \int_\Omega \nabla u \cdot \nabla v \,\mathrm{d}x\,\mathrm{d}y
= \int_\Omega f v \,\mathrm{d}x\,\mathrm{d}y \qquad \forall v.
```

## Bilinear basis functions

On an element with the local nodes ``x_1, x_2`` in ``x`` and ``y_1, y_2`` in ``y``,
the solution is
```math
u(x, y) = \sum_{i=1}^{2} \sum_{j=1}^{2} u_{ij} \, \psi_i(x) \, \psi_j(y),
```
where ``\psi_1, \psi_2`` are the 1D hat functions of the element. Since
``\psi_i(x_k) \, \psi_j(y_l) = \delta_{ik} \delta_{jl}``, the coefficient ``u_{ij}`` is
the value of ``u`` at the node ``(x_i, y_j)``. On the reference element
``\hat{\Omega} = [0, 1]^2``, the 1D functions are ``\hat\psi_1(\xi) = 1 - \xi`` and
``\hat\psi_2(\xi) = \xi``. Thus, the 2D code uses the same
`LagrangeBasis(polydeg = 1)` as in 1D.

With `LagrangeBasis(polydeg = 2)`, the same code gives biquadratic (Q2) elements with
``3 \times 3`` nodes: the sums run from ``1`` to ``3``, and ``\psi_1, \psi_2, \psi_3``
are the quadratic functions of [Quadratic elements](@ref). The node at the center of
an element belongs to that element only. In the same way,
`LagrangeBasis(polydeg = 3)` gives bicubic (Q3) elements with ``4 \times 4`` nodes and
the functions of [Cubic elements](@ref).

## Element matrices

With the test function ``v(x, y) = \psi_i(x) \, \psi_j(y)``, every integral over an
element splits into 1D integrals in ``x`` and in ``y``:
```math
\int_{\Omega_e} \nabla u \cdot \nabla v \,\mathrm{d}x\,\mathrm{d}y
= \sum_{k, l} u_{kl} \Bigl(
\int \psi_k' \psi_i' \,\mathrm{d}x \int \psi_l \psi_j \,\mathrm{d}y
+ \int \psi_k \psi_i \,\mathrm{d}x \int \psi_l' \psi_j' \,\mathrm{d}y \Bigr).
```
The 1D integrals are ``\int \psi_k \psi_i \,\mathrm{d}x = \Delta x \, \hat{M}_{ik}`` and
``\int \psi_k' \psi_i' \,\mathrm{d}x = \hat{K}_{ik} / \Delta x``, and the same in ``y``
with ``\Delta y``. Hence, the element matrices act on the nodal values as
```math
\boxed{
\begin{aligned}
\bigl( K^{(e)} \boldsymbol{u} \bigr)_{ij}
&= \sum_{k, l} \Bigl( \frac{\Delta y}{\Delta x} \, \hat{K}_{ik} \, \hat{M}_{jl}
+ \frac{\Delta x}{\Delta y} \, \hat{M}_{ik} \, \hat{K}_{jl} \Bigr) u_{kl}, \\
\bigl( M^{(e)} \boldsymbol{u} \bigr)_{ij}
&= \Delta x \, \Delta y \sum_{k, l} \hat{M}_{ik} \, \hat{M}_{jl} \, u_{kl}.
\end{aligned}
}
```
Every term has the form ``\sum_{k, l} A_{ik} \, B_{jl} \, u_{kl}`` with a 1D matrix
``A`` along ``x`` and a 1D matrix ``B`` along ``y``.

In the code, `calc_stiffness_term!` and `calc_mass_term!` call
`calc_tensor_product_term!` with these 1D matrices, and `calc_source_term!` applies
``M^{(e)}`` to the nodal values of ``f``. No 2D matrix is stored.

## Storage element by element and summation

The code stores `u[i, j, element]`, the value at the local node ``(i, j)`` of the
element, where `i` counts in ``x`` and `j` in ``y``. A node on an edge between two
elements has two copies, and a vertex shared by four elements has four copies.

`direct_stiffness_summation!` replaces all copies of a node by their sum in two passes:
1. **Interfaces in ``x``**: the right edge of each element and the left edge of its
   right neighbor are summed pairwise, as in 1D.
2. **Interfaces in ``y``**: the upper edge of each element and the lower edge of its
   upper neighbor are summed pairwise.

At a vertex shared by the elements ``a``, ``b`` (left and right) and ``c``, ``d``
(above them), the first pass gives ``a + b`` in ``a`` and ``b`` and ``c + d`` in ``c``
and ``d``. The second pass adds these pairs, so that all four copies hold
``a + b + c + d``. Each pass only touches pairs of copies, so it has no conflicts
between interfaces.

`inner_product` counts each node once: every element counts its nodes except its last
column and row, which belong to its right and upper neighbors, and the elements at the
right and upper boundary also count their last column or row.

## Boundary conditions

The boundary conditions are given for all four sides,
```julia
boundary_conditions = (x_neg = Dirichlet(g), x_pos = Dirichlet(g),
                       y_neg = Dirichlet(g), y_pos = Dirichlet(g))
```
where `g(x, y)` gives the boundary values. `set_boundary_values!` and
`set_boundary_zero!` act on all copies of the boundary nodes, as in 1D.

## Poisson equation

`solve_poisson` is the same function as in 1D: it sets the boundary values, computes
the right-hand side with `rhs!`, and solves for the interior nodes with the conjugate
gradient method. The source term is a function of two variables, `source_terms(x, y)`.

The condition number of the stiffness matrix grows like ``N^2`` on an ``N \times N``
mesh, so the number of conjugate gradient iterations grows like ``N``, as in 1D.
