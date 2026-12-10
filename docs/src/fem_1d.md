# The finite element method in 1D

This page derives the finite element method for the Poisson equation in 1D and shows
where each step appears in the code.

## Notation

The uniform mesh of ``[a, b]`` has the nodes ``x_i = a + i \, \Delta x``,
``i \in \{0, \dots, N\}``, and the ``N`` elements ``\Omega_e = [x_e, x_{e+1}]``,
``e \in \{0, \dots, N - 1\}``, all of length ``\Delta x = (b - a) / N`` (`mesh.dx`).

!!! note "Indices in Julia"
    Julia arrays start at 1, so the element ``\Omega_e`` is the element `e + 1` of the mesh
    and its left end point ``x_e`` is `mesh.coordinates[e + 1]`.

## Weak form

Consider the Poisson equation with Dirichlet boundary conditions,
```math
-u'' = f \quad \text{in } (a, b), \qquad u(a) = g_a, \quad u(b) = g_b.
```
Multiplying by a test function ``v`` with ``v(a) = v(b) = 0`` and integrating by parts
gives the weak form: find ``u`` with the boundary values ``g_a, g_b`` such that
```math
a(u, v) := \int_a^b u' v' \,\mathrm{d}x = \int_a^b f v \,\mathrm{d}x = \langle f, v \rangle_{L^2}
\qquad \forall v.
```
The finite element method replaces ``u`` and ``v`` by continuous, piecewise linear
functions ``u_h, v_h \in V_h``.

## Hat functions and global matrices

The nodal basis of ``V_h`` consists of the hat functions ``\psi_0, \dots, \psi_N`` with
``\psi_i(x_j) = \delta_{ij}``. Inserting ``u_h = \sum_j u_j \psi_j`` and testing with
``v_h = \psi_i`` for the interior nodes ``i \in \{1, \dots, N - 1\}`` gives the linear system
```math
A \boldsymbol{u}_h = \boldsymbol{b}, \qquad
A_{i,j} = a(\psi_j, \psi_i), \qquad b_i = \langle f, \psi_i \rangle_{L^2},
```
with the matrix ``A`` of the bilinear form and the load vector ``\boldsymbol{b}``. The
matrix ``A`` is built from the matrices of the single terms:

| Integral | Matrix | Name |
|:---------|:-------|:-----|
| ``\int_a^b \psi_j \psi_i \,\mathrm{d}x`` | ``M_{i,j}`` | mass matrix (`mass_matrix`) |
| ``\int_a^b \psi_j' \psi_i' \,\mathrm{d}x`` | ``K_{i,j}`` | stiffness matrix (`stiffness_matrix`) |
| ``\int_a^b f \psi_i \,\mathrm{d}x`` | ``b_i`` | load vector of the source term (`calc_source_term!`) |

For the Poisson equation, ``a(u, v) = \int_a^b u' v' \,\mathrm{d}x``, so ``A = K``. For
other equations, ``A`` combines several matrices, e.g., ``A = \varepsilon K + c M`` for
``-\varepsilon u'' + c u = f``. On the uniform mesh,
```math
K = \frac{1}{\Delta x}
\begin{bmatrix}
  \ddots & \ddots & \\
  -1 & 2 & -1 \\
  & \ddots & \ddots
\end{bmatrix},
\qquad
M = \frac{\Delta x}{6}
\begin{bmatrix}
  \ddots & \ddots & \\
  1 & 4 & 1 \\
  & \ddots & \ddots
\end{bmatrix}.
```
Both are tridiagonal: ``\psi_i`` and ``\psi_j`` overlap only if ``|i - j| \le 1``.
The code never builds ``K`` or ``M``; it only uses their element contributions.

## Reference element

The reference element is ``\hat{\Omega} = [0, 1]`` with the nodes ``0`` and ``1`` and the
nodal basis
```math
\hat\psi_1(\xi) = 1 - \xi, \qquad \hat\psi_2(\xi) = \xi.
```
Its mass and stiffness matrices are
```math
\hat{M} = \Bigl( \int_0^1 \hat\psi_j \hat\psi_i \,\mathrm{d}\xi \Bigr)_{i,j}
= \frac{1}{6} \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix},
\qquad
\hat{K} = \Bigl( \int_0^1 \hat\psi_j' \hat\psi_i' \,\mathrm{d}\xi \Bigr)_{i,j}
= \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}.
```
The element ``\Omega_e`` is the image of ``\hat{\Omega}`` under ``x = x_e + \Delta x \, \xi``. Since
``\mathrm{d}x = \Delta x \,\mathrm{d}\xi`` and ``\frac{\mathrm{d}}{\mathrm{d}x} = \frac{1}{\Delta x} \frac{\mathrm{d}}{\mathrm{d}\xi}``,
the element matrices are
```math
\boxed{M^{(e)} = \Delta x \, \hat{M}, \qquad K^{(e)} = \frac{1}{\Delta x} \hat{K}.}
```

In the code, `LagrangeBasis(polydeg = 1)` stores ``\hat{M}`` (`mass_matrix`) and ``\hat{K}``
(`stiffness_matrix`) as `FixedSizeArrayDims` with the static size ``2 \times 2``.

## Element by element: local operator and summation

The integrals split into sums over the elements,
```math
\int_a^b u_h' \psi_i' \,\mathrm{d}x = \sum_{e=0}^{N-1} \int_{\Omega_e} u_h' \psi_i' \,\mathrm{d}x.
```
On ``\Omega_e``, only the two hat functions of its nodes do not vanish. With the local
values ``\boldsymbol{u}^{(e)} = (u_e, u_{e+1})^T``, the element ``\Omega_e`` contributes
```math
\boldsymbol{r}^{(e)} = K^{(e)} \boldsymbol{u}^{(e)}
```
to the equations of its two nodes. The interior node ``x_i`` is shared by
``\Omega_{i-1}`` (local node 2) and ``\Omega_i`` (local node 1), so
```math
(K \boldsymbol{u}_h)_i = r^{(i-1)}_2 + r^{(i)}_1.
```

### Storage element by element

The code stores the nodal values element by element: the column `u[:, e + 1]` holds the
values at the two nodes of ``\Omega_e``, i.e., `u[1, e + 1]` ``= u_e`` and
`u[2, e + 1]` ``= u_{e+1}``. `node_coordinates(mesh, basis)` gives the coordinates of
these nodes in the same layout. A node shared by two elements has one copy in each of
them: the value ``u_i`` at the interior node ``x_i`` is stored in `u[2, i]` (end of
``\Omega_{i-1}``) and in `u[1, i + 1]` (start of ``\Omega_i``). For a continuous function,
both copies are equal.

``K \boldsymbol{u}_h`` is computed in two steps:

1. **Local operator** (`calc_stiffness_term!`): every element computes
   ``\boldsymbol{r}^{(e)} = \frac{1}{\Delta x} \hat{K} \boldsymbol{u}^{(e)}`` and stores
   it in its own entries. No element reads or writes the entries of another element.
2. **Direct stiffness summation** (`direct_stiffness_summation!`): the two copies of a
   shared node ``x_i`` hold ``r^{(i-1)}_2`` and ``r^{(i)}_1``. Both are replaced by their
   sum, which is ``(K \boldsymbol{u}_h)_i``. After the summation, the copies are equal
   again.

`calc_mass_term!` applies the mass matrix in the same way, with the element matrices
``M^{(e)} = \Delta x \, \hat{M}``. Both call the same loop over the elements with a
different element matrix.

For the load vector, ``f`` is replaced by its piecewise linear interpolant
``\sum_j f(x_j) \psi_j``, so that ``\boldsymbol{b} = M f(\boldsymbol{x})``: the mass
matrix applied to the nodal values of ``f``, computed element by element with
`calc_source_term!` and then summed with `direct_stiffness_summation!`.

!!! note "Why store copies?"
    Since every element only writes its own entries, the loop over the elements has no
    conflicts between elements, e.g., when the elements are distributed over threads,
    GPU blocks, or MPI processes. All coupling between elements is in
    `direct_stiffness_summation!`.

## Quadratic elements

With `LagrangeBasis(polydeg = 2)`, every element has a third node at its midpoint, and
``u_h`` is a quadratic polynomial on each element. On the reference element, the nodes
are ``0``, ``1/2``, and ``1`` and the nodal basis is
```math
\hat\psi_1(\xi) = (1 - \xi)(1 - 2\xi), \qquad
\hat\psi_2(\xi) = 4 \xi (1 - \xi), \qquad
\hat\psi_3(\xi) = \xi (2\xi - 1).
```
With the same definitions as above, the reference matrices are
```math
\hat{M} = \frac{1}{30} \begin{bmatrix} 4 & 2 & -1 \\ 2 & 16 & 2 \\ -1 & 2 & 4 \end{bmatrix},
\qquad
\hat{K} = \frac{1}{3} \begin{bmatrix} 7 & -8 & 1 \\ -8 & 16 & -8 \\ 1 & -8 & 7 \end{bmatrix},
```
and the element matrices are again ``M^{(e)} = \Delta x \, \hat{M}`` and
``K^{(e)} = \frac{1}{\Delta x} \hat{K}``. The load vector uses the piecewise quadratic
interpolant of ``f``.

The rest of the code is the same as for linear elements. The midpoint belongs to one
element only, so it has a single copy, and `direct_stiffness_summation!`,
`inner_product`, and the boundary conditions only use the first and the last node of
each element.

## Cubic elements

With `LagrangeBasis(polydeg = 3)`, every element has two interior nodes, and ``u_h`` is a
cubic polynomial on each element. On the reference element, the nodes are ``0``,
``1/3``, ``2/3``, and ``1`` and the nodal basis is
```math
\begin{aligned}
\hat\psi_1(\xi) &= \tfrac{1}{2} (1 - \xi)(1 - 3\xi)(2 - 3\xi), &
\hat\psi_2(\xi) &= \tfrac{9}{2} \xi (1 - \xi)(2 - 3\xi), \\
\hat\psi_3(\xi) &= \tfrac{9}{2} \xi (1 - \xi)(3\xi - 1), &
\hat\psi_4(\xi) &= \tfrac{1}{2} \xi (3\xi - 1)(3\xi - 2),
\end{aligned}
```
with the reference matrices
```math
\hat{M} = \frac{1}{1680} \begin{bmatrix}
  128 & 99 & -36 & 19 \\ 99 & 648 & -81 & -36 \\
  -36 & -81 & 648 & 99 \\ 19 & -36 & 99 & 128
\end{bmatrix},
\qquad
\hat{K} = \frac{1}{40} \begin{bmatrix}
  148 & -189 & 54 & -13 \\ -189 & 432 & -297 & 54 \\
  54 & -297 & 432 & -189 \\ -13 & 54 & -189 & 148
\end{bmatrix}.
```
As for quadratic elements, the interior nodes have a single copy, and the rest of the
code is unchanged.

## Boundary conditions

The boundary conditions are always given for both ends, as
`boundary_conditions = (x_neg = Dirichlet(g_a), x_pos = Dirichlet(g_b))`, where the
functions `g_a(x)` and `g_b(x)` give the boundary values. The boundary nodes are the
first node of the first element, `u[begin]`, and the last node of the last element,
`u[end]`.

There is no equation for a Dirichlet node: its value is given. The code
- sets the boundary values ``u_0 = g_a`` and ``u_N = g_b`` (`set_boundary_values!`), and
- sets the boundary entries of every residual and of every product with the matrix to
  zero (`set_boundary_zero!`).

Thus, every vector that is added to ``\boldsymbol{u}`` vanishes at the boundary nodes, and
the boundary values only need to be set once.

## Poisson equation

`solve_poisson` writes ``u_h = u_{\partial} + w`` where ``u_{\partial}`` has the
boundary values and vanishes at the interior nodes, and ``w`` vanishes at the boundary
nodes. Then ``w`` solves
```math
A_{II} \boldsymbol{w}_I = \boldsymbol{b}_I - (A \boldsymbol{u}_{\partial})_I,
```
where the index ``I`` denotes the interior nodes ``x_1, \dots, x_{N-1}``. The term
``-A \boldsymbol{u}_{\partial}`` moves the known boundary values to the right-hand side,
e.g., ``g_a / \Delta x`` in the equation of ``x_1``. ``A_{II}`` is symmetric positive
definite, so the system is solved with the conjugate gradient method.

The steps of `solve_poisson` are:
1. `set_boundary_values!` sets ``\boldsymbol{u} = \boldsymbol{u}_{\partial}``.
2. `rhs!` computes ``\boldsymbol{b} - A \boldsymbol{u}_{\partial}`` at the interior nodes
   and zero at the boundary nodes: `calc_source_term!`, `calc_stiffness_term!` with the
   coefficient ``-1``, `direct_stiffness_summation!`, and `set_boundary_zero!`.
3. `conjugate_gradient!` computes ``\boldsymbol{w}``. It calls `apply_stiffness!` for the
   products ``A_{II} \boldsymbol{p}`` and `inner_product` for the inner products.
4. ``\boldsymbol{u} \leftarrow \boldsymbol{u}_{\partial} + \boldsymbol{w}``.

### Conjugate gradient method

The conjugate gradient (CG) method solves a linear system ``A \boldsymbol{x} =
\boldsymbol{b}`` with a symmetric positive definite matrix ``A``. In `solve_poisson`,
``A = A_{II}``, ``\boldsymbol{x} = \boldsymbol{w}_I``, and
``\boldsymbol{b} = \boldsymbol{b}_I - (A \boldsymbol{u}_{\partial})_I`` is the vector
computed by `rhs!`.

**Why.** CG never reads an entry of ``A``: it only needs the product
``A \boldsymbol{p}`` with a vector ``\boldsymbol{p}``. In `solve_poisson`, this product is
computed by `apply_stiffness!` element by element (`calc_stiffness_term!`, then
`direct_stiffness_summation!`, then `set_boundary_zero!` to remove the boundary rows),
so ``A`` is never assembled or stored. The memory is a
few vectors, and the same code works for any element type and dimension. A direct
solver, e.g., Gaussian elimination, needs the assembled matrix instead.

**Idea.** The solution of ``A \boldsymbol{x} = \boldsymbol{b}`` is the minimizer of the
energy
```math
J(\boldsymbol{x}) = \tfrac{1}{2} \boldsymbol{x}^T A \boldsymbol{x}
- \boldsymbol{x}^T \boldsymbol{b}.
```
Starting from ``\boldsymbol{x} = 0``, CG minimizes ``J`` along search directions
``\boldsymbol{p}_0, \boldsymbol{p}_1, \dots`` that are ``A``-conjugate, i.e.,
``\boldsymbol{p}_j^T A \boldsymbol{p}_k = 0`` for ``j \neq k``. Thus, a step along
``\boldsymbol{p}_k`` does not undo the minimization along the previous directions.

**Algorithm** (`conjugate_gradient!(x, apply_A!, b, inner_product)`). Start with
``\boldsymbol{x} = 0`` and the residual ``\boldsymbol{r} = \boldsymbol{b} - A
\boldsymbol{x} = \boldsymbol{b}``, and set ``\boldsymbol{p} = \boldsymbol{r}``. Repeat until
``\|\boldsymbol{r}\| \le`` `reltol` ``\|\boldsymbol{b}\|``:
```math
\begin{aligned}
\alpha &= \frac{\boldsymbol{r}^T \boldsymbol{r}}{\boldsymbol{p}^T A \boldsymbol{p}}, &
\boldsymbol{x} &\leftarrow \boldsymbol{x} + \alpha \boldsymbol{p}, &
\boldsymbol{r}_{\text{new}} &= \boldsymbol{r} - \alpha A \boldsymbol{p}, \\
\beta &= \frac{\boldsymbol{r}_{\text{new}}^T \boldsymbol{r}_{\text{new}}}
               {\boldsymbol{r}^T \boldsymbol{r}}, &
\boldsymbol{p} &\leftarrow \boldsymbol{r}_{\text{new}} + \beta \boldsymbol{p}.
\end{aligned}
```
Each iteration costs one product ``A \boldsymbol{p}`` and two inner products.

**Convergence.** In exact arithmetic, CG finds the solution after at most as many
iterations as there are unknowns, ``N - 1`` for the Poisson equation. The error
decreases at least like ``\bigl((\sqrt{\kappa} - 1) / (\sqrt{\kappa} + 1)\bigr)^k``
after ``k`` iterations, where ``\kappa`` is the condition number of ``A``. For the
Poisson equation, ``\kappa \approx 4 N^2 / \pi^2``. Thus, the number of iterations grows like ``N``.

**Inner products.** The inner products must count each node once. Since the two copies
of a shared node are equal, `inner_product` sums the products of all entries and
subtracts the second copy of every shared node.
