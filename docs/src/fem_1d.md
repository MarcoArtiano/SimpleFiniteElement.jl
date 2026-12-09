# The finite element method in 1D

This page derives the finite element method for the Poisson equation in 1D and shows
where each step appears in the code.

## Notation

The mesh of ``[a, b]`` has the nodes ``a = x_0 < x_1 < \dots < x_N = b`` and the
``N`` elements ``\Omega_k = [x_k, x_{k+1}]``, ``k \in \{0, \dots, N - 1\}``, with the
lengths ``h_k = x_{k+1} - x_k``.

!!! note "Indices in Julia"
    Julia arrays start at 1, so the node ``x_i`` is `mesh.coordinates[i + 1]` and the
    element ``\Omega_k`` is the element `k + 1` of the mesh.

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
A \boldsymbol{u}_h = \boldsymbol{b}_h, \qquad
A_{i,j} = \int_a^b \psi_j' \psi_i' \,\mathrm{d}x, \qquad
M_{i,j} = \int_a^b \psi_j \psi_i \,\mathrm{d}x,
```
with the stiffness matrix ``A`` and the mass matrix ``M``. On a uniform mesh,
```math
A = \frac{1}{h}
\begin{bmatrix}
  \ddots & \ddots & \\
  -1 & 2 & -1 \\
  & \ddots & \ddots
\end{bmatrix},
\qquad
M = \frac{h}{6}
\begin{bmatrix}
  \ddots & \ddots & \\
  1 & 4 & 1 \\
  & \ddots & \ddots
\end{bmatrix}.
```
Both are tridiagonal: ``\psi_i`` and ``\psi_j`` overlap only if ``|i - j| \le 1``.
The code never builds ``A`` or ``M``; it only uses their element contributions.

## Reference element

The reference element is ``\hat{K} = [0, 1]`` with the nodes ``0`` and ``1`` and the
nodal basis
```math
\hat\psi_1(\xi) = 1 - \xi, \qquad \hat\psi_2(\xi) = \xi.
```
Its mass and stiffness matrices are
```math
\hat{M} = \Bigl( \int_0^1 \hat\psi_j \hat\psi_i \,\mathrm{d}\xi \Bigr)_{i,j}
= \frac{1}{6} \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix},
\qquad
\hat{A} = \Bigl( \int_0^1 \hat\psi_j' \hat\psi_i' \,\mathrm{d}\xi \Bigr)_{i,j}
= \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}.
```
The element ``\Omega_k`` is the image of ``\hat{K}`` under ``x = x_k + h_k \xi``. Since
``\mathrm{d}x = h_k \,\mathrm{d}\xi`` and ``\frac{\mathrm{d}}{\mathrm{d}x} = \frac{1}{h_k} \frac{\mathrm{d}}{\mathrm{d}\xi}``,
the element matrices are
```math
\boxed{M^{(k)} = h_k \hat{M}, \qquad A^{(k)} = \frac{1}{h_k} \hat{A}.}
```

In the code, `LagrangeBasis(polydeg = 1)` stores ``\hat{M}`` (`mass_matrix`) and ``\hat{A}``
(`stiffness_matrix`) as `FixedSizeArrayDims` with the static size ``2 \times 2``.

## Element by element: gather, local operator, scatter

The integrals split into sums over the elements,
```math
\int_a^b u_h' \psi_i' \,\mathrm{d}x = \sum_{k=0}^{N-1} \int_{\Omega_k} u_h' \psi_i' \,\mathrm{d}x.
```
On ``\Omega_k``, only the two hat functions of its nodes do not vanish. With the local
values ``\boldsymbol{u}^{(k)} = (u_k, u_{k+1})^T``, the element ``\Omega_k`` contributes
```math
\boldsymbol{r}^{(k)} = A^{(k)} \boldsymbol{u}^{(k)}
```
to the equations of its two nodes. The interior node ``x_i`` is shared by
``\Omega_{i-1}`` (local node 2) and ``\Omega_i`` (local node 1), so
```math
(A \boldsymbol{u}_h)_i = r^{(i-1)}_2 + r^{(i)}_1.
```
This is how `add_stiffness_term!` computes ``A \boldsymbol{u}_h``:

1. **Gather**: copy the values of the nodes of ``\Omega_k`` into the local vector
   ``\boldsymbol{u}^{(k)}``. The global indices of the nodes are in `mesh.element_nodes`.
2. **Local operator**: ``\boldsymbol{r}^{(k)} = \frac{1}{h_k} \hat{A} \boldsymbol{u}^{(k)}``.
3. **Scatter-add**: add ``r^{(k)}_l`` to the entry of the local node ``l``.

The load vector is computed in the same way in `add_load_term!`. There, ``f`` is replaced
by its piecewise linear interpolant, so that
``\boldsymbol{b}^{(k)} = h_k \hat{M} \, (f(x_k), f(x_{k+1}))^T``.

!!! note "Local buffers"
    The local vectors ``\boldsymbol{u}^{(k)}`` and ``\boldsymbol{r}^{(k)}`` are allocated
    once (`create_local_cache`) and reused for all elements. Creating a new array inside
    the loop over the elements would allocate memory for every element.

## Boundary conditions

There is no equation for a Dirichlet node: its value is given. The code
- sets the boundary values ``u_0 = g_a`` and ``u_N = g_b`` (`set_boundary_values!`), and
- sets the corresponding entries of residuals to zero (`set_boundary_zero!`).

## Poisson equation

`solve_poisson` writes ``u_h = u_{\partial} + w`` where ``u_{\partial}`` has the
boundary values and vanishes at the interior nodes, and ``w`` vanishes at the boundary
nodes. Then ``w`` solves
```math
A_{II} \boldsymbol{w}_I = \boldsymbol{b}_I - (A \boldsymbol{u}_{\partial})_I,
```
where the index ``I`` denotes the interior nodes ``x_1, \dots, x_{N-1}``. ``A_{II}`` is
symmetric positive definite, so the system is solved with the conjugate gradient method.
The method only needs products ``A_{II} \boldsymbol{p}``, which `add_stiffness_term!`
computes element by element.
