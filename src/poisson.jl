"""
    solve_poisson(mesh, basis; source_terms, boundary_conditions,
                  reltol = 1.0e-12, maxiters = 10 * length(mesh.coordinates))

Solve `-u'' = f` with the source term `f(x) = source_terms(x)` and the Dirichlet boundary
conditions `boundary_conditions = (x_neg = ..., x_pos = ...)` and return the nodal values
`u[i, element]` of the finite element solution at the coordinates
`node_coordinates(mesh, basis)`. The stiffness matrix is only applied element by
element, inside the conjugate gradient method.
"""
function solve_poisson(mesh::CartesianMesh1D, basis; source_terms,
                       boundary_conditions::NamedTuple, reltol = 1.0e-12,
                       maxiters = 10 * length(mesh.coordinates))
    x = node_coordinates(mesh, basis)

    # u = u_boundary + w: u_boundary carries the boundary values and vanishes at all
    # interior nodes, while w vanishes at the boundary nodes.
    u = zero(x)
    set_boundary_values!(u, mesh, boundary_conditions)

    rhs = similar(u)
    rhs!(rhs, u, mesh, basis, source_terms)

    # Stiffness matrix restricted to the interior nodes
    function apply_stiffness!(Aw, w)
        Aw .= 0
        calc_stiffness_term!(Aw, w, 1, mesh, basis)
        direct_stiffness_summation!(Aw, mesh)
        set_boundary_zero!(Aw, mesh)
        return nothing
    end

    w = similar(u)
    conjugate_gradient!(w, apply_stiffness!, rhs, (a, b) -> inner_product(a, b, mesh);
                        reltol, maxiters)
    u .+= w

    return u
end

"""
    rhs!(du, u, mesh, basis, source_terms)

Compute `du = b - A u` at the interior nodes and `du = 0` at the boundary nodes, where
`A = K` is the stiffness matrix and the load vector `b = M f` uses the piecewise linear
interpolant of `f(x) = source_terms(x)`.
"""
function rhs!(du, u, mesh::CartesianMesh1D, basis, source_terms::Source) where {Source}
    du .= 0
    calc_source_term!(du, source_terms, mesh, basis)
    calc_stiffness_term!(du, u, -1, mesh, basis)
    direct_stiffness_summation!(du, mesh)
    set_boundary_zero!(du, mesh)
    return nothing
end

"""
    conjugate_gradient!(x, apply_A!, b, inner_product; reltol, maxiters)

Solve `A x = b` for a symmetric positive definite `A` with the conjugate gradient
method, starting from `x = 0`. `apply_A!(y, x)` computes `y = A x`, and
`inner_product(a, b)` is the inner product in which `A` is symmetric.
"""
function conjugate_gradient!(x, apply_A!, b, inner_product; reltol, maxiters)
    x .= 0
    r = copy(b)
    p = copy(r)
    Ap = similar(r)
    rr = inner_product(r, r)
    tolerance = reltol * sqrt(rr)

    for iter in 1:maxiters
        if sqrt(rr) <= tolerance
            return x
        end
        apply_A!(Ap, p)
        alpha = rr / inner_product(p, Ap)
        @. x = x + alpha * p
        @. r = r - alpha * Ap
        rr_new = inner_product(r, r)
        beta = rr_new / rr
        @. p = r + beta * p
        rr = rr_new
    end

    if sqrt(rr) > tolerance
        error("the conjugate gradient method did not converge in $maxiters iterations")
    end
    return x
end
