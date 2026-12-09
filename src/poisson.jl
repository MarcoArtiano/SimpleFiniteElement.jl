"""
    solve_poisson(mesh, basis, f; boundary_conditions,
                  reltol = 1.0e-12, maxiters = 10 * length(mesh.coordinates))

Solve `-u'' = f` with the Dirichlet boundary conditions
`boundary_conditions = (x_neg = ..., x_pos = ...)` and return the nodal values
`u[l, element]` of the finite element solution at the coordinates
`node_coordinates(mesh, basis)`. The stiffness matrix is only applied element by
element, inside the conjugate gradient method.
"""
function solve_poisson(mesh::CartesianMesh1D, basis, f; boundary_conditions::NamedTuple,
                       reltol = 1.0e-12, maxiters = 10 * length(mesh.coordinates))
    x = node_coordinates(mesh, basis)

    # u = u_boundary + w: u_boundary carries the boundary values and vanishes at all
    # interior nodes, while w vanishes at the boundary nodes.
    u = zero(x)
    set_boundary_values!(u, mesh, boundary_conditions)

    # Right-hand side b - A u_boundary of the equations of the interior nodes, where the
    # load vector b = M f(x) uses the piecewise linear interpolant of f
    rhs = zero(x)
    add_mass_term!(rhs, f.(x), 1, mesh, basis)
    add_stiffness_term!(rhs, u, -1, mesh, basis)
    direct_stiffness_summation!(rhs, mesh)
    set_boundary_zero!(rhs, mesh)

    # Stiffness matrix restricted to the interior nodes
    function apply_stiffness!(Aw, w)
        Aw .= 0
        add_stiffness_term!(Aw, w, 1, mesh, basis)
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
        @. p = r + (rr_new / rr) * p
        rr = rr_new
    end

    if sqrt(rr) > tolerance
        error("the conjugate gradient method did not converge in $maxiters iterations")
    end
    return x
end
