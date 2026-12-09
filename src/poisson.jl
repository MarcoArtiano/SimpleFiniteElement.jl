"""
    solve_poisson(mesh, basis, f; boundary_conditions,
                  reltol = 1.0e-12, maxiters = 10 * nnodes(mesh))

Solve `-u'' = f` with Dirichlet boundary conditions and return the nodal values of the
finite element solution. The stiffness matrix is only applied element by element,
inside the conjugate gradient method.
"""
function solve_poisson(mesh::Mesh1D, basis, f; boundary_conditions,
                       reltol = 1.0e-12, maxiters = 10 * nnodes(mesh))
    boundary_conditions = digest_boundary_conditions(boundary_conditions, mesh)
    local_cache = create_local_cache(basis)
    RealT = eltype(mesh.coordinates)

    # u = u_boundary + w: u_boundary carries the boundary values and vanishes at all
    # interior nodes, while w vanishes at the boundary nodes.
    u = FixedSizeVector{RealT}(undef, nnodes(mesh))
    u .= 0
    set_boundary_values!(u, mesh, boundary_conditions)

    # Right-hand side b - A u_boundary of the equations of the interior nodes
    rhs = FixedSizeVector{RealT}(undef, nnodes(mesh))
    rhs .= 0
    add_load_term!(rhs, f, mesh, basis, local_cache)
    add_stiffness_term!(rhs, u, -1, mesh, basis, local_cache)
    set_boundary_zero!(rhs, mesh)

    # Stiffness matrix restricted to the interior nodes
    function apply_stiffness!(Aw, w)
        Aw .= 0
        add_stiffness_term!(Aw, w, 1, mesh, basis, local_cache)
        set_boundary_zero!(Aw, mesh)
        return Aw
    end

    w = similar(u)
    conjugate_gradient!(w, apply_stiffness!, rhs; reltol, maxiters)
    u .+= w

    return u
end

"""
    conjugate_gradient!(x, apply_A!, b; reltol, maxiters)

Solve `A x = b` for a symmetric positive definite `A` with the conjugate gradient
method, starting from `x = 0`. `apply_A!(y, x)` computes `y = A x`.
"""
function conjugate_gradient!(x, apply_A!, b; reltol, maxiters)
    x .= 0
    r = copy(b)
    p = copy(r)
    Ap = similar(r)
    rr = dot(r, r)
    tolerance = reltol * sqrt(rr)

    for iter in 1:maxiters
        if sqrt(rr) <= tolerance
            return x
        end
        apply_A!(Ap, p)
        alpha = rr / dot(p, Ap)
        @. x = x + alpha * p
        @. r = r - alpha * Ap
        rr_new = dot(r, r)
        @. p = r + (rr_new / rr) * p
        rr = rr_new
    end

    if sqrt(rr) > tolerance
        error("the conjugate gradient method did not converge in $maxiters iterations")
    end
    return x
end
