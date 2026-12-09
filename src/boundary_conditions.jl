"""
    BoundaryConditionDirichlet(boundary_value_function)

The Dirichlet boundary condition `u(x) = boundary_value_function(x)` on a boundary
node with the coordinate `x`. The boundary value does not depend on time.
"""
struct BoundaryConditionDirichlet{F}
    boundary_value_function::F
end

(boundary_condition::BoundaryConditionDirichlet)(x) = boundary_condition.boundary_value_function(x)

# Global indices of the boundary nodes of a 1D mesh
boundary_nodes(mesh::Mesh1D) = (x_neg = first(eachnode(mesh)), x_pos = last(eachnode(mesh)))

# One boundary condition for all boundaries, or a `NamedTuple` with one per boundary
digest_boundary_conditions(boundary_condition, mesh::Mesh1D) = (x_neg = boundary_condition,
                                                                x_pos = boundary_condition)
function digest_boundary_conditions(boundary_conditions::NamedTuple, mesh::Mesh1D)
    return (x_neg = boundary_conditions.x_neg, x_pos = boundary_conditions.x_pos)
end

# Overwrite the boundary entries of `u` by the boundary values
function set_boundary_values!(u, mesh::Mesh1D, boundary_conditions)
    for (boundary, node) in pairs(boundary_nodes(mesh))
        u[node] = boundary_conditions[boundary](mesh.coordinates[node])
    end
    return u
end

# Set the boundary entries of `v` to zero, e.g., for residuals
function set_boundary_zero!(v, mesh::Mesh1D)
    for node in boundary_nodes(mesh)
        v[node] = zero(eltype(v))
    end
    return v
end
