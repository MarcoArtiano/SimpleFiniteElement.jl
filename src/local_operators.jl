# All operators are applied element by element: gather the values of the nodes of an
# element, apply the element matrix, and add the result to the nodes of the element.
# No global matrix is assembled.

# Buffers for the values of the nodes of one element, reused for all elements
function create_local_cache(basis::LagrangeBasis{RealT}) where {RealT}
    u_local = FixedSizeArrayDims{RealT}(undef, (Val(nnodes(basis)),))
    r_local = FixedSizeArrayDims{RealT}(undef, (Val(nnodes(basis)),))
    return (; u_local, r_local)
end

"""
    add_stiffness_term!(r, u, factor, mesh, basis, local_cache)

Add `factor * A * u` to `r`, where `A` is the stiffness matrix with the element matrices
`stiffness_matrix / dx`.
"""
function add_stiffness_term!(r, u, factor, mesh::CartesianMesh1D, basis, local_cache)
    add_element_term!(r, u, basis.stiffness_matrix, factor / mesh.dx, mesh, basis,
                      local_cache)
    return nothing
end

"""
    add_mass_term!(r, u, factor, mesh, basis, local_cache)

Add `factor * M * u` to `r`, where `M` is the mass matrix with the element matrices
`dx * mass_matrix`.
"""
function add_mass_term!(r, u, factor, mesh::CartesianMesh1D, basis, local_cache)
    add_element_term!(r, u, basis.mass_matrix, factor * mesh.dx, mesh, basis, local_cache)
    return nothing
end

# Add `factor * local_matrix * u⁽ᵏ⁾` of every element `k` to the nodes of the element
function add_element_term!(r, u, local_matrix, factor, mesh::CartesianMesh1D, basis,
                           local_cache)
    (; element_nodes) = mesh
    (; u_local, r_local) = local_cache
    for element in eachelement(mesh)
        # Gather
        for j in eachnode(basis)
            u_local[j] = u[element_nodes[j, element]]
        end

        # Local operator
        for l in eachnode(basis)
            r_local[l] = 0
            for j in eachnode(basis)
                r_local[l] += local_matrix[l, j] * u_local[j]
            end
            r_local[l] *= factor
        end

        # Scatter-add: neighboring elements add to their shared node
        for l in eachnode(basis)
            r[element_nodes[l, element]] += r_local[l]
        end
    end
    return nothing
end
