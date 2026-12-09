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

Add `factor * A * u` to `r`, where `A` is the stiffness matrix, i.e., add
`factor * ∫ uₕ' ψᵢ' dx` to `r[i]` for every node `i`.
"""
function add_stiffness_term!(r, u, factor, mesh::Mesh1D, basis, local_cache)
    (; element_nodes) = mesh
    (; stiffness_matrix) = basis
    (; u_local, r_local) = local_cache
    for element in eachelement(mesh)
        h = element_length(mesh, element)

        # Gather
        for j in eachnode(basis)
            u_local[j] = u[element_nodes[j, element]]
        end

        # Element stiffness matrix A⁽ᵏ⁾ = stiffness_matrix / h
        for l in eachnode(basis)
            r_local[l] = 0
            for j in eachnode(basis)
                r_local[l] += stiffness_matrix[l, j] * u_local[j]
            end
            r_local[l] *= factor / h
        end

        # Scatter-add: neighboring elements add to their shared node
        for l in eachnode(basis)
            r[element_nodes[l, element]] += r_local[l]
        end
    end
    return r
end

"""
    add_load_term!(b, f, mesh, basis, local_cache)

Add the load vector of the source `f` to `b`. `f` is replaced by its piecewise linear
interpolant, so that the element load vector is `h * mass_matrix * f.(x⁽ᵏ⁾)`.
"""
function add_load_term!(b, f, mesh::Mesh1D, basis, local_cache)
    (; coordinates, element_nodes) = mesh
    (; mass_matrix) = basis
    (; u_local, r_local) = local_cache
    for element in eachelement(mesh)
        h = element_length(mesh, element)

        for j in eachnode(basis)
            u_local[j] = f(coordinates[element_nodes[j, element]])
        end

        for l in eachnode(basis)
            r_local[l] = 0
            for j in eachnode(basis)
                r_local[l] += mass_matrix[l, j] * u_local[j]
            end
            r_local[l] *= h
        end

        for l in eachnode(basis)
            b[element_nodes[l, element]] += r_local[l]
        end
    end
    return b
end
