# The operators only use the nodal values of each element: no element reads or writes
# the values of another element. `direct_stiffness_summation!` adds the contributions of
# neighboring elements at their shared nodes afterwards.

"""
    calc_stiffness_term!(du, u, factor, mesh, basis)

Add `factor * K⁽ᵉ⁾ * u⁽ᵉ⁾`, i.e., `factor * ∫ u' v' dx`, to `du⁽ᵉ⁾` for every element `e`,
where the element stiffness matrix is `K⁽ᵉ⁾ = stiffness_matrix / dx`. The `factor` is the
coefficient of the term, e.g., `-1` in `rhs!`, which computes `b - K u`.
"""
function calc_stiffness_term!(du, u, factor, mesh::CartesianMesh1D, basis)
    calc_element_term!(du, u, basis.stiffness_matrix, factor / mesh.dx, mesh, basis)
    return nothing
end

"""
    calc_mass_term!(du, u, factor, mesh, basis)

Add `factor * M⁽ᵉ⁾ * u⁽ᵉ⁾`, i.e., `factor * ∫ u v dx`, to `du⁽ᵉ⁾` for every element `e`,
where the element mass matrix is `M⁽ᵉ⁾ = dx * mass_matrix`. The `factor` is the
coefficient of the term.
"""
function calc_mass_term!(du, u, factor, mesh::CartesianMesh1D, basis)
    calc_element_term!(du, u, basis.mass_matrix, factor * mesh.dx, mesh, basis)
    return nothing
end

"""
    calc_source_term!(du, source_terms, mesh, basis)

Add the source term `M⁽ᵉ⁾ * f⁽ᵉ⁾`, i.e., `∫ f v dx`, to `du⁽ᵉ⁾` for every element `e`,
where `f⁽ᵉ⁾` are the values of `source_terms(x)` at the nodes of the element.
"""
function calc_source_term!(du, source_terms, mesh::CartesianMesh1D, basis)
    @boundscheck check_nodal_values(du, mesh, nnodes(basis))
    (; coordinates, dx) = mesh
    @inbounds for element in eachelement(mesh), j in eachnode(basis)
        f_j = source_terms(coordinates[element] + dx * basis.nodes[j])
        for i in eachnode(basis)
            du[i, element] += dx * basis.mass_matrix[i, j] * f_j
        end
    end
    return nothing
end

function calc_element_term!(du, u, local_matrix, factor, mesh::CartesianMesh1D, basis)
    @boundscheck begin
        check_nodal_values(du, mesh, nnodes(basis))
        check_nodal_values(u, mesh, nnodes(basis))
    end
    calc_element_term!(du, u, local_matrix, factor, mesh, Val(nnodes(basis)))
    return nothing
end

function calc_element_term!(du, u, local_matrix, factor, mesh::CartesianMesh1D,
                            ::Val{N}) where {N}
    matrix = matrix_tuple(local_matrix, Val(N))
    @inbounds for element in eachelement(mesh), j in 1:N
        u_j = u[j, element]
        for i in 1:N
            du[i, element] += factor * matrix[i + (j - 1) * N] * u_j
        end
    end
    return nothing
end

# The entries of the `N × N` matrix `local_matrix`, column by column. Unlike the
# matrix, the tuple cannot change when the element loops write to `du`, so its entries
# are read only once.
@inline function matrix_tuple(local_matrix, ::Val{N}) where {N}
    return ntuple(k -> @inbounds(local_matrix[k]), Val(N * N))
end
