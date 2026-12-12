# Every term of the Q1 element matrices has the form `Σₖₗ A[i, k] * B[j, l] * u[k, l]`,
# with a 1D reference matrix `A` along x (index `i`) and `B` along y (index `j`).

"""
    calc_stiffness_term!(du, u, factor, mesh::CartesianMesh2D, basis)

Add `factor * K⁽ᵉ⁾ * u⁽ᵉ⁾`, i.e., `factor * ∫ ∇u ⋅ ∇v dx dy`, to `du⁽ᵉ⁾` for every
element `e`, where the element stiffness matrix is
`(K⁽ᵉ⁾ u)ᵢⱼ = Σₖₗ ((dy / dx) * K̂ᵢₖ * M̂ⱼₗ + (dx / dy) * M̂ᵢₖ * K̂ⱼₗ) * uₖₗ` with
`K̂ = stiffness_matrix` and `M̂ = mass_matrix`.
"""
function calc_stiffness_term!(du, u, factor, mesh::CartesianMesh2D, basis)
    (; dx, dy) = mesh
    (; mass_matrix, stiffness_matrix) = basis
    calc_tensor_product_term!(du, u, stiffness_matrix, mass_matrix, factor * dy / dx,
                              mesh, basis)
    calc_tensor_product_term!(du, u, mass_matrix, stiffness_matrix, factor * dx / dy,
                              mesh, basis)
    return nothing
end

"""
    calc_mass_term!(du, u, factor, mesh::CartesianMesh2D, basis)

Add `factor * M⁽ᵉ⁾ * u⁽ᵉ⁾`, i.e., `factor * ∫ u v dx dy`, to `du⁽ᵉ⁾` for every element
`e`, where the element mass matrix is `(M⁽ᵉ⁾ u)ᵢⱼ = dx * dy * Σₖₗ M̂ᵢₖ * M̂ⱼₗ * uₖₗ` with
`M̂ = mass_matrix`.
"""
function calc_mass_term!(du, u, factor, mesh::CartesianMesh2D, basis)
    (; dx, dy) = mesh
    (; mass_matrix) = basis
    calc_tensor_product_term!(du, u, mass_matrix, mass_matrix, factor * dx * dy, mesh,
                              basis)
    return nothing
end

"""
    calc_source_term!(du, source_terms, mesh::CartesianMesh2D, basis)

Add the source term `M⁽ᵉ⁾ * f⁽ᵉ⁾`, i.e., `∫ f v dx dy`, to `du⁽ᵉ⁾` for every element
`e`, where `f⁽ᵉ⁾` are the values of `source_terms(x, y)` at the nodes of the element.
"""
function calc_source_term!(du, source_terms, mesh::CartesianMesh2D, basis)
    @boundscheck check_nodal_values(du, mesh, nnodes(basis))
    (; coordinates_x, coordinates_y, dx, dy) = mesh
    (; mass_matrix, nodes) = basis
    @inbounds for ey in 1:nelements_y(mesh), ex in 1:nelements_x(mesh)
        element = element_index(ex, ey, mesh)
        for l in eachnode(basis), k in eachnode(basis)
            f_kl = source_terms(coordinates_x[ex] + dx * nodes[k],
                                coordinates_y[ey] + dy * nodes[l])
            for j in eachnode(basis), i in eachnode(basis)
                du[i, j, element] += dx * dy * mass_matrix[i, k] * mass_matrix[j, l] *
                                     f_kl
            end
        end
    end
    return nothing
end

# Add `factor * Σₖₗ matrix_x[i, k] * matrix_y[j, l] * u[k, l, e]` to `du[i, j, e]` for
# every element `e`
function calc_tensor_product_term!(du, u, matrix_x, matrix_y, factor,
                                   mesh::CartesianMesh2D, basis)
    @boundscheck begin
        check_nodal_values(du, mesh, nnodes(basis))
        check_nodal_values(u, mesh, nnodes(basis))
    end
    calc_tensor_product_term!(du, u, matrix_x, matrix_y, factor, mesh,
                              Val(nnodes(basis)))
    return nothing
end

function calc_tensor_product_term!(du, u, matrix_x, matrix_y, factor,
                                   mesh::CartesianMesh2D, ::Val{N}) where {N}
    tuple_x = matrix_tuple(matrix_x, Val(N))
    tuple_y = matrix_tuple(matrix_y, Val(N))
    @inbounds for element in eachelement(mesh)
        for l in 1:N, k in 1:N
            u_kl = u[k, l, element]
            for j in 1:N, i in 1:N
                du[i, j, element] += factor * tuple_x[i + (k - 1) * N] *
                                     tuple_y[j + (l - 1) * N] * u_kl
            end
        end
    end
    return nothing
end
