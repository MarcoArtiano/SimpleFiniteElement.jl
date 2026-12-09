# The operators only use the nodal values of each element: no element reads or writes
# the values of another element. `direct_stiffness_summation!` adds the contributions of
# neighboring elements at their shared nodes afterwards.

"""
    add_stiffness_term!(du, u, factor, mesh, basis)

Add `factor * A⁽ᵏ⁾ * u⁽ᵏ⁾` to `du⁽ᵏ⁾` for every element `k`, where the element
stiffness matrix is `A⁽ᵏ⁾ = stiffness_matrix / dx`.
"""
function add_stiffness_term!(du, u, factor, mesh::CartesianMesh1D, basis)
    add_element_term!(du, u, basis.stiffness_matrix, factor / mesh.dx, mesh, basis)
    return nothing
end

"""
    add_mass_term!(du, u, factor, mesh, basis)

Add `factor * M⁽ᵏ⁾ * u⁽ᵏ⁾` to `du⁽ᵏ⁾` for every element `k`, where the element
mass matrix is `M⁽ᵏ⁾ = dx * mass_matrix`.
"""
function add_mass_term!(du, u, factor, mesh::CartesianMesh1D, basis)
    add_element_term!(du, u, basis.mass_matrix, factor * mesh.dx, mesh, basis)
    return nothing
end

function add_element_term!(du, u, local_matrix, factor, mesh::CartesianMesh1D, basis)
    for element in eachelement(mesh), l in eachnode(basis), j in eachnode(basis)
        du[l, element] += factor * local_matrix[l, j] * u[j, element]
    end
    return nothing
end
