"""
    CartesianMesh1D(x_min, x_max; n_elements)

A uniform mesh of the interval `[x_min, x_max]` with `n_elements` elements of length `dx`.
The element `e` is `[coordinates[e], coordinates[e + 1]]`.
"""
struct CartesianMesh1D{RealT <: Real, Coordinates <: AbstractVector{RealT}}
    coordinates::Coordinates
    dx::RealT
end

function CartesianMesh1D(x_min, x_max; n_elements)
    coordinates = FixedSizeVector(range(x_min, x_max; length = n_elements + 1))
    dx = (x_max - x_min) / n_elements
    return CartesianMesh1D(coordinates, dx)
end

nelements(mesh::CartesianMesh1D) = length(mesh.coordinates) - 1
eachelement(mesh::CartesianMesh1D) = Base.OneTo(nelements(mesh))
