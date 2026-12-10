"""
    CartesianMesh2D(coordinates_min, coordinates_max; n_elements)

A uniform mesh of the rectangle `[x_min, x_max] × [y_min, y_max]` with
`coordinates_min = (x_min, y_min)`, `coordinates_max = (x_max, y_max)`, and
`n_elements = (nx, ny)` elements of size `dx × dy`. The element with the indices
`(ex, ey)` is `[coordinates_x[ex], coordinates_x[ex + 1]] × [coordinates_y[ey],
coordinates_y[ey + 1]]`, and its number is `element_index(ex, ey, mesh)`.
"""
struct CartesianMesh2D{RealT <: Real, Coordinates <: AbstractVector{RealT}}
    coordinates_x::Coordinates
    coordinates_y::Coordinates
    dx::RealT
    dy::RealT
end

function CartesianMesh2D(coordinates_min, coordinates_max; n_elements)
    x_min, y_min = coordinates_min
    x_max, y_max = coordinates_max
    nx, ny = n_elements
    coordinates_x = FixedSizeVector(range(x_min, x_max; length = nx + 1))
    coordinates_y = FixedSizeVector(range(y_min, y_max; length = ny + 1))
    dx = (x_max - x_min) / nx
    dy = (y_max - y_min) / ny
    return CartesianMesh2D(coordinates_x, coordinates_y, dx, dy)
end

nelements_x(mesh::CartesianMesh2D) = length(mesh.coordinates_x) - 1
nelements_y(mesh::CartesianMesh2D) = length(mesh.coordinates_y) - 1
nelements(mesh::CartesianMesh2D) = nelements_x(mesh) * nelements_y(mesh)
eachelement(mesh::CartesianMesh2D) = Base.OneTo(nelements(mesh))

# The elements are numbered row by row, `ex` first
element_index(ex, ey, mesh::CartesianMesh2D) = ex + (ey - 1) * nelements_x(mesh)
