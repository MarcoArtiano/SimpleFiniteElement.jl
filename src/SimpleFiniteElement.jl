module SimpleFiniteElement

using FixedSizeArrays: FixedSizeArrays, FixedSizeArrayDims, FixedSizeVector
using LinearAlgebra: dot

include("meshes/mesh_1d.jl")
include("basis/lagrange_basis.jl")
include("boundary_conditions.jl")
include("local_operators.jl")
include("poisson.jl")

export Mesh1D, nelements, eachelement, nnodes, eachnode, element_length
export LagrangeBasis, EquidistantNodes
export BoundaryConditionDirichlet
export solve_poisson

end # module
