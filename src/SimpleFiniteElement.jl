module SimpleFiniteElement

using FixedSizeArrays: FixedSizeArrays, FixedSizeArrayDims, FixedSizeVector
using LinearAlgebra: dot

include("meshes/cartesian_mesh_1d.jl")
include("basis/lagrange_basis.jl")
include("boundary_conditions.jl")
include("local_operators.jl")
include("poisson.jl")

export CartesianMesh1D, nelements, eachelement, nnodes, eachnode
export LagrangeBasis, EquidistantNodes
export Dirichlet
export solve_poisson

end # module
