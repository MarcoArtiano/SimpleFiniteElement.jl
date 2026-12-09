# SimpleFiniteElement.jl

A small finite element code in Julia for the course "Numerical Methods for Partial
Differential Equations". It solves the Poisson equation in 1D with linear Lagrange
elements and applies all operators element by element.

## Getting started

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/poisson_1d.jl
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Documentation

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```
Then open `docs/build/index.html`.
