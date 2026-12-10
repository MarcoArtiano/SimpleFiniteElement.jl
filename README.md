# SimpleFiniteElement.jl

[![Docs-dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://marcoartiano.github.io/SimpleFiniteElement.jl/dev)

A small finite element code in Julia. It solves the Poisson equation in 1D and 2D with linear,
quadratic, and cubic Lagrange elements and applies all operators element by element.

## Getting started

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/poisson_1d.jl
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Documentation

The documentation of the `main` branch is at
https://marcoartiano.github.io/SimpleFiniteElement.jl/dev.
To build it locally, run

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```
Then open `docs/build/index.html`.
