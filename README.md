# ParticleTransport.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://henry2004y.github.io/ParticleTransport.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://henry2004y.github.io/ParticleTransport.jl/dev/)
[![CI](https://github.com/henry2004y/ParticleTransport.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/henry2004y/ParticleTransport.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/henry2004y/ParticleTransport.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/henry2004y/ParticleTransport.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)

Stochastic differential equation (SDE) solver for energetic particle transport and acceleration in magnetized plasmas, inspired by [`xiaocanli/stochastic-parker`](https://github.com/xiaocanli/stochastic-parker) (GPAT) and designed to complement [`TestParticle.jl`](https://github.com/JuliaSpacePhysics/TestParticle.jl) within the SciML (`StochasticDiffEq.jl`) ecosystem.

## Installation

```julia
using Pkg
Pkg.add("ParticleTransport")
```

## Features

- **Parker & Focused Transport (Cartesian & Spherical)**: Forward-in-time Itô SDEs in 1D/2D/3D Cartesian `(x, y, z, ln p[, μ])` or Spherical `(r, θ, φ, ln p[, μ])` coordinates, including anisotropic spatial diffusion ($\kappa_\parallel, \kappa_\perp$), pitch-angle diffusion ($D_{\mu\mu}$), magnetic focusing/mirroring, plasma convection ($\mathbf{u}$), adiabatic/compressional acceleration, momentum diffusion ($D_{pp}$), guiding-center magnetic drifts ($\mathbf{v}_d$), 2D out-of-plane tracking, and selective acceleration-region masking.
- **Physics-Based Diffusion Models**: Built-in `QLTDiffusion` (Giacalone & Jokipii 1999), `NLGCDiffusion` (Matthaeus et al. 2003), `AlfvenWaveMomentumDiffusion` (Skilling 1975), `FlowShearMomentumDiffusion` (Earl et al. 1988), and `QLTPitchAngleDiffusion`, plus power-law and custom callable models.
- **Analytical & Numerical MHD Fields**: Define $\mathbf{u}(\mathbf{x}, t)$ and $\mathbf{B}(\mathbf{x}, t)$ via analytical functions or gridded arrays interpolated with `FastInterpolations.jl`, with automatic spatial derivatives via `ForwardDiff.jl` / interpolator gradients.
- **Native SciML Integration**: Build standard `SciMLBase.SDEProblem` and `EnsembleProblem` objects solved directly with `StochasticDiffEq.jl` (`EM`, `SRIW1`, `EnsembleThreads`, etc.).
- **Injection, Boundary Conditions & Particle Splitting**: Initial/continuous injection samplers (delta, Maxwellian, power-law, box, and field-conditioned rejection sampling), composable callbacks (`TerminateOutside`, `PeriodicBoundary`, `ReflectingBoundary`, `MomentumBounds`, `PitchAngleBounds`), and generational particle splitting with configurable `pmin_split`.
- **Diagnostics**: Weighted energy/momentum spectra $f(p, t)$, 1D/2D/3D local phase-space distributions (`LocalDistribution`), per-face escaped-particle spectra (`escaped_spectra`), and $O(1)$-memory streaming `EnsembleProblem` reductions (including multi-snapshot `saveat`).

## Quick Example

```julia
using ParticleTransport, StochasticDiffEq, StaticArrays

# 1D diffusive shock profile u(x) = 1.5 - 0.5 * tanh(x / L)
u(x) = SA[1.5 - 0.5 * tanh(x[1] / 0.1), 0.0, 0.0]
B(x) = SA[1.0, 0.0, 0.0]

param = prepare(; u, B, kappa = ConstantDiffusion(0.1, 0.0), dims = 1)
u0 = SA[0.0, 0.0, 0.0, log(1.0)]
prob = TransportProblem(u0, (0.0, 10.0), param)
sol = solve(prob, EM(); dt = 1.0e-3)
```

See the [documentation](https://henry2004y.github.io/ParticleTransport.jl/stable/) for derivations, analytical benchmarks, `TestParticle.jl` comparisons, and the full API reference.
