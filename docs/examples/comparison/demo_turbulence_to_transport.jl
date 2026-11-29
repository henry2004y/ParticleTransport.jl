# # Multiscale Transport: From `TestParticle.jl` Turbulence to `ParticleTransport.jl`
#
# Full-orbit Lorentz tracing (`TestParticle.jl`) and stochastic transport equations
# (`ParticleTransport.jl`) operate on complementary scales: microscopic orbit solvers
# resolve individual gyro-motions in turbulent electromagnetic fields
# (``\Delta t \ll \Omega_c^{-1}``), whereas the **Focused Transport Equation (FTE)** and
# **Parker's Transport Equation (PTE)** bridge mesoscopic pitch-angle scattering and
# macroscopic diffusive transport over tens of thousands of gyroperiods.
#
# This example demonstrates the complete **bottom-up multiscale workflow**:
#
# 1. **Stage 1 — Microscopic extraction (`TestParticle.jl`)**: Trace full-orbit particle
#    ensembles in divergence-free synthetic **Slab + 2D** MHD turbulence with energy-conserving
#    Boris pushing to measure pitch-angle diffusion ``D_{\mu\mu}(\mu)`` and momentum-dependent
#    spatial diffusion ``(\kappa_\parallel(p), \kappa_\perp(p))``, and compare directly with
#    [`QLTDiffusion`](@ref) and [`NLGCDiffusion`](@ref).
# 2. **Stage 2 — 3-way closure validation**: Feed the extracted coefficients into both
#    [`FocusedTransport`](@ref) ([`QLTPitchAngleDiffusion`](@ref) + ``\kappa_\perp``) and
#    [`ParkerTransport`](@ref) ([`ConstantDiffusion`](@ref)) on an anisotropic beamed pulse.
#    At early times (``t < \tau_{\mathrm{scatt}}``), FTE captures the skewed coherent
#    streaming that Parker misses; at late times (``t \gg \tau_{\mathrm{scatt}}``), all three
#    solvers converge to the same diffusive spreading.
# 3. **Stage 3 — Macroscopic Diffusive Shock Acceleration (DSA)**: Plug the Stage-1 fitted
#    [`PowerLawDiffusion`](@ref) directly into a 1D parallel shock over ``\sim 10^4``
#    gyroperiods — closing the loop with the collisionless parallel shock comparison by
#    recovering both the universal ``f(p) \propto p^{-4}`` spectrum and momentum-dependent
#    upstream precursors ``\exp(u_1 x / \kappa_\parallel(p))``.

import DisplayAs #hide
import TestParticle as TP
import ParticleTransport as PT
using BorisPushers: MultistepBoris4
using StochasticDiffEq: EM
using StaticArrays: SA
using LinearAlgebra: dot
using Random: Random, MersenneTwister
using Statistics: mean, std
using Printf
using CairoMakie
CairoMakie.activate!(; type = "png") #hide

# ## 1. Synthetic Slab + 2D MHD Turbulence
#
# We work in dimensionless gyro-units (``q = m = B_0 = 1``, ``c = \infty``), so the
# gyrofrequency is ``\Omega_0 = 1``, the gyroperiod is ``T_g = 2\pi``, and a particle of
# momentum ``p = v`` has nominal gyroradius ``r_L = p``. The total magnetostatic field
# (``\mathbf{E} = \mathbf{0}``) combines a uniform guide field ``\mathbf{B}_0 = B_0\hat{\mathbf{z}}``
# with divergence-free **Slab** and **2D** fluctuations (Matthaeus et al. 1990; Giacalone
# & Jokipii 1999; Qin et al. 2002):
#
# ```math
# \mathbf{B}(x, y, z)
# = B_0 \hat{\mathbf{z}} + \delta\mathbf{B}_{\mathrm{slab}}(z)
# + \delta\mathbf{B}_{\mathrm{2D}}(x, y),
# ```
#
# where ``\delta\mathbf{B}_{\mathrm{slab}} = (\delta B_x(z), \delta B_y(z), 0)`` has
# Giacalone–Jokipii Kolmogorov power ``P_{\mathrm{slab}}(k_\parallel) \propto
# [1 + (k_\parallel L_c)^\gamma]^{-1}`` and ``\delta\mathbf{B}_{\mathrm{2D}} =
# \nabla \times (A_z(x, y)\hat{\mathbf{z}})`` has Matthaeus et al. (2003) 2D spectrum
# ``S_{\mathrm{2D}}(k_\perp) \propto [1 + (k_\perp L_{\mathrm{2D}})^2]^{-(\gamma + 1)/2}``.
# Both components satisfy ``\nabla \cdot \delta\mathbf{B} = 0`` identically and are wrapped
# as fast periodic 1D (`dir = 3`) and 2D interpolators via `TestParticle.build_interpolator`,
# allowing a long parallel domain ``L_z \gg \lambda_\parallel`` with no periodic-box recurrence.

function generate_slab_turbulence(
        gridz::AbstractRange, Lz::Float64;
        B0::Float64 = 1.0, sigma2_slab::Float64 = 0.1, Lc::Float64 = 2.5,
        gamma::Float64 = 5 / 3, n_modes::Int = 512, seed::Int = 101
    )
    nz = length(gridz) - 1
    dB = zeros(3, nz + 1)
    rng = MersenneTwister(seed)
    k0 = 2π / Lz

    for n in 1:n_modes
        k = n * k0
        amp = inv(sqrt(1.0 + (k * Lc)^gamma))
        ϕx = 2π * rand(rng)
        ϕy = 2π * rand(rng)
        @inbounds for i in 1:nz
            kz = k * gridz[i]
            dB[1, i] += amp * cos(kz + ϕx)
            dB[2, i] += amp * cos(kz + ϕy)
        end
    end

    msq = mean(dB[1, i]^2 + dB[2, i]^2 for i in 1:nz)
    scale = sqrt(sigma2_slab) * B0 / sqrt(msq)
    dB .*= scale
    dB[:, end] .= @view dB[:, 1]
    return dB
end

function generate_2d_turbulence(
        gridx::AbstractRange, gridy::AbstractRange, L_perp::Float64;
        B0::Float64 = 1.0, sigma2_2d::Float64 = 0.15, L_2d::Float64 = 1.5,
        gamma::Float64 = 5 / 3, kmax_idx::Int = 14, seed::Int = 202
    )
    nx, ny = length(gridx) - 1, length(gridy) - 1
    dB = zeros(3, nx + 1, ny + 1)
    rng = MersenneTwister(seed)
    k0 = 2π / L_perp
    exp_amp = -(gamma + 1.0) / 4.0

    cx = Vector{Float64}(undef, nx)
    sx = Vector{Float64}(undef, nx)
    cy = Vector{Float64}(undef, ny)
    sy = Vector{Float64}(undef, ny)

    for nx_i in 0:kmax_idx, ny_i in (-kmax_idx):kmax_idx
        (nx_i == 0 && ny_i <= 0) && continue
        n2 = nx_i^2 + ny_i^2
        n2 > kmax_idx^2 && continue
        kx = nx_i * k0
        ky = ny_i * k0
        kp = hypot(kx, ky)
        amp = (1.0 + (kp * L_2d)^2)^exp_amp
        ex = ky / kp
        ey = -kx / kp
        ϕ = 2π * rand(rng)

        @inbounds for i in 1:nx
            sx[i], cx[i] = sincos(kx * gridx[i] + ϕ)
        end
        @inbounds for j in 1:ny
            sy[j], cy[j] = sincos(ky * gridy[j])
        end
        @inbounds for j in 1:ny, i in 1:nx
            val = amp * (cx[i] * cy[j] - sx[i] * sy[j])
            dB[1, i, j] += val * ex
            dB[2, i, j] += val * ey
        end
    end

    msq = mean(dB[1, i, j]^2 + dB[2, i, j]^2 for i in 1:nx, j in 1:ny)
    scale = sqrt(sigma2_2d) * B0 / sqrt(msq)
    dB .*= scale
    dB[:, end, :] .= @view dB[:, 1, :]
    dB[:, :, end] .= @view dB[:, :, 1]
    return dB
end

const B0 = 1.0
const Tg = 2π
const Lc = 2.5
const L_2d = 1.5
const γ_turb = 5 / 3
const σ2_slab = 0.1
const σ2_2d = 0.15

const Lz = 512.0
const Nz = 4096
const gridz = range(0.0, Lz; length = Nz + 1)

const L_perp = 64.0
const N_perp = 96
const gridx = range(0.0, L_perp; length = N_perp + 1)
const gridy = range(0.0, L_perp; length = N_perp + 1)

B_slab_arr = generate_slab_turbulence(
    gridz, Lz; B0, sigma2_slab = σ2_slab, Lc, gamma = γ_turb
)
B_2d_arr = generate_2d_turbulence(
    gridx, gridy, L_perp; B0, sigma2_2d = σ2_2d, L_2d, gamma = γ_turb
)

B_slab_itp = TP.build_interpolator(B_slab_arr, (gridz,); bc = TP.WrapExtrap(), dir = 3)
B_2d_itp = TP.build_interpolator(B_2d_arr, (gridx, gridy); bc = TP.WrapExtrap())

B_turb = let B0 = B0, B_slab = B_slab_itp, B_2d = B_2d_itp
    x -> SA[0.0, 0.0, B0] + B_slab(x) + B_2d(x)
end

param_tp = TP.prepare(; B = B_turb, q = 1.0, m = 1.0)

@printf(
    "Slab+2D turbulence: σ²_slab = %.2f (Lc = %.1f), σ²_2D = %.2f (L_2D = %.1f), δB_rms/B₀ = %.3f\n",
    σ2_slab, Lc, σ2_2d, L_2d, sqrt(σ2_slab + σ2_2d),
)

# ## [2. Stage 1: Extracting ``D_{\mu\mu}(\mu)``, ``\kappa_\parallel(p)``, and ``\kappa_\perp(p)`` with `TestParticle.jl`](@id stage-1-extracting-transport)
#
# ### 2.1 Reference Ensemble: Einstein Diffusion Slopes & Pitch-Angle Diffusion
#
# At the reference momentum ``p_0 = 1.0`` (``r_L / L_c = 0.40``), we trace an isotropic
# ensemble of ``N = 512`` particles for ``T = 120\,T_g`` using `MultistepBoris4(; n = 2)`.
# Computing displacements from guiding-center positions (`TP.get_gc`) eliminates the
# early-time gyration offset ``r_L^2`` in the perpendicular variance.
#
# Because the cumulative ratio ``\langle \Delta R_z^2(t) \rangle / (2 t)`` converges only
# algebraically as ``1 - \tau_{\mathrm{scatt}} / t``, we extract the asymptotic
# diffusion coefficients from the **Einstein linear-regression slopes** over the diffusive
# window ``t \in [0.45\,T, T]``, which converge exponentially as ``1 - e^{-t/\tau_{\mathrm{scatt}}}``:
#
# ```math
# \kappa_\parallel = \frac{1}{2}\frac{d\langle \Delta R_z^2 \rangle}{dt},
# \qquad
# \kappa_\perp = \frac{1}{4}\frac{d\langle \Delta R_x^2 + \Delta R_y^2 \rangle}{dt}.
# ```

function make_iso_injection(L_perp::Float64, Lz::Float64, v0::Float64)
    function prob_func(prob, ctx)
        r = rand(ctx.rng, 5)
        x = L_perp * r[1]
        y = L_perp * r[2]
        z = Lz * r[3]
        μ0 = 2.0 * r[4] - 1.0
        ϕ0 = 2π * r[5]
        s = sqrt(max(0.0, 1.0 - μ0^2))
        sϕ, cϕ = sincos(ϕ0)
        u0 = SA[x, y, z, v0 * s * cϕ, v0 * s * sϕ, v0 * μ0]
        return TP.remake(prob; u0)
    end
    return prob_func
end

function measure_diffusion(sols, param_tp; frac_start::Float64 = 0.45)
    ts = sols.u[1].t
    nt = length(ts)
    msd_para = zeros(nt)
    msd_perp = zeros(nt)
    for sol in sols.u
        gc0 = TP.get_gc(sol.u[1], param_tp)
        @inbounds for k in 1:nt
            gc = TP.get_gc(sol.u[k], param_tp)
            dx = gc[1] - gc0[1]
            dy = gc[2] - gc0[2]
            dz = gc[3] - gc0[3]
            msd_para[k] += dz * dz
            msd_perp[k] += dx * dx + dy * dy
        end
    end
    n_traj = length(sols.u)
    msd_para ./= n_traj
    msd_perp ./= n_traj

    kpara_t = zeros(nt)
    kperp_t = zeros(nt)
    @inbounds for k in 2:nt
        kpara_t[k] = msd_para[k] / (2.0 * ts[k])
        kperp_t[k] = msd_perp[k] / (4.0 * ts[k])
    end

    idx = findall(t -> t >= frac_start * ts[end], ts)
    tw = ts[idx]
    tm = mean(tw)
    denom = sum((tw .- tm) .^ 2)
    kpara_slope = 0.5 * sum((tw .- tm) .* (msd_para[idx] .- mean(msd_para[idx]))) / denom
    kperp_slope = 0.25 * sum((tw .- tm) .* (msd_perp[idx] .- mean(msd_perp[idx]))) / denom
    return (; ts, kpara_t, kperp_t, kpara = kpara_slope, kperp = kperp_slope)
end

const p0_ref = 1.0
const dt_tp = Tg / 20
const T_ref = 120.0 * Tg
const saveat_ref = 0.5 * Tg

stateinit_tp = SA[0.0, 0.0, 0.0, 0.0, 0.0, p0_ref]
prob_ref = TP.TraceProblem(
    stateinit_tp, (0.0, T_ref), param_tp;
    prob_func = make_iso_injection(L_perp, Lz, p0_ref),
)

alg_tp = MultistepBoris4(; n = 2)
sols_ref = TP.solve(
    prob_ref, alg_tp, TP.EnsembleThreads();
    dt = dt_tp, saveat = saveat_ref, trajectories = 512, seed = 2026,
)

diff_ref = measure_diffusion(sols_ref, param_tp)
kpara_ref = diff_ref.kpara
kperp_ref = diff_ref.kperp
τ_scatt_ref = 3.0 * kpara_ref / p0_ref^2

# From the exact same saved trajectories, we extract the effective mean-field pitch-angle
# diffusion coefficient ``D_{\mu\mu}(\mu)`` for ``\mu(t) = v_z(t) / v_0`` — the exact
# streaming coordinate ``dz/dt = v\mu`` evolved by [`FocusedTransport`](@ref) in the mean
# field ``\mathbf{B}_0 = B_0\hat{\mathbf{z}}``. Evaluating the central conditional variance
# over an integer gyroperiod lag ``\Delta t = 2\,T_g`` cancels reversible gyrophase
# oscillations around tilted local field lines while remaining short compared to
# ``\tau_{\mathrm{scatt}}``:
#
# ```math
# D_{\mu\mu}(\mu_j)
# = \frac{\operatorname{Var}(\mu(t + \Delta t) - \mu(t) \mid \mu(t) \in \text{bin}_j)}{2\,\Delta t}.
# ```
#
# Subtracting the conditional mean removes the ``O(\Delta t)`` Itô drift bias
# ``(D_{\mu\mu}'(\mu)\,\Delta t)^2``. We then perform a closed-form 2-parameter linear
# least-squares fit in the [`QLTPitchAngleDiffusion`](@ref) basis
# ``D_{\mu\mu}(\mu) = D_0 (1 - \mu^2)(|\mu|^{\gamma - 1} + h_0)``, where the finite floor
# ``h_0 > 0`` captures nonlinear resonance broadening and mirroring across ``\mu = 0``.

function extract_dmu(
        sols, v0::Float64;
        lag_steps::Int = 4, nbins::Int = 16, mu_max::Float64 = 0.88
    )
    ts = sols.u[1].t
    dt_lag = ts[1 + lag_steps] - ts[1]
    nt = length(ts)

    edges = range(-mu_max, mu_max; length = nbins + 1)
    centers = collect(0.5 .* (edges[1:(end - 1)] .+ edges[2:end]))
    inv_w = nbins / (2.0 * mu_max)

    sum_d = zeros(nbins)
    sum_d2 = zeros(nbins)
    counts = zeros(Int, nbins)
    mus_buf = Vector{Float64}(undef, nt)

    for sol in sols.u
        @inbounds for k in 1:nt
            mus_buf[k] = sol.u[k][6] / v0
        end
        @inbounds for k in 1:(nt - lag_steps)
            m0 = mus_buf[k]
            (-mu_max <= m0 < mu_max) || continue
            idx = clamp(floor(Int, (m0 + mu_max) * inv_w) + 1, 1, nbins)
            dm = mus_buf[k + lag_steps] - m0
            sum_d[idx] += dm
            sum_d2[idx] += dm * dm
            counts[idx] += 1
        end
    end

    dmu_vals = zeros(nbins)
    for j in 1:nbins
        n = counts[j]
        if n > 1
            m1 = sum_d[j] / n
            v_bin = max((sum_d2[j] - n * m1 * m1) / (n - 1), 0.0)
            dmu_vals[j] = v_bin / (2.0 * dt_lag)
        end
    end
    return centers, dmu_vals, counts
end

function fit_qlt_dmu(mu_c::Vector{Float64}, dmu_v::Vector{Float64}, gamma::Float64)
    φ1 = [(1.0 - m^2) * abs(m)^(gamma - 1.0) for m in mu_c]
    φ2 = [1.0 - m^2 for m in mu_c]
    A = hcat(φ1, φ2)
    c = A \ dmu_v
    if c[1] <= 0.0
        c2 = max(dot(φ2, dmu_v) / dot(φ2, φ2), 1.0e-6)
        return (D0 = c2, h0 = 0.0, isotropic = true)
    elseif c[2] < 0.0
        c1 = max(dot(φ1, dmu_v) / dot(φ1, φ1), 1.0e-6)
        return (D0 = c1, h0 = 0.0, isotropic = false)
    end
    return (D0 = c[1], h0 = c[2] / c[1], isotropic = false)
end

function hasselmann_wibberenz_kpara(dmu_model, v0::Float64, p0::Float64; nquad::Int = 400)
    B_unit = SA[0.0, 0.0, 1.0]
    x_zero = SA[0.0, 0.0, 0.0]
    dmu_step = 2.0 / nquad
    integral = 0.0
    for i in 1:nquad
        mu = -1.0 + (i - 0.5) * dmu_step
        _, σ_mu = PT.pitch_angle_diffusion_terms(dmu_model, B_unit, x_zero, p0, mu, 0.0)
        D_val = 0.5 * σ_mu * σ_mu
        integral += ((1.0 - mu^2)^2 / D_val) * dmu_step
    end
    return (v0 * v0 / 8.0) * integral
end

mu_centers, dmu_measured, dmu_counts = extract_dmu(sols_ref, p0_ref; lag_steps = 4)
fit_res = fit_qlt_dmu(mu_centers, dmu_measured, γ_turb)
dmu_fit = if fit_res.isotropic
    PT.ConstantPitchAngleDiffusion(fit_res.D0)
else
    PT.QLTPitchAngleDiffusion(;
        D0 = fit_res.D0, p0 = p0_ref, gamma = γ_turb, h0 = fit_res.h0,
    )
end

kpara_hw = hasselmann_wibberenz_kpara(dmu_fit, p0_ref, p0_ref)

## Analytical QLT + NLGC models in ParticleTransport.jl with the exact turbulence parameters
qlt_model = PT.QLTDiffusion(;
    sigma2 = σ2_slab, Lc = Lc, gamma = γ_turb, q = 1.0, m = 1.0, c = Inf,
)
nlgc_model = PT.NLGCDiffusion(;
    kappa_para = qlt_model, sigma2_2d = σ2_2d, L_2d = L_2d,
    gamma = γ_turb, m = 1.0, c = Inf,
)
kpara_qlt_ref, kperp_nlgc_ref = PT.diffusion_coefficients(
    nlgc_model, SA[0.0, 0.0, B0], SA[0.0, 0.0, 0.0], p0_ref, 0.0
)

@printf "Reference p₀ = %.1f (τ_scatt ≈ %.1f Tg):\n" p0_ref (τ_scatt_ref / Tg)
@printf(
    "  TestParticle.jl slope:  κ∥ = %.2f,  κ⊥ = %.3f  (η = %.4f)\n",
    kpara_ref, kperp_ref, kperp_ref / kpara_ref,
)
@printf(
    "  Fitted D_μμ(μ):         D₀ = %.4f,  h₀ = %.2f  -> HW κ∥ = %.2f (HW/TP = %.2f)\n",
    fit_res.D0, fit_res.h0, kpara_hw, kpara_hw / kpara_ref,
)
@printf(
    "  Analytical QLT / NLGC:  κ∥ = %.2f,  κ⊥ = %.3f\n",
    kpara_qlt_ref, kperp_nlgc_ref,
)

# Notice the two key physical insights from Stage 1:
#
# - The Hasselmann–Wibberenz integral of the fitted mean-field ``D_{\mu\mu}(\mu)`` agrees
#   closely with the directly measured spatial Einstein slope ``\kappa_\parallel``, confirming
#   internal Fokker–Planck closure.
# - Compared with infinitesimal-amplitude pure-slab QLT, finite-amplitude Slab+2D turbulence
#   (``\delta B_{\mathrm{rms}}/B_0 = 0.5``) fills the ``\mu = 0`` resonance gap (``h_0 > 0``)
#   and introduces nonlinear mirroring and field-line inclination, reducing ``\kappa_\parallel``
#   below the QLT upper bound — illustrating why direct kinetic calibration with
#   `TestParticle.jl` is valuable in moderate-to-strong turbulence.

# ### 2.2 Momentum Scan & Fitting `PowerLawDiffusion`
#
# To parameterize momentum-dependent transport for macroscopic acceleration, we sweep
# ``p \in [0.75, 1.25, 2.0, 3.5, 5.5]`` (spanning ``r_L / L_c \in [0.30, 2.20]``), measure
# each diffusive Einstein slope, and fit ``\kappa_\parallel(p) = \kappa_0 (p / p_0)^\alpha``
# along with the mean anisotropy ratio ``\eta = \langle \kappa_\perp / \kappa_\parallel \rangle``.

ps_scan = [0.75, 1.25, 2.0, 3.5, 5.5]
kpara_scan = Vector{Float64}(undef, length(ps_scan))
kperp_scan = Vector{Float64}(undef, length(ps_scan))

for (j, p_val) in enumerate(ps_scan)
    T_scan = 100.0 * Tg
    prob_s = TP.TraceProblem(
        SA[0.0, 0.0, 0.0, 0.0, 0.0, p_val], (0.0, T_scan), param_tp;
        prob_func = make_iso_injection(L_perp, Lz, p_val),
    )
    sols_s = TP.solve(
        prob_s, alg_tp, TP.EnsembleThreads();
        dt = dt_tp, saveat = 1.0 * Tg, trajectories = 320, seed = 2100 + j,
    )
    d_s = measure_diffusion(sols_s, param_tp)
    kpara_scan[j] = d_s.kpara
    kperp_scan[j] = d_s.kperp
end

## Log-log linear regression for κ∥(p) = κ₀ (p / p₀)^α
lp = log.(ps_scan ./ p0_ref)
lk = log.(kpara_scan)
lp_m, lk_m = mean(lp), mean(lk)
alpha_fit = sum((lp .- lp_m) .* (lk .- lk_m)) / sum((lp .- lp_m) .^ 2)
kappa0_fit = exp(lk_m - alpha_fit * lp_m)
eta_fit = mean(kperp_scan ./ kpara_scan)

kappa_pow = PT.PowerLawDiffusion(;
    kappa0 = kappa0_fit, p0 = p0_ref, alpha = alpha_fit, eta = eta_fit,
)

@printf(
    "Fitted PowerLawDiffusion: κ₀ = %.2f, α = %.2f (QLT resonant = 1.33), η = %.4f\n",
    kappa0_fit, alpha_fit, eta_fit,
)

# ### Stage 1 Visualization

C_slab = γ_turb * sin(π / γ_turb) / π
dmu_qlt_analytic(mu) =
    (π / 4.0) * (Lc / p0_ref) * C_slab * σ2_slab * (1.0 - mu^2) /
    (abs(mu) * (1.0 + (Lc / (p0_ref * abs(mu)))^γ_turb))

fig1 = Figure(; size = (1380, 440), fontsize = 14)

ax11 = Axis(
    fig1[1, 1];
    title = "Running Diffusion at p₀ = 1.0",
    xlabel = "Time t / T_g",
    ylabel = "Diffusion coefficient κ(t)",
    yscale = log10,
)
vspan!(ax11, 0.45 * T_ref / Tg, T_ref / Tg; color = (:gray80, 0.35), label = "Fit window")
lines!(
    ax11, diff_ref.ts[2:end] ./ Tg, diff_ref.kpara_t[2:end];
    color = :royalblue, linewidth = 2.4, label = "TP ⟨Δz²⟩/2t",
)
hlines!(
    ax11, [kpara_ref];
    color = :royalblue, linestyle = :dot, linewidth = 2.0, label = "TP slope κ∥",
)
lines!(
    ax11, diff_ref.ts[2:end] ./ Tg, diff_ref.kperp_t[2:end];
    color = :crimson, linewidth = 2.4, label = "TP ⟨Δr⊥²⟩/4t",
)
hlines!(
    ax11, [kperp_ref];
    color = :crimson, linestyle = :dot, linewidth = 2.0, label = "TP slope κ⊥",
)
hlines!(
    ax11, [kpara_qlt_ref];
    color = :gray35, linestyle = :dash, linewidth = 1.5, label = "QLT κ∥",
)
hlines!(
    ax11, [kperp_nlgc_ref];
    color = :gray55, linestyle = :dashdot, linewidth = 1.5, label = "NLGC κ⊥",
)
axislegend(ax11; position = :rc, nbanks = 2, framevisible = false, labelsize = 12)

ax12 = Axis(
    fig1[1, 2];
    title = "Pitch-Angle Diffusion D_μμ(μ)",
    xlabel = "Pitch-angle cosine μ = v_z / v",
    ylabel = "D_μμ(μ)",
    limits = (nothing, (0.0, 0.0135)),
)
scatter!(
    ax12, mu_centers, dmu_measured;
    color = :royalblue, markersize = 9, label = "TestParticle.jl",
)
mu_fine = range(-0.98, 0.98; length = 200)
dmu_fit_vals = [
    0.5 * PT.pitch_angle_diffusion_terms(
        dmu_fit, SA[0.0, 0.0, B0], SA[0.0, 0.0, 0.0], p0_ref, m, 0.0
    )[2]^2 for m in mu_fine
]
lines!(
    ax12, mu_fine, dmu_fit_vals;
    color = :crimson, linewidth = 2.4,
    label = @sprintf("QLT fit (h₀ = %.2f)", fit_res.h0),
)
lines!(
    ax12, mu_fine, [dmu_qlt_analytic(max(abs(m), 0.02)) for m in mu_fine];
    color = :black, linestyle = :dash, linewidth = 1.8, label = "Pure QLT (h₀ = 0)",
)
axislegend(ax12; position = :ct, framevisible = false)

ax13 = Axis(
    fig1[1, 3];
    title = "Momentum Scaling: TestParticle vs. Theory",
    xlabel = "Momentum p",
    ylabel = "Diffusion coefficient κ(p)",
    xscale = log10,
    yscale = log10,
    xticks = ([1.0, 2.0, 4.0], ["1", "2", "4"]),
)
p_line = 10.0 .^ range(log10(0.65), log10(6.5); length = 80)
kp_qlt_line = [
    PT.diffusion_coefficients(
        nlgc_model, SA[0.0, 0.0, B0], SA[0.0, 0.0, 0.0], p, 0.0
    )[1] for p in p_line
]
kr_nlgc_line = [
    PT.diffusion_coefficients(
        nlgc_model, SA[0.0, 0.0, B0], SA[0.0, 0.0, 0.0], p, 0.0
    )[2] for p in p_line
]
kp_pow_line = [
    PT.diffusion_coefficients(
        kappa_pow, SA[0.0, 0.0, B0], SA[0.0, 0.0, 0.0], p, 0.0
    )[1] for p in p_line
]
scatter!(ax13, ps_scan, kpara_scan; color = :royalblue, markersize = 9, label = "TP κ∥")
lines!(
    ax13, p_line, kp_pow_line;
    color = :royalblue, linewidth = 2.2,
    label = @sprintf("Fit κ∥ ∝ p^%.2f", alpha_fit),
)
lines!(
    ax13, p_line, kp_qlt_line;
    color = :royalblue, linestyle = :dash, linewidth = 1.6, label = "QLT κ∥",
)
scatter!(ax13, ps_scan, kperp_scan; color = :crimson, markersize = 9, label = "TP κ⊥")
lines!(
    ax13, p_line, kr_nlgc_line;
    color = :crimson, linestyle = :dash, linewidth = 1.6, label = "NLGC κ⊥",
)
axislegend(ax13; position = :lt, nbanks = 2, framevisible = false, labelsize = 12)

fig1 = DisplayAs.PNG(fig1) #hide

# ## 3. Stage 2: 3-Way Closure Validation (`TestParticle.jl` vs. `FocusedTransport` vs. `ParkerTransport`)
#
# To verify how faithfully the extracted transport coefficients reproduce the underlying
# kinetic trajectories, we launch a **localized, anisotropic beam** at
# ``\Delta\mathbf{x} = \mathbf{0}`` with ``p_0 = 1.0`` and mean-field pitch-angle cosine
# ``\mu_0 = v_z(0) / v_0 = 0.85`` across all three solvers:
#
# 1. **Microscopic (`TestParticle.jl`)**: Full-orbit Boris tracing in the Slab+2D turbulence
#    (``\Delta t = T_g / 20``).
# 2. **Mesoscopic ([`FocusedTransport`](@ref))**: 5D SDE parameterized with Stage-1 `dmu_fit`
#    and cross-field ``\kappa_\perp`` (using ``\Delta t = 1.0``, no gyro-orbit resolution).
# 3. **Macroscopic ([`ParkerTransport`](@ref))**: 4D SDE parameterized with Stage-1
#    `ConstantDiffusion(kpara_ref, kperp_ref)` (using ``\Delta t = 4.0``).
#
# We compare snapshots at an **early anisotropic time** ``t_1 \approx 0.6\,\tau_{\mathrm{scatt}}``
# and a **late diffusive time** ``t_2 \approx 8\,\tau_{\mathrm{scatt}}``. Note that a beamed
# source launched at ``\mu_0 = 0.85`` retains a permanent forward center-of-mass offset
# ``\langle \Delta z \rangle_\infty \approx \mu_0 \lambda_\parallel`` (one scattering mean
# free path before isotropization), shared by `TestParticle.jl` and `FocusedTransport()`,
# whereas `ParkerTransport()` assumes an initially isotropic distribution centered at zero.

const μ0_beam = 0.85
t1_snap = max(2.0, round(0.6 * τ_scatt_ref / Tg)) * Tg
t2_snap = round(8.0 * τ_scatt_ref / Tg) * Tg

function make_beam_injection(L_perp::Float64, Lz::Float64, v0::Float64, μ0::Float64)
    v_perp = v0 * sqrt(1.0 - μ0^2)
    v_z = v0 * μ0
    function prob_func(prob, ctx)
        r = rand(ctx.rng, 4)
        sϕ, cϕ = sincos(2π * r[4])
        u0 = SA[L_perp * r[1], L_perp * r[2], Lz * r[3], v_perp * cϕ, v_perp * sϕ, v_z]
        return TP.remake(prob; u0)
    end
    return prob_func
end

## 1. Microscopic TestParticle.jl beam ensemble
prob_beam_tp = TP.TraceProblem(
    stateinit_tp, (0.0, t2_snap), param_tp;
    prob_func = make_beam_injection(L_perp, Lz, p0_ref, μ0_beam),
)
sols_beam_tp = TP.solve(
    prob_beam_tp, alg_tp, TP.EnsembleThreads();
    dt = dt_tp, saveat = [0.0, t1_snap, t2_snap], trajectories = 800, seed = 3001,
)

dz_tp_1 = Float64[]
dz_tp_2 = Float64[]
dx_tp_2 = Float64[]
mu_tp_1 = Float64[]
mu_tp_2 = Float64[]
for sol in sols_beam_tp.u
    gc0 = TP.get_gc(sol.u[1], param_tp)
    gc1 = TP.get_gc(sol.u[2], param_tp)
    gc2 = TP.get_gc(sol.u[3], param_tp)
    push!(dz_tp_1, gc1[3] - gc0[3])
    push!(dz_tp_2, gc2[3] - gc0[3])
    push!(dx_tp_2, gc2[1] - gc0[1])
    push!(mu_tp_1, sol.u[2][6] / p0_ref)
    push!(mu_tp_2, sol.u[3][6] / p0_ref)
end

## 2. Mesoscopic FocusedTransport() ensemble (using Stage-1 dmu_fit & kperp_ref)
B_unif_z(x) = SA[0.0, 0.0, B0]
param_fte = PT.prepare(;
    B = B_unif_z,
    model = PT.FocusedTransport(),
    kappa = PT.ConstantDiffusion(0.0, kperp_ref),
    dmu = dmu_fit,
    dims = 3,
    q = 1.0, m = 1.0, c = Inf,
)
prob_fte = PT.TransportProblem(
    PT.make_state(SA[0.0, 0.0, 0.0], p0_ref, μ0_beam), (0.0, t2_snap), param_fte
)
Random.seed!(3002)
dt_fte = 1.0
sols_fte = PT.solve(
    PT.EnsembleProblem(prob_fte), EM(), PT.EnsembleThreads();
    dt = dt_fte, saveat = [t1_snap, t2_snap], save_start = false,
    trajectories = 4_000, callback = PT.PitchAngleBounds(),
)

dz_fte_1 = [s.u[1][3] for s in sols_fte.u]
dz_fte_2 = [s.u[2][3] for s in sols_fte.u]
dx_fte_2 = [s.u[2][1] for s in sols_fte.u]
mu_fte_1 = [PT.get_pitch_angle(s.u[1]) for s in sols_fte.u]
mu_fte_2 = [PT.get_pitch_angle(s.u[2]) for s in sols_fte.u]

## 3. Macroscopic ParkerTransport() ensemble (using Stage-1 kpara_ref & kperp_ref)
param_pte = PT.prepare(;
    B = B_unif_z,
    model = PT.ParkerTransport(),
    kappa = PT.ConstantDiffusion(kpara_ref, kperp_ref),
    dims = 3,
    q = 1.0, m = 1.0, c = Inf,
)
prob_pte = PT.TransportProblem(
    PT.make_state(SA[0.0, 0.0, 0.0], p0_ref), (0.0, t2_snap), param_pte
)
Random.seed!(3003)
dt_pte = 4.0
sols_pte = PT.solve(
    PT.EnsembleProblem(prob_pte), EM(), PT.EnsembleThreads();
    dt = dt_pte, saveat = [t1_snap, t2_snap], save_start = false,
    trajectories = 4_000,
)

dz_pte_1 = [s.u[1][3] for s in sols_pte.u]
dz_pte_2 = [s.u[2][3] for s in sols_pte.u]
dx_pte_2 = [s.u[2][1] for s in sols_pte.u]

@printf "Early t₁ = %.0f Tg (%.2f τ_scatt):\n" (t1_snap / Tg) (t1_snap / τ_scatt_ref)
@printf(
    "  ⟨Δz⟩:     TP = %+.1f,  FTE = %+.1f,  Parker = %+.1f\n",
    mean(dz_tp_1), mean(dz_fte_1), mean(dz_pte_1),
)
@printf "  ⟨μ⟩:      TP = %+.3f, FTE = %+.3f\n" mean(mu_tp_1) mean(mu_fte_1)
@printf "Late  t₂ = %.0f Tg (%.2f τ_scatt):\n" (t2_snap / Tg) (t2_snap / τ_scatt_ref)
@printf(
    "  ⟨Δz⟩:     TP = %+.1f,  FTE = %+.1f,  Parker = %+.1f  (beam shift μ₀λ∥ ≈ %+.1f)\n",
    mean(dz_tp_2), mean(dz_fte_2), mean(dz_pte_2), μ0_beam * 3 * kpara_ref / p0_ref,
)
@printf(
    "  std(Δz):  TP = %.1f,  FTE = %.1f,  Parker = %.1f\n",
    std(dz_tp_2), std(dz_fte_2), std(dz_pte_2),
)
@printf(
    "  std(Δx):  TP = %.2f,  FTE = %.2f,  Parker = %.2f\n",
    std(dx_tp_2), std(dx_fte_2), std(dx_pte_2),
)
@printf(
    "Steps per trajectory to t₂: TP = %d, FTE = %d, Parker = %d\n",
    round(Int, t2_snap / dt_tp),
    round(Int, t2_snap / dt_fte),
    round(Int, t2_snap / dt_pte),
)

# ### Stage 2 Visualization

fig2 = Figure(; size = (1180, 820), fontsize = 14)

ax21 = Axis(
    fig2[1, 1];
    title = @sprintf("Early Ballistic Regime (t₁ = %.0f T_g < τ_scatt)", t1_snap / Tg),
    xlabel = "Parallel displacement Δz",
    ylabel = "PDF P(Δz)",
)
z1_lim = max(3.2 * std(dz_pte_1), maximum(abs, dz_tp_1) * 1.05)
z1_bins = range(-z1_lim, z1_lim; length = 32)
hist!(
    ax21, dz_tp_1;
    bins = z1_bins, normalization = :pdf,
    color = (:royalblue, 0.35), strokecolor = :royalblue, strokewidth = 1.5,
    label = "TestParticle.jl",
)
stephist!(
    ax21, dz_fte_1;
    bins = z1_bins, normalization = :pdf,
    color = :crimson, linewidth = 2.4, label = "FocusedTransport()",
)
stephist!(
    ax21, dz_pte_1;
    bins = z1_bins, normalization = :pdf,
    color = :black, linestyle = :dash, linewidth = 2.2, label = "ParkerTransport()",
)
axislegend(ax21; position = :lt, framevisible = false)

ax22 = Axis(
    fig2[1, 2];
    title = "Pitch-Angle Relaxation (μ₀ = 0.85)",
    xlabel = "Pitch-angle cosine μ",
    ylabel = "PDF P(μ)",
    limits = ((-1.05, 1.05), (0.0, 1.35)),
)
mu_bins = range(-1.0, 1.0; length = 21)
hist!(
    ax22, mu_tp_1;
    bins = mu_bins, normalization = :pdf,
    color = (:royalblue, 0.3), strokecolor = :royalblue, strokewidth = 1.4,
    label = "TP (t₁)",
)
stephist!(
    ax22, mu_fte_1;
    bins = mu_bins, normalization = :pdf,
    color = :crimson, linewidth = 2.4, label = "FTE (t₁)",
)
stephist!(
    ax22, mu_tp_2;
    bins = mu_bins, normalization = :pdf,
    color = :seagreen, linewidth = 2.0, linestyle = :dot, label = "TP (t₂)",
)
stephist!(
    ax22, mu_fte_2;
    bins = mu_bins, normalization = :pdf,
    color = :darkorange, linewidth = 2.0, linestyle = :dash, label = "FTE (t₂)",
)
hlines!(
    ax22, [0.5];
    color = :black, linestyle = :dash, linewidth = 1.6, label = "Isotropic 1/2",
)
axislegend(ax22; position = :lt, nbanks = 2, framevisible = false)

ax23 = Axis(
    fig2[2, 1];
    title = @sprintf("Late Diffusive Parallel Profile (t₂ = %.0f T_g)", t2_snap / Tg),
    xlabel = "Parallel displacement Δz",
    ylabel = "PDF P(Δz)",
)
z2_lim = 3.5 * std(dz_pte_2)
z2_bins = range(-z2_lim, z2_lim + μ0_beam * 3 * kpara_ref / p0_ref; length = 34)
hist!(
    ax23, dz_tp_2;
    bins = z2_bins, normalization = :pdf,
    color = (:royalblue, 0.35), strokecolor = :royalblue, strokewidth = 1.5,
    label = "TestParticle.jl",
)
stephist!(
    ax23, dz_fte_2;
    bins = z2_bins, normalization = :pdf,
    color = :crimson, linewidth = 2.4, label = "FocusedTransport()",
)
stephist!(
    ax23, dz_pte_2;
    bins = z2_bins, normalization = :pdf,
    color = :black, linestyle = :dash, linewidth = 2.2, label = "ParkerTransport()",
)
axislegend(ax23; position = :lt, framevisible = false)

ax24 = Axis(
    fig2[2, 2];
    title = @sprintf("Late Diffusive Perpendicular Profile (t₂ = %.0f T_g)", t2_snap / Tg),
    xlabel = "Perpendicular displacement Δx",
    ylabel = "PDF P(Δx)",
)
x2_lim = 3.5 * max(std(dx_tp_2), std(dx_pte_2))
x2_bins = range(-x2_lim, x2_lim; length = 32)
hist!(
    ax24, dx_tp_2;
    bins = x2_bins, normalization = :pdf,
    color = (:royalblue, 0.35), strokecolor = :royalblue, strokewidth = 1.5,
    label = "TestParticle.jl",
)
stephist!(
    ax24, dx_fte_2;
    bins = x2_bins, normalization = :pdf,
    color = :crimson, linewidth = 2.4, label = "FocusedTransport()",
)
stephist!(
    ax24, dx_pte_2;
    bins = x2_bins, normalization = :pdf,
    color = :black, linestyle = :dash, linewidth = 2.2, label = "ParkerTransport()",
)
axislegend(ax24; position = :rt, framevisible = false)

fig2 = DisplayAs.PNG(fig2) #hide

# ## [4. Stage 3: Macroscopic Diffusive Shock Acceleration with Measured ``\kappa_\parallel(p)``](@id stage-3-dsa-measured-kappa)
#
# In the parallel MHD shock comparison (`demo_compare_parallel_shock.jl`), collisionless
# `TestParticle.jl` protons crossed a parallel shock with zero energy gain because
# ``\mathbf{E} = \mathbf{0}``, and we supplied an ad-hoc constant ``\kappa_\parallel`` in
# `ParticleTransport.jl`.
#
# Now we close the loop by feeding the **turbulence-derived `kappa_pow`**
# (``\kappa_\parallel(p) = \kappa_0 (p / p_0)^\alpha`` from Stage 1) directly into a 1D
# strong parallel shock (``r = u_1 / u_2 = 4``, ``u_1 = 0.15 \ll v_0 = 1.0``) over
# ``T_{\max} = 180\,\kappa_0 / u_1^2 \sim 2 \times 10^4\,T_g`` — orders of magnitude beyond
# practical full-orbit tracing.
#
# Two distinct physical signatures emerge:
# 1. **Universal DSA spectrum**: At the shock, ``f(p) \propto p^{-3r/(r-1)} = p^{-4}``
#    independently of ``\alpha``.
# 2. **Momentum-dependent upstream precursor**: Upstream (``x < 0``), particles at momentum
#    ``p`` penetrate exponentially with diffusion length ``L_{\mathrm{diff}}(p) =
#    \kappa_\parallel(p) / u_1 \propto p^\alpha``, so higher-energy particles reach much
#    farther ahead of the shock directly reflecting the slope ``\alpha`` measured by
#    `TestParticle.jl`.

const r_dsa = 4.0
const u1_dsa = 0.15
const u2_dsa = u1_dsa / r_dsa
const L_diff0 = kappa0_fit / u1_dsa
const T_diff0 = kappa0_fit / u1_dsa^2
const L_sh_dsa = 0.1 * L_diff0
const T_dsa = 180.0 * T_diff0
const dt_dsa = 0.008 * T_diff0

u_shock_dsa(x) = SA[
    0.5 * (u1_dsa + u2_dsa) - 0.5 * (u1_dsa - u2_dsa) * tanh(x[1] / L_sh_dsa),
    0.0,
    0.0,
]
B_para_x(x) = SA[B0, 0.0, 0.0]

param_dsa = PT.prepare(;
    u = u_shock_dsa,
    B = B_para_x,
    kappa = kappa_pow,
    dims = 1,
    q = 1.0, m = 1.0, c = Inf,
)

n_init_dsa = 4_000
rng_dsa = MersenneTwister(4040)
t_injs_dsa = rand(rng_dsa, n_init_dsa) .* T_dsa
prob_dsa = PT.TransportProblem(PT.make_state(0.0, p0_ref), (0.0, T_dsa), param_dsa)
prob_func_dsa = (p_base, ctx) -> PT.remake(p_base; tspan = (t_injs_dsa[ctx.sim_id], T_dsa))

Random.seed!(4040)
rule_dsa = PT.SplitRule(;
    ratio = 1.6, nsplit = 2, max_generations = 6, max_particles = 80_000,
)
res_dsa = PT.solve_with_splitting(
    prob_dsa, EM(), PT.EnsembleThreads();
    rule = rule_dsa, trajectories = n_init_dsa, prob_func = prob_func_dsa, dt = dt_dsa,
)

edges_p_dsa = 10.0 .^ range(log10(1.15), log10(8.0); length = 15)
spec_dsa = PT.momentum_spectrum(res_dsa, edges_p_dsa)

fit_p_idx = findall(
    i -> spec_dsa.f[i] > 0 && 1.3 <= spec_dsa.centers[i] <= 4.5, eachindex(spec_dsa.f)
)
lx_dsa = log.(spec_dsa.centers[fit_p_idx])
ly_dsa = log.(spec_dsa.f[fit_p_idx])
q_dsa_fit = -(
    sum((lx_dsa .- mean(lx_dsa)) .* (ly_dsa .- mean(ly_dsa))) /
        sum((lx_dsa .- mean(lx_dsa)) .^ 2)
)

@printf(
    "Macroscopic DSA (T_max = %.0f Tg, %d final split particles):\n",
    T_dsa / Tg, length(res_dsa.states),
)
@printf "  Fitted DSA spectral index q = %.2f  (exact = 4.00)\n" q_dsa_fit

## Compare upstream spatial precursors for low-p vs high-p bands
ps_all = [PT.get_momentum(s) for s in res_dsa.states]
mask_lo = findall(p -> 1.3 <= p <= 2.0, ps_all)
mask_hi = findall(p -> 3.0 <= p <= 5.0, ps_all)

pbar_lo = exp(mean(log.(ps_all[mask_lo])))
pbar_hi = exp(mean(log.(ps_all[mask_hi])))
L_lo = PT.diffusion_coefficients(
    kappa_pow, SA[B0, 0.0, 0.0], SA[0.0, 0.0, 0.0], pbar_lo, 0.0
)[1] / u1_dsa
L_hi = PT.diffusion_coefficients(
    kappa_pow, SA[B0, 0.0, 0.0], SA[0.0, 0.0, 0.0], pbar_hi, 0.0
)[1] / u1_dsa

x_edges_dsa = range(-24.0 * L_diff0, 12.0 * L_diff0; length = 25)
prof_lo = PT.spatial_density(
    res_dsa.states[mask_lo], x_edges_dsa; weights = res_dsa.weights[mask_lo]
)
prof_hi = PT.spatial_density(
    res_dsa.states[mask_hi], x_edges_dsa; weights = res_dsa.weights[mask_hi]
)

down_idx_dsa = findall(x -> 1.5 * L_diff0 < x < 10.0 * L_diff0, prof_lo.centers)
norm_lo = mean(prof_lo.density[down_idx_dsa])
norm_hi = mean(prof_hi.density[down_idx_dsa])

@printf(
    "  Upstream precursor: L_diff(p̄=%.2f) = %.1f L₀,  L_diff(p̄=%.2f) = %.1f L₀\n",
    pbar_lo, L_lo / L_diff0, pbar_hi, L_hi / L_diff0,
)

# ### Stage 3 Visualization

fig3 = Figure(; size = (1180, 470), fontsize = 14)

ax31 = Axis(
    fig3[1, 1];
    title = "Steady-State DSA Spectrum (Stage-1 κ∥(p) ∝ p^α)",
    xlabel = "Momentum p / p₀",
    ylabel = "f(p) [arb. units]",
    xscale = log10,
    yscale = log10,
    xticks = ([1.0, 2.0, 4.0, 8.0], ["1", "2", "4", "8"]),
)
valid_dsa = findall(>(0.0), spec_dsa.f)
scatterlines!(
    ax31, spec_dsa.centers[valid_dsa], spec_dsa.f[valid_dsa];
    color = :royalblue, markersize = 8, linewidth = 2.2,
    label = @sprintf("ParticleTransport.jl (q ≈ %.2f)", q_dsa_fit),
)
p_ref_dsa = spec_dsa.centers[valid_dsa[2]]
f_ref_dsa = spec_dsa.f[valid_dsa[2]]
ps_th = 10.0 .^ range(
    log10(spec_dsa.centers[valid_dsa[1]]), log10(spec_dsa.centers[valid_dsa[end]]);
    length = 50,
)
lines!(
    ax31, ps_th, f_ref_dsa .* (ps_th ./ p_ref_dsa) .^ (-4.0);
    color = :crimson, linestyle = :dash, linewidth = 2.2,
    label = "Exact DSA: p^(-4)",
)
axislegend(ax31; position = :lb, framevisible = false)

ax32 = Axis(
    fig3[1, 2];
    title = "Energy-Dependent Upstream Precursor (L_diff ∝ p^α)",
    xlabel = "Position x / L_diff(p₀)",
    ylabel = "Normalized density n(x) / n_down",
    yscale = log10,
    limits = ((-24.0, 12.0), (5.0e-3, 2.5)),
)
pos_lo = findall(>(0.0), prof_lo.density)
pos_hi = findall(>(0.0), prof_hi.density)
scatterlines!(
    ax32, prof_lo.centers[pos_lo] ./ L_diff0, prof_lo.density[pos_lo] ./ norm_lo;
    color = :royalblue, markersize = 7, linewidth = 2.0,
    label = @sprintf("1.3 ≤ p/p₀ ≤ 2.0 (p̄=%.2f)", pbar_lo),
)
scatterlines!(
    ax32, prof_hi.centers[pos_hi] ./ L_diff0, prof_hi.density[pos_hi] ./ norm_hi;
    color = :crimson, markersize = 7, linewidth = 2.0,
    label = @sprintf("3.0 ≤ p/p₀ ≤ 5.0 (p̄=%.2f)", pbar_hi),
)
xs_pre = range(-25.0 * L_diff0, 12.0 * L_diff0; length = 200)
lines!(
    ax32, xs_pre ./ L_diff0, [x < 0.0 ? exp(x / L_lo) : 1.0 for x in xs_pre];
    color = :royalblue, linestyle = :dash, linewidth = 1.8,
    label = "Exact exp(u₁ x / κ(p̄_lo))",
)
lines!(
    ax32, xs_pre ./ L_diff0, [x < 0.0 ? exp(x / L_hi) : 1.0 for x in xs_pre];
    color = :crimson, linestyle = :dash, linewidth = 1.8,
    label = "Exact exp(u₁ x / κ(p̄_hi))",
)
vlines!(ax32, [0.0]; color = :gray, linestyle = :dot, linewidth = 1.5)
axislegend(ax32; position = :lt, framevisible = false)

fig3 = DisplayAs.PNG(fig3) #hide
