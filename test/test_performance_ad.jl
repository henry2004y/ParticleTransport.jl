module test_performance_ad

using Test
using Random: MersenneTwister
using StaticArrays: SA, SVector, SMatrix
using StochasticDiffEq: EM
using ParticleTransport
const PT = ParticleTransport
const FD = PT.ForwardDiff
const Adapt = PT.Adapt

function _fd_jacobian(f, x::SVector{N, Float64}; h::Float64 = 1.0e-6) where {N}
    cols = ntuple(Val(N)) do j
        ej = SVector{N, Float64}(ntuple(i -> i == j ? h : 0.0, Val(N)))
        (f(x + ej) - f(x - ej)) / (2 * h)
    end
    return hcat(cols...)
end

function _fd_deriv(f, x::Float64; h::Float64 = 1.0e-6)
    return (f(x + h) - f(x - h)) / (2 * h)
end

@testset "Type Stability (@inferred) & Float32 Preservation" begin
    let
        # Float32 preservation in make_state, prepare, BoxAccelerationRegion, samplers
        u4_f32 = @inferred make_state(SA[0.5f0, -0.3f0, 0.8f0], 2.0f0)
        @test eltype(u4_f32) === Float32
        u5_f32 = @inferred make_state(SA[0.5f0, -0.3f0, 0.8f0], 2.0f0, 0.25f0)
        @test eltype(u5_f32) === Float32
        box_f32 = BoxAccelerationRegion(((-1.0f0, 1.0f0),))
        @test box_f32 isa BoxAccelerationRegion{1, Float32}

        # Kinematics: no Union{Float32, Float64} when c_light = Inf
        @test (@inferred momentum2velocity(2.0f0, 1.0f0, Inf)) === 2.0
        @test (@inferred momentum2velocity(2.0f0, 1.0f0, Inf32)) === 2.0f0
        @test (@inferred momentum2energy(2.0f0, 1.0f0, Inf)) === 2.0
        @test (@inferred momentum2energy(2.0f0, 1.0f0, Inf32)) === 2.0f0
        @test (@inferred energy2momentum(2.0f0, 1.0f0, Inf)) === 2.0
        @test (@inferred energy2momentum(2.0f0, 1.0f0, Inf32)) === 2.0f0

        # Float32 end-to-end kernel evaluation
        u_f32(x) = SA[1.0f0 + 0.1f0 * x[1], -0.05f0 * x[2], 0.02f0 * x[3]]
        B_f32(x) = SA[0.2f0, 0.4f0, 1.0f0 + 0.1f0 * x[1]]
        p_f32 = prepare(;
            u = u_f32, B = B_f32,
            kappa = ConstantDiffusion(1.0f0, 0.1f0),
            q = 1.0f0, m = 1.0f0, c = Inf32, drift = true,
        )
        @test eltype(@inferred parker_drift(u4_f32, p_f32, 0.0f0)) === Float32
        @test eltype(@inferred parker_diffusion(u4_f32, p_f32, 0.0f0)) === Float32

        # LazyTimeInterpolator type stability across Int / Float32 / Float64 / Dual times
        xs = range(0.0, 4.0; length = 9)
        A1 = [SA[2.0 * x + 1.0, 0.0, 0.0] for x in xs]
        A2 = [SA[4.0 * x + 1.0, 0.0, 0.0] for x in xs]
        itp1 = build_interpolator(A1, xs; order = 1)
        itp2 = build_interpolator(A2, xs; order = 1)
        lti = LazyTimeInterpolator([0.0, 2.0], [itp1, itp2])
        x0 = SA[1.5, 0.0, 0.0]
        @inferred PT._time_bracket(lti.times, 0)
        @inferred PT._time_bracket(lti.times, 1.0f0)
        @inferred lti(x0, 0)
        @inferred lti(x0, 1.0f0)
        @inferred PT.jacobian(lti, x0, 0)
        @inferred PT.jacobian(lti, x0, 1.0f0)

        # Callbacks (including MomentumBounds with both actions)
        @inferred TerminateOutside(((0.0, 1.0),))
        @inferred PeriodicBoundary(((0.0, 1.0),))
        @inferred ReflectingBoundary(((0.0, 1.0),))
        cb_t = @inferred MomentumBounds(; pmax = 2.0, action = :terminate)
        cb_r = @inferred MomentumBounds(; pmax = 2.0, action = :reflect)
        @test typeof(cb_t) === typeof(cb_r)
        @inferred PitchAngleBounds()

        # Injection & Diagnostics
        rng = MersenneTwister(7)
        src4 = InjectionSource(;
            space = UniformBoxInjection(((0.0, 1.0),)),
            momentum = PowerLawMomentum(; pmin = 1.0, pmax = 5.0, index = 2.0),
            tspan = (0.0, 1.0),
        )
        @inferred sample_state(rng, src4)
        states = [make_state(SA[0.2, 0.3, 0.0], 1.5), make_state(SA[0.8, 0.7, 0.0], 3.5)]
        ed = [0.0, 0.5, 1.0]
        ped = [1.0, 2.0, 5.0]
        @inferred momentum_spectrum(states, ped)
        @inferred spatial_density(states, ed)
        @inferred escaped_spectra(states, ((0.0, 1.0),), ped)
        @inferred local_distribution(states, (ed, ed), ped)
    end
end

@testset "Zero Kernel Allocations & O(1) Diagnostic Allocations" begin
    let
        u_3d(x) = SA[1.0 + 0.1 * x[1], -0.05 * x[2], 0.02 * x[3]]
        B_3d(x) = SA[0.2, 0.4, 1.0 + 0.2 * x[1]]
        u4 = make_state(SA[0.5, -0.3, 0.8], 2.0)
        u5 = make_state(SA[0.5, -0.3, 0.8], 2.0, 0.3)
        u4_sph = make_state(SA[1.5, 1.1, 0.7], 2.0)
        u5_sph = make_state(SA[1.5, 1.1, 0.7], 2.0, 0.3)

        xs = range(0.0, 4.0; length = 9)
        ys = range(-2.0, 2.0; length = 9)
        zs = range(0.0, 4.0; length = 9)
        Au = [SA[1.0 + 0.1 * x, -0.05 * y, 0.02 * z] for x in xs, y in ys, z in zs]
        AB = [SA[0.2, 0.4, 1.0 + 0.1 * x] for x in xs, y in ys, z in zs]
        u_itp = build_interpolator(Au, (xs, ys, zs); order = 1)
        B_itp = build_interpolator(AB, (xs, ys, zs); order = 1)

        qlt = QLTDiffusion(;
            sigma2 = (r, t) -> 0.1 * (1 + 0.1 * r[1]), Lc = 2.0, q = 1.0, m = 1.0, c = Inf
        )
        nlgc = NLGCDiffusion(;
            kappa_para = qlt, sigma2_2d = 0.2, L_2d = 1.0, m = 1.0, c = Inf
        )

        parker_params = (
            prepare(;
                u = u_3d, B = B_3d, kappa = ConstantDiffusion(1.0, 0.1),
                drift = true, q = 1.0, m = 1.0, c = Inf,
            ),
            prepare(;
                u = u_itp, B = B_itp, kappa = ConstantDiffusion(1.0, 0.1),
                drift = true, q = 1.0, m = 1.0, c = Inf,
            ),
            prepare(; u = u_3d, B = B_3d, kappa = nlgc, q = 1.0, m = 1.0, c = Inf),
            prepare(;
                u = u_3d, B = B_3d, kappa = PowerLawDiffusion(; kappa0 = 1.0, alpha = 1.0),
                dpp = AlfvenWaveMomentumDiffusion(; vA = 0.2), q = 1.0, m = 1.0, c = Inf,
            ),
            prepare(;
                u = u_3d, B = B_3d, kappa = PowerLawDiffusion(; kappa0 = 1.0, alpha = 1.0),
                dpp = FlowShearMomentumDiffusion(; use_kappa = true),
                q = 1.0, m = 1.0, c = Inf,
            ),
            prepare(;
                u = u_3d, B = B_3d, kappa = ConstantDiffusion(1.0, 0.1),
                coords = SphericalCoordinates(), drift = true, q = 1.0, m = 1.0, c = Inf,
            ),
        )
        for prm in parker_params
            st = PT.coordinate_system(prm) isa SphericalCoordinates ? u4_sph : u4
            parker_drift(st, prm, 0.5)
            parker_diffusion(st, prm, 0.5)
            @test (@allocated parker_drift(st, prm, 0.5)) == 0
            @test (@allocated parker_diffusion(st, prm, 0.5)) == 0
        end

        focused_params = (
            prepare(;
                u = u_3d, B = B_3d, model = FocusedTransport(),
                kappa = ConstantDiffusion(1.0, 0.1),
                dmu = QLTPitchAngleDiffusion(; D0 = 0.2),
                drift = true, q = 1.0, m = 1.0, c = Inf,
            ),
            prepare(;
                u = u_itp, B = B_itp, model = FocusedTransport(),
                kappa = ConstantDiffusion(1.0, 0.1),
                dmu = ConstantPitchAngleDiffusion(0.2),
                drift = true, q = 1.0, m = 1.0, c = Inf,
            ),
            prepare(;
                u = u_3d, B = B_3d, model = FocusedTransport(),
                coords = SphericalCoordinates(), kappa = ConstantDiffusion(1.0, 0.1),
                dmu = QLTPitchAngleDiffusion(; D0 = 0.2),
                drift = true, q = 1.0, m = 1.0, c = Inf,
            ),
        )
        for prm in focused_params
            st = PT.coordinate_system(prm) isa SphericalCoordinates ? u5_sph : u5
            focused_drift(st, prm, 0.5)
            focused_diffusion(st, prm, 0.5)
            @test (@allocated focused_drift(st, prm, 0.5)) == 0
            @test (@allocated focused_diffusion(st, prm, 0.5)) == 0
        end

        # Diagnostics allocations must be O(nbins), independent of particle count N
        rng = MersenneTwister(99)
        s_small = [make_state(SA[randn(rng), randn(rng), 0.0], exp(abs(randn(rng)))) for _ in 1:50]
        s_large = [make_state(SA[randn(rng), randn(rng), 0.0], exp(abs(randn(rng)))) for _ in 1:5000]
        p_edges = 10.0 .^ range(0.0, 2.0; length = 11)
        x_edges = collect(range(-4.0, 4.0; length = 21))
        momentum_spectrum(s_small, p_edges)
        spatial_density(s_small, x_edges)
        escaped_spectra(s_small, ((-1.0, 1.0),), p_edges)
        @test (@allocated momentum_spectrum(s_large, p_edges)) ==
            (@allocated momentum_spectrum(s_small, p_edges))
        @test (@allocated spatial_density(s_large, x_edges)) ==
            (@allocated spatial_density(s_small, x_edges))
        @test (@allocated escaped_spectra(s_large, ((-1.0, 1.0),), p_edges)) ==
            (@allocated escaped_spectra(s_small, ((-1.0, 1.0),), p_edges))
    end
end

@testset "ForwardDiff Compatibility: State, Time & Edge Cases" begin
    let
        u_3d(x) = SA[1.0 + 0.1 * x[1] + 0.05 * x[2]^2, -0.05 * x[2], 0.02 * x[3]]
        u_td(x, t) = SA[(1.0 + 0.2 * t) * x[1], -0.05 * x[2], 0.02 * x[3]]
        B_3d(x) = SA[0.2 + 0.1 * x[2], 0.4, 1.0 + 0.2 * x[1]]
        u4 = make_state(SA[0.5, -0.3, 0.8], 2.0)
        u5 = make_state(SA[0.5, -0.3, 0.8], 2.0, 0.3)
        u4_sph = make_state(SA[1.5, 1.1, 0.7], 2.0)
        u5_sph = make_state(SA[1.5, 1.1, 0.7], 2.0, 0.3)

        # State Jacobians match central finite differences
        p_drift = prepare(;
            u = u_3d, B = B_3d,
            kappa = PowerLawDiffusion(; kappa0 = 0.8, alpha = 0.5, beta = 0.5, eta = 0.1),
            dpp = AlfvenWaveMomentumDiffusion(; vA = 0.2),
            drift = true, q = 1.0, m = 1.0, c = Inf,
        )
        @test FD.jacobian(u -> parker_drift(u, p_drift, 0.0), u4) ≈
            _fd_jacobian(u -> parker_drift(u, p_drift, 0.0), u4) rtol = 1.0e-5
        @test FD.jacobian(u -> vec(parker_diffusion(u, p_drift, 0.0)), u4) ≈
            _fd_jacobian(u -> vec(parker_diffusion(u, p_drift, 0.0)), u4) rtol = 1.0e-5

        p_shear = prepare(;
            u = u_3d, B = B_3d,
            kappa = PowerLawDiffusion(; kappa0 = 0.8, alpha = 0.5, beta = 0.5, eta = 0.1),
            dpp = FlowShearMomentumDiffusion(; use_kappa = true),
            q = 1.0, m = 1.0, c = Inf,
        )
        @test FD.jacobian(u -> parker_drift(u, p_shear, 0.0), u4) ≈
            _fd_jacobian(u -> parker_drift(u, p_shear, 0.0), u4) rtol = 1.0e-5
        @test FD.jacobian(u -> vec(parker_diffusion(u, p_shear, 0.0)), u4) ≈
            _fd_jacobian(u -> vec(parker_diffusion(u, p_shear, 0.0)), u4) rtol = 1.0e-5

        p_sph = prepare(;
            u = u_3d, B = B_3d, kappa = IsotropicDiffusion(0.25),
            coords = SphericalCoordinates(), drift = true, q = 1.0, m = 1.0, c = Inf,
        )
        @test FD.jacobian(u -> parker_drift(u, p_sph, 0.0), u4_sph) ≈
            _fd_jacobian(u -> parker_drift(u, p_sph, 0.0), u4_sph) rtol = 1.0e-5
        @test FD.jacobian(u -> vec(parker_diffusion(u, p_sph, 0.0)), u4_sph) ≈
            _fd_jacobian(u -> vec(parker_diffusion(u, p_sph, 0.0)), u4_sph) rtol = 1.0e-5

        p_fte = prepare(;
            u = u_td, B = B_3d, model = FocusedTransport(),
            kappa = ConstantDiffusion(1.0, 0.1),
            dmu = QLTPitchAngleDiffusion(; D0 = 0.2),
            drift = true, q = 1.0, m = 1.0, c = Inf,
        )
        @test FD.jacobian(u -> focused_drift(u, p_fte, 0.5), u5) ≈
            _fd_jacobian(u -> focused_drift(u, p_fte, 0.5), u5) rtol = 1.0e-5
        @test FD.jacobian(u -> vec(focused_diffusion(u, p_fte, 0.5)), u5) ≈
            _fd_jacobian(u -> vec(focused_diffusion(u, p_fte, 0.5)), u5) rtol = 1.0e-5

        p_fte_sph = prepare(;
            u = u_3d, B = B_3d, model = FocusedTransport(),
            coords = SphericalCoordinates(), kappa = ConstantDiffusion(1.0, 0.1),
            dmu = QLTPitchAngleDiffusion(; D0 = 0.2),
            drift = true, q = 1.0, m = 1.0, c = Inf,
        )
        @test FD.jacobian(u -> focused_drift(u, p_fte_sph, 0.0), u5_sph) ≈
            _fd_jacobian(u -> focused_drift(u, p_fte_sph, 0.0), u5_sph) rtol = 1.0e-5
        @test FD.jacobian(u -> vec(focused_diffusion(u, p_fte_sph, 0.0)), u5_sph) ≈
            _fd_jacobian(u -> vec(focused_diffusion(u, p_fte_sph, 0.0)), u5_sph) rtol = 1.0e-5

        # Zero-diffusion and boundary edge cases must never produce NaN/Inf
        p_pl0 = prepare(;
            u = u_3d, B = B_3d, kappa = PowerLawDiffusion(; kappa0 = 1.0, alpha = 1.0, eta = 0.0)
        )
        @test all(isfinite, FD.jacobian(u -> vec(parker_diffusion(u, p_pl0, 0.0)), u4))

        p_dpp0 = prepare(;
            u = u_3d, B = B_3d, kappa = ConstantDiffusion(1.0, 0.1),
            dpp = PowerLawMomentumDiffusion(; D0 = 0.0),
        )
        @test all(isfinite, FD.jacobian(u -> vec(parker_diffusion(u, p_dpp0, 0.0)), u4))

        qlt_var = QLTDiffusion(;
            sigma2 = (r, t) -> 0.1 * (1 + 0.1 * r[1]), Lc = 2.0, eta = 0.0,
            q = 1.0, m = 1.0, c = Inf,
        )
        p_qlt0 = prepare(;
            u = u_3d, B = x -> SA[1.0, 0.0, 0.0], kappa = qlt_var, q = 1.0, m = 1.0, c = Inf
        )
        @test all(isfinite, FD.jacobian(u -> vec(parker_diffusion(u, p_qlt0, 0.0)), u4))
        @test all(
            isfinite,
            FD.jacobian(
                x -> SA[PT.diffusion_coefficients(qlt_var, SA[1.0, 0.0, 0.0], x, 2.0, 0.0)...],
                SA[0.5, 0.2, 0.3],
            ),
        )

        nlgc_var = NLGCDiffusion(;
            kappa_para = ConstantDiffusion(1.0, 0.0),
            sigma2_2d = (r, t) -> 0.2 * (1 + 0.1 * r[2]), L_2d = 1.0, m = 1.0, c = Inf,
        )
        @test all(
            isfinite,
            FD.jacobian(
                x -> SA[PT.diffusion_coefficients(nlgc_var, SA[1.0, 0.0, 0.0], x, 2.0, 0.0)...],
                SA[0.5, 0.2, 0.3],
            ),
        )

        # Focused transport at μ = 0 (QLT cusp) and μ = 1 (1 - μ² = 0)
        @test all(
            isfinite,
            FD.jacobian(u -> focused_drift(u, p_fte, 0.5), make_state(SA[0.5, -0.3, 0.8], 2.0, 0.0)),
        )
        p_cdmu = prepare(;
            B = B_3d, model = FocusedTransport(), dmu = ConstantPitchAngleDiffusion(0.2)
        )
        @test all(
            isfinite,
            FD.jacobian(
                u -> vec(focused_diffusion(u, p_cdmu, 0.0)),
                make_state(SA[0.5, -0.3, 0.8], 2.0, 1.0),
            ),
        )
        @test isfinite(FD.derivative(E -> energy2momentum(E, 1.0, Inf), 0.0))

        # Time derivatives on analytical & LazyTimeInterpolator fields
        xs = range(0.0, 4.0; length = 9)
        itp1 = build_interpolator([SA[1.0 + 0.5 * x, 0.0, 0.0] for x in xs], xs; order = 1)
        itp2 = build_interpolator([SA[2.0 + 1.0 * x, 0.0, 0.0] for x in xs], xs; order = 1)
        lti = LazyTimeInterpolator([0.0, 2.0], [itp1, itp2])
        p_lti = prepare(; u = lti, kappa = IsotropicDiffusion(0.2), dims = 1)
        @test FD.derivative(t -> parker_drift(u4, p_lti, t), 1.0) ≈
            _fd_deriv(t -> parker_drift(u4, p_lti, t), 1.0) rtol = 1.0e-5
    end
end

@testset "ForwardDiff Compatibility: Physical Parameters & SDE Solve" begin
    let
        u_3d(x) = SA[1.0 + 0.1 * x[1], -0.05 * x[2], 0.02 * x[3]]
        B_3d(x) = SA[0.2, 0.4, 1.0 + 0.2 * x[1]]
        u4 = make_state(SA[0.5, -0.3, 0.8], 2.0)
        u5 = make_state(SA[0.5, -0.3, 0.8], 2.0, 0.3)

        # Every parameter struct accepts Dual and matches finite differences
        @test FD.derivative(
            k -> vec(parker_diffusion(u4, prepare(; kappa = IsotropicDiffusion(k)), 0.0)),
            0.5,
        ) ≈ _fd_deriv(
            k -> vec(parker_diffusion(u4, prepare(; kappa = IsotropicDiffusion(k)), 0.0)),
            0.5,
        ) rtol = 1.0e-6

        @test FD.derivative(
            kp -> parker_drift(u4, prepare(; B = B_3d, kappa = ConstantDiffusion(kp, 0.1)), 0.0),
            1.0,
        ) ≈ _fd_deriv(
            kp -> parker_drift(u4, prepare(; B = B_3d, kappa = ConstantDiffusion(kp, 0.1)), 0.0),
            1.0,
        ) rtol = 1.0e-6

        @test FD.derivative(
            a -> parker_drift(
                u4,
                prepare(;
                    B = B_3d, kappa = PowerLawDiffusion(; kappa0 = 1.0, alpha = a, beta = 0.5, eta = 0.1)
                ),
                0.0,
            ),
            0.5,
        ) ≈ _fd_deriv(
            a -> parker_drift(
                u4,
                prepare(;
                    B = B_3d, kappa = PowerLawDiffusion(; kappa0 = 1.0, alpha = a, beta = 0.5, eta = 0.1)
                ),
                0.0,
            ),
            0.5,
        ) rtol = 1.0e-6

        @test FD.derivative(
            s2 -> parker_drift(
                u4,
                prepare(;
                    B = B_3d, kappa = QLTDiffusion(; sigma2 = s2, Lc = 2.0, q = 1.0, m = 1.0, c = Inf)
                ),
                0.0,
            ),
            0.1,
        ) ≈ _fd_deriv(
            s2 -> parker_drift(
                u4,
                prepare(;
                    B = B_3d, kappa = QLTDiffusion(; sigma2 = s2, Lc = 2.0, q = 1.0, m = 1.0, c = Inf)
                ),
                0.0,
            ),
            0.1,
        ) rtol = 1.0e-5

        @test FD.derivative(
            g -> parker_drift(
                u4,
                prepare(;
                    B = B_3d,
                    kappa = NLGCDiffusion(;
                        kappa_para = ConstantDiffusion(1.0, 0.0),
                        sigma2_2d = 0.2, L_2d = 1.0, gamma = g, m = 1.0, c = Inf,
                    ),
                ),
                0.0,
            ),
            5 / 3,
        ) ≈ _fd_deriv(
            g -> parker_drift(
                u4,
                prepare(;
                    B = B_3d,
                    kappa = NLGCDiffusion(;
                        kappa_para = ConstantDiffusion(1.0, 0.0),
                        sigma2_2d = 0.2, L_2d = 1.0, gamma = g, m = 1.0, c = Inf,
                    ),
                ),
                0.0,
            ),
            5 / 3,
        ) rtol = 1.0e-5

        @test FD.derivative(
            D0 -> parker_drift(u4, prepare(; dpp = PowerLawMomentumDiffusion(; D0)), 0.0),
            0.2,
        ) ≈ _fd_deriv(
            D0 -> parker_drift(u4, prepare(; dpp = PowerLawMomentumDiffusion(; D0)), 0.0),
            0.2,
        ) rtol = 1.0e-6

        @test FD.derivative(
            t0 -> parker_drift(u4, prepare(; u = u_3d, dpp = FlowShearMomentumDiffusion(; tau0 = t0)), 0.0),
            0.2,
        ) ≈ _fd_deriv(
            t0 -> parker_drift(u4, prepare(; u = u_3d, dpp = FlowShearMomentumDiffusion(; tau0 = t0)), 0.0),
            0.2,
        ) rtol = 1.0e-6

        @test FD.derivative(
            D0 -> focused_drift(
                u5,
                prepare(;
                    B = B_3d, model = FocusedTransport(),
                    dmu = QLTPitchAngleDiffusion(; D0), q = 1.0, m = 1.0, c = Inf,
                ),
                0.0,
            ),
            0.2,
        ) ≈ _fd_deriv(
            D0 -> focused_drift(
                u5,
                prepare(;
                    B = B_3d, model = FocusedTransport(),
                    dmu = QLTPitchAngleDiffusion(; D0), q = 1.0, m = 1.0, c = Inf,
                ),
                0.0,
            ),
            0.2,
        ) rtol = 1.0e-6

        @test FD.derivative(
            q -> parker_drift(
                u4, prepare(; B = B_3d, q = q, m = 1.0, c = Inf, drift = true), 0.0
            ),
            1.0,
        ) ≈ _fd_deriv(
            q -> parker_drift(
                u4, prepare(; B = B_3d, q = q, m = 1.0, c = Inf, drift = true), 0.0
            ),
            1.0,
        ) rtol = 1.0e-6

        # Reparameterized AD through PowerLawMomentum & UniformBoxInjection samplers
        @test isfinite(
            FD.derivative(
                idx -> PT.sample_momentum(
                    MersenneTwister(1), PowerLawMomentum(; pmin = 1.0, pmax = 10.0, index = idx)
                ),
                2.5,
            )
        )
        @test all(
            isfinite,
            FD.derivative(
                hi -> PT.sample_position(
                    MersenneTwister(1), UniformBoxInjection(((0.0, hi),)), 0.0
                ),
                2.0,
            ),
        )

        # End-to-end pathwise ForwardDiff through solve(TransportProblem, EM())
        u_shock(x) = SA[0.625 - 0.375 * tanh(x[1] / 0.1), 0.0, 0.0]
        function solve_oop_kappa(k)
            prm = prepare(; u = u_shock, kappa = IsotropicDiffusion(k), dims = 1)
            prob = TransportProblem(make_state(0.0, 1.0), (0.0, 0.1), prm; seed = 42)
            sol = solve(prob, EM(); dt = 0.02, save_everystep = false)
            return sol.u[end]
        end
        @test FD.derivative(solve_oop_kappa, 0.2) ≈ _fd_deriv(solve_oop_kappa, 0.2) rtol = 1.0e-5

        function solve_iip_kappa(k)
            prm = prepare(; u = u_shock, kappa = IsotropicDiffusion(k), dims = 1)
            prob = TransportProblem(collect(make_state(0.0, 1.0)), (0.0, 0.1), prm; seed = 42)
            sol = solve(prob, EM(); dt = 0.02, save_everystep = false)
            return sol.u[end]
        end
        @test FD.derivative(solve_iip_kappa, 0.2) ≈ _fd_deriv(solve_iip_kappa, 0.2) rtol = 1.0e-5

        function solve_dpp(D0)
            prm = prepare(;
                u = u_shock, kappa = IsotropicDiffusion(0.2),
                dpp = PowerLawMomentumDiffusion(; D0), dims = 1,
            )
            prob = TransportProblem(make_state(0.0, 1.0), (0.0, 0.1), prm; seed = 7)
            sol = solve(prob, EM(); dt = 0.02, save_everystep = false)
            return sol.u[end]
        end
        @test FD.derivative(solve_dpp, 0.3) ≈ _fd_deriv(solve_dpp, 0.3) rtol = 1.0e-5

        # Adapt.jl round-trip on updated structs
        @test Adapt.adapt(identity, prepare(; u = u_3d, B = B_3d, acc_region = ((0.0, 1.0),))) isa
            PT.TransportParams
    end
end

end
