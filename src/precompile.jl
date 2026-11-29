@setup_workload begin
    u_const(x) = SA[1.0, 0.0, 0.0]
    B_const(x) = SA[1.0, 0.0, 0.0]
    u0 = make_state(SA[0.0, 0.0, 0.0], 1.0)
    u0_vec = collect(u0)
    u0_sph = make_state(SA[1.0, 1.0, 0.0], 1.0)
    u5 = make_state(SA[0.0, 0.0, 0.0], 1.0, 0.5)
    du4 = zeros(4)
    g4 = zeros(4, 4)

    xs = range(-1.0, 1.0; length = 4)
    A1 = [SA[1.0, 0.0, 0.0] for _ in xs]
    A2 = [SA[1.0, 0.0, 0.0] for _ in xs, _ in xs]
    A3 = [SA[1.0, 0.0, 0.0] for _ in xs, _ in xs, _ in xs]
    A3_raw = ones(3, 4, 4, 4)
    states = [u0]
    p_edges = range(0.1, 10.0; length = 5)
    x_edges = range(-1.0, 1.0; length = 5)

    @compile_workload begin
        # Analytical ForwardDiff path + core Parker kernels
        p_ana = prepare(; u = u_const, B = B_const, kappa = ConstantDiffusion(0.1, 0.01))
        parker_drift(u0, p_ana, 0.0)
        parker_diffusion(u0, p_ana, 0.0)
        TransportProblem(u0, (0.0, 1.0), p_ana)

        # Concrete ZeroField path
        p_zero = prepare(; kappa = IsotropicDiffusion(0.1))
        parker_drift(u0, p_zero, 0.0)
        parker_diffusion(u0, p_zero, 0.0)
        TransportProblem(u0, (0.0, 1.0), p_zero)

        # Concrete gridded interpolators (1D/2D/3D linear + 3D raw array + 3D cubic)
        build_interpolator(A1, xs)
        build_interpolator(A2, (xs, xs))
        itp3 = build_interpolator(A3, (xs, xs, xs))
        build_interpolator(A3_raw, (xs, xs, xs))
        build_interpolator(A3_raw, (xs, xs, xs); order = 3)

        p_grid = prepare(; u = itp3, B = itp3, kappa = ConstantDiffusion(0.1, 0.01))
        parker_drift(u0, p_grid, 0.0)
        parker_diffusion(u0, p_grid, 0.0)
        parker_drift!(du4, u0_vec, p_grid, 0.0)
        parker_diffusion!(g4, u0_vec, p_grid, 0.0)
        TransportProblem(u0, (0.0, 1.0), p_grid)
        TransportProblem(u0_vec, (0.0, 1.0), p_grid)

        # Gridded Focused Transport (5D) & Spherical Parker
        p_foc = prepare(;
            u = itp3, B = itp3, model = FocusedTransport(),
            dmu = ConstantPitchAngleDiffusion(0.1)
        )
        focused_drift(u5, p_foc, 0.0)
        focused_diffusion(u5, p_foc, 0.0)
        TransportProblem(u5, (0.0, 1.0), p_foc)

        p_sph = prepare(;
            u = itp3, B = itp3, coords = SphericalCoordinates(),
            kappa = ConstantDiffusion(0.1, 0.01)
        )
        parker_drift(u0_sph, p_sph, 0.0)
        parker_diffusion(u0_sph, p_sph, 0.0)

        # Callbacks, injection, and diagnostics
        CallbackSet(
            TerminateOutside(((-1.0, 1.0),)),
            PeriodicBoundary(((-1.0, 1.0),)),
            ReflectingBoundary(((-1.0, 1.0),)),
            MomentumBounds(; pmin = 0.1, pmax = 10.0),
            PitchAngleBounds(),
        )
        src = InjectionSource(;
            space = UniformBoxInjection(((-0.5, 0.5),)),
            momentum = DeltaMomentum(1.0),
        )
        sample_state(default_rng(), src)
        injection_prob_func(src)

        momentum_spectrum(states, p_edges)
        spatial_density(states, x_edges)
        escaped_spectra(states, ((-1.0, 1.0),), p_edges)
        local_distribution(states, (x_edges,), p_edges)
    end
end
