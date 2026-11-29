# Generational EnsembleProblem runner for particle splitting.

"""
    SplitRule(; ratio = 2.0, nsplit = 2, pmin_split = 0.0, max_generations = 8, max_particles = 1_000_000)

Configuration for momentum-based particle splitting. Whenever a particle's momentum exceeds
`pmin_split` and increases by a factor `ratio` above its current split threshold, its weight
is divided by `nsplit`, its threshold advances by `ratio`, and `nsplit - 1` child particles
are queued for the next ensemble generation.
"""
struct SplitRule{T <: Real}
    log_ratio::T
    log_pmin_split::T
    nsplit::Int
    max_generations::Int
    max_particles::Int
    function SplitRule(;
            ratio::Real = 2.0, nsplit::Int = 2, pmin_split::Real = 0.0,
            max_generations::Int = 8, max_particles::Int = 1_000_000
        )
        ratio > one(ratio) || throw(ArgumentError("`ratio` must be > 1; got $ratio."))
        nsplit >= 2 || throw(ArgumentError("`nsplit` must be >= 2; got $nsplit."))
        pmin_split >= zero(pmin_split) ||
            throw(ArgumentError("`pmin_split` must be non-negative; got $pmin_split."))
        max_generations >= 0 || throw(ArgumentError("`max_generations` must be >= 0."))
        max_particles >= 1 || throw(ArgumentError("`max_particles` must be >= 1."))
        T = float(promote_type(typeof(ratio), typeof(pmin_split)))
        lr = log(T(ratio))
        lpmin = pmin_split == zero(pmin_split) ? T(-Inf) : log(T(pmin_split))
        return new{T}(lr, lpmin, nsplit, max_generations, max_particles)
    end
end

struct _SpawnRecord{U, T <: Real}
    u0::U
    t0::T
    weight::T
    next_y::T
end

"""
    SplittingResult{U, T}

Container returned by [`solve_with_splitting`](@ref) holding final states, final times,
conserved particle weights, and generation count.
"""
struct SplittingResult{U, T <: Real}
    states::Vector{U}
    times::Vector{T}
    weights::Vector{T}
    generations::Int
end

struct _SplitCondition{T <: Real}
    next_ys::Vector{T}
    idx::Int
end

@inline (c::_SplitCondition)(u, t, integrator) = @inbounds(u[4] >= c.next_ys[c.idx])

struct _SplitAffect{U, T <: Real}
    next_ys::Vector{T}
    final_weights::Vector{T}
    buckets::Vector{Union{Nothing, Vector{_SpawnRecord{U, T}}}}
    idx::Int
    log_ratio::T
    nsplit::Int
end

function (a::_SplitAffect{U, T})(integrator) where {U, T}
    idx = a.idx
    y = @inbounds integrator.u[4]
    ny = @inbounds a.next_ys[idx]
    w = @inbounds a.final_weights[idx]
    b = @inbounds a.buckets[idx]
    while y >= ny
        w /= a.nsplit
        ny += a.log_ratio
        if isnothing(b)
            b = Vector{_SpawnRecord{U, T}}()
            @inbounds a.buckets[idx] = b
        end
        u_copy = integrator.u isa SVector ? integrator.u : copy(integrator.u)
        t_cur = T(integrator.t)
        for _ in 1:(a.nsplit - 1)
            push!(b, _SpawnRecord{U, T}(u_copy, t_cur, w, ny))
        end
    end
    @inbounds a.next_ys[idx] = ny
    @inbounds a.final_weights[idx] = w
    return nothing
end

struct _SplitProbFunc{U, T <: Real, CB}
    records::Vector{_SpawnRecord{U, T}}
    next_ys::Vector{T}
    final_weights::Vector{T}
    buckets::Vector{Union{Nothing, Vector{_SpawnRecord{U, T}}}}
    t_end::T
    log_ratio::T
    nsplit::Int
    callback::CB
end

function (pf::_SplitProbFunc{U, T})(p_base, ctx) where {U, T}
    i = ctx.sim_id
    rec = @inbounds pf.records[i]
    @inbounds pf.next_ys[i] = rec.next_y
    @inbounds pf.final_weights[i] = rec.weight
    split_cb = DiscreteCallback(
        _SplitCondition{T}(pf.next_ys, i),
        _SplitAffect{U, T}(
            pf.next_ys, pf.final_weights, pf.buckets, i, pf.log_ratio, pf.nsplit
        );
        save_positions = (false, false),
    )
    cb = isnothing(pf.callback) ? split_cb : CallbackSet(pf.callback, split_cb)
    return remake(p_base; u0 = rec.u0, tspan = (rec.t0, pf.t_end), callback = cb)
end

struct _NoSplitProbFunc{U, T <: Real, CB}
    records::Vector{_SpawnRecord{U, T}}
    final_weights::Vector{T}
    t_end::T
    callback::CB
end

function (pf::_NoSplitProbFunc)(p_base, ctx)
    i = ctx.sim_id
    rec = @inbounds pf.records[i]
    @inbounds pf.final_weights[i] = rec.weight
    if isnothing(pf.callback)
        return remake(p_base; u0 = rec.u0, tspan = (rec.t0, pf.t_end))
    end
    return remake(p_base; u0 = rec.u0, tspan = (rec.t0, pf.t_end), callback = pf.callback)
end

struct _SplitOutputFunc{T <: Real} end

@inline (::_SplitOutputFunc{T})(sol, ctx) where {T} = ((sol.u[end], T(sol.t[end])), false)

function _run_splitting_gen_active(
        prob::SDEProblem, alg, ensemblealg,
        current_gen::Vector{_SpawnRecord{U, T}},
        t_end::T, log_ratio::T, nsplit::Int, callback;
        kwargs...
    ) where {U, T}
    n_cur = length(current_gen)
    next_ys = Vector{T}(undef, n_cur)
    final_weights = Vector{T}(undef, n_cur)
    buckets = Vector{Union{Nothing, Vector{_SpawnRecord{U, T}}}}(nothing, n_cur)
    pf = _SplitProbFunc(
        current_gen, next_ys, final_weights, buckets, t_end, log_ratio, nsplit, callback
    )
    ep = EnsembleProblem(
        prob; prob_func = pf, output_func = _SplitOutputFunc{T}(), safetycopy = false
    )
    sim = solve(ep, alg, ensemblealg; trajectories = n_cur, save_everystep = false, kwargs...)
    return sim, final_weights, buckets
end

function _run_splitting_gen_final(
        prob::SDEProblem, alg, ensemblealg,
        current_gen::Vector{_SpawnRecord{U, T}},
        t_end::T, callback;
        kwargs...
    ) where {U, T}
    n_cur = length(current_gen)
    final_weights = Vector{T}(undef, n_cur)
    pf = _NoSplitProbFunc(current_gen, final_weights, t_end, callback)
    ep = EnsembleProblem(
        prob; prob_func = pf, output_func = _SplitOutputFunc{T}(), safetycopy = false
    )
    sim = solve(ep, alg, ensemblealg; trajectories = n_cur, save_everystep = false, kwargs...)
    return sim, final_weights
end

"""
    solve_with_splitting(
        prob, alg, ensemblealg = EnsembleThreads();
        rule::SplitRule = SplitRule(),
        trajectories::Int = 1,
        prob_func = (prob, ctx) -> prob,
        weights = nothing,
        callback = nothing,
        kwargs...
    )

Run a generational `SciMLBase.EnsembleProblem` with momentum-based particle splitting.
Total particle weight is strictly conserved across all split events. Works for both 4D
Parker states and 5D Focused Transport states.
"""
function solve_with_splitting(
        prob::SDEProblem, alg, ensemblealg = EnsembleThreads();
        rule::SplitRule = SplitRule(),
        trajectories::Int = 1,
        prob_func = (prob, ctx) -> prob,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        callback = nothing,
        kwargs...
    )
    U = typeof(prob.u0)
    T = float(eltype(prob.u0))
    t_end = T(prob.tspan[2])
    log_ratio = T(rule.log_ratio)
    log_pmin_split = T(rule.log_pmin_split)

    init_records = Vector{_SpawnRecord{U, T}}(undef, trajectories)
    rng = default_rng()
    for i in 1:trajectories
        ctx = EnsembleContext(i, 1, 1, nothing, rng, nothing)
        pi = prob_func(prob, ctx)
        w0 = isnothing(weights) ? one(T) : T(@inbounds weights[i])
        y0 = @inbounds T(pi.u0[4])
        next_y = max(y0 + log_ratio, log_pmin_split)
        @inbounds init_records[i] = _SpawnRecord{U, T}(pi.u0, T(pi.tspan[1]), w0, next_y)
    end

    all_states = U[]
    all_times = T[]
    all_weights = T[]
    sizehint!(all_states, trajectories)
    sizehint!(all_times, trajectories)
    sizehint!(all_weights, trajectories)

    current_gen = init_records
    gen_count = 0
    total_particles = length(current_gen)

    while !isempty(current_gen) && gen_count <= rule.max_generations
        gen_count += 1
        n_cur = length(current_gen)
        allow_split = gen_count <= rule.max_generations &&
            total_particles < rule.max_particles

        if allow_split
            sim, final_weights, buckets = _run_splitting_gen_active(
                prob, alg, ensemblealg, current_gen,
                t_end, log_ratio, rule.nsplit, callback;
                kwargs...
            )
            results = sim.u
            n_prev = length(all_states)
            sizehint!(all_states, n_prev + n_cur)
            sizehint!(all_times, n_prev + n_cur)
            sizehint!(all_weights, n_prev + n_cur)
            @inbounds for i in 1:n_cur
                u_end, t_fin = results[i]
                push!(all_states, u_end)
                push!(all_times, t_fin)
                push!(all_weights, final_weights[i])
            end

            n_children = 0
            for b in buckets
                if !isnothing(b)
                    n_children += length(b)
                end
            end
            n_keep = min(n_children, rule.max_particles - total_particles)
            next_gen = Vector{_SpawnRecord{U, T}}(undef, n_keep)
            k = 0
            if n_keep > 0
                for b in buckets
                    isnothing(b) && continue
                    for rec in b
                        k += 1
                        @inbounds next_gen[k] = rec
                        k == n_keep && break
                    end
                    k == n_keep && break
                end
                total_particles += n_keep
            end
            current_gen = next_gen
        else
            sim, final_weights = _run_splitting_gen_final(
                prob, alg, ensemblealg, current_gen, t_end, callback;
                kwargs...
            )
            results = sim.u
            n_prev = length(all_states)
            sizehint!(all_states, n_prev + n_cur)
            sizehint!(all_times, n_prev + n_cur)
            sizehint!(all_weights, n_prev + n_cur)
            @inbounds for i in 1:n_cur
                u_end, t_fin = results[i]
                push!(all_states, u_end)
                push!(all_times, t_fin)
                push!(all_weights, final_weights[i])
            end
            current_gen = _SpawnRecord{U, T}[]
        end
    end

    return SplittingResult{U, T}(all_states, all_times, all_weights, gen_count)
end
