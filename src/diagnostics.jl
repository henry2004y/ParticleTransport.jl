# Diagnostics: weighted momentum spectra, spatial density, escaped-particle spectra,
# multi-dimensional local phase-space distributions, and O(1)-memory streaming reductions.

"""
    MomentumSpectrum{T}

Binned momentum distribution with bin `edges`, geometric bin `centers`, weighted counts
`counts` (``\\Delta N``), `dN_dlnp`, and omni-directional phase-space density
`f` (``f(p) = \\Delta N / (4\\pi p^2 \\Delta p)``).
"""
struct MomentumSpectrum{T <: Real}
    edges::Vector{T}
    centers::Vector{T}
    counts::Vector{T}
    dN_dlnp::Vector{T}
    f::Vector{T}
end

@inline _final_state(sol) = @inbounds sol.u[end]

@inline _weight_at(::Nothing, i::Int, ::Type{T}) where {T} = one(T)
@inline _weight_at(weights::AbstractVector, i::Int, ::Type{T}) where {T} =
    T(@inbounds weights[i])

function _log_edges(ed::Vector{T}) where {T}
    n = length(ed)
    led = Vector{T}(undef, n)
    @inbounds for i in 1:n
        e = ed[i]
        led[i] = e <= zero(e) ? T(-Inf) : log(e)
    end
    return led
end

@inline function _find_bin_halfopen(ed::Vector{T}, val) where {T}
    nb = length(ed) - 1
    @inbounds if val >= ed[1] && val < ed[end]
        idx = searchsortedlast(ed, val)
        return (1 <= idx <= nb) ? idx : 0
    end
    return 0
end

@inline function _find_bin(ed::Vector{T}, val) where {T}
    nb = length(ed) - 1
    @inbounds if val >= ed[1] && val < ed[end]
        idx = searchsortedlast(ed, val)
        return (1 <= idx <= nb) ? idx : 0
    elseif val == ed[end]
        return nb
    end
    return 0
end

function _spectrum_from_owned_counts(counts::Vector{T}, ed::Vector{T}) where {T <: Real}
    nb = length(ed) - 1
    length(counts) == nb || throw(
        ArgumentError("`counts` length ($(length(counts))) must equal length(edges) - 1 ($nb).")
    )
    centers = Vector{T}(undef, nb)
    dN_dlnp = Vector{T}(undef, nb)
    f = Vector{T}(undef, nb)
    four_pi = 4 * T(pi)
    @inbounds for i in 1:nb
        e1 = ed[i]
        e2 = ed[i + 1]
        c_i = sqrt(e1 * e2)
        dp_i = e2 - e1
        dlnp_i = log(e2 / e1)
        cnt = counts[i]
        centers[i] = c_i
        dN_dlnp[i] = cnt / dlnp_i
        f[i] = cnt / (four_pi * c_i * c_i * dp_i)
    end
    return MomentumSpectrum{T}(ed, centers, counts, dN_dlnp, f)
end

function _bin_momentum_items(
        items::AbstractVector, extract, edges::AbstractVector,
        weights::Union{Nothing, AbstractVector{<:Real}}
    )
    T = float(promote_type(eltype(edges), isnothing(weights) ? eltype(edges) : eltype(weights)))
    ed = collect(T, edges)
    _is_strictly_increasing(ed) ||
        throw(ArgumentError("`edges` must have at least 2 strictly increasing values."))
    led = _log_edges(ed)
    nb = length(ed) - 1
    counts = zeros(T, nb)
    n = isnothing(weights) ? length(items) : min(length(items), length(weights))
    @inbounds for i in 1:n
        s = extract(items[i])
        idx = _find_bin_halfopen(led, s[4])
        if idx != 0
            counts[idx] += _weight_at(weights, i, T)
        end
    end
    return _spectrum_from_owned_counts(counts, ed)
end

"""
    momentum_spectrum(sol, edges; weights = nothing)

Compute a [`MomentumSpectrum`](@ref) from an `EnsembleSolution`, a [`SplittingResult`](@ref),
or a vector of 4- or 5-component states.
"""
function momentum_spectrum(
        states::AbstractVector, edges::AbstractVector;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_momentum_items(states, identity, edges, weights)
end

function momentum_spectrum(res::SplittingResult, edges::AbstractVector)
    return _bin_momentum_items(res.states, identity, edges, res.weights)
end

function momentum_spectrum(
        sim::EnsembleSolution, edges::AbstractVector;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_momentum_items(sim.u, _final_state, edges, weights)
end

function _bin_spatial_items(
        items::AbstractVector, extract, x_edges::AbstractVector,
        dim::Int, weights::Union{Nothing, AbstractVector{<:Real}}
    )
    dim in (1, 2, 3) || throw(ArgumentError("`dim` must be 1, 2, or 3; got $dim."))
    T = float(
        promote_type(eltype(x_edges), isnothing(weights) ? eltype(x_edges) : eltype(weights))
    )
    ed = collect(T, x_edges)
    nb = length(ed) - 1
    counts = zeros(T, nb)
    n = isnothing(weights) ? length(items) : min(length(items), length(weights))
    @inbounds for i in 1:n
        s = extract(items[i])
        idx = _find_bin_halfopen(ed, s[dim])
        if idx != 0
            counts[idx] += _weight_at(weights, i, T)
        end
    end
    centers = Vector{T}(undef, nb)
    density = Vector{T}(undef, nb)
    @inbounds for i in 1:nb
        e1 = ed[i]
        e2 = ed[i + 1]
        centers[i] = (e1 + e2) / 2
        density[i] = counts[i] / (e2 - e1)
    end
    return (; edges = ed, centers, counts, density)
end

"""
    spatial_density(sol, x_edges; dim = 1, weights = nothing)

Compute a 1D weighted spatial number-density histogram `dN / dx` along coordinate `dim ∈ 1:3`.
Returns `(; edges, centers, counts, density)`.
"""
function spatial_density(
        states::AbstractVector, x_edges::AbstractVector;
        dim::Int = 1, weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_spatial_items(states, identity, x_edges, dim, weights)
end

function spatial_density(res::SplittingResult, x_edges::AbstractVector; dim::Int = 1)
    return _bin_spatial_items(res.states, identity, x_edges, dim, res.weights)
end

function spatial_density(
        sim::EnsembleSolution, x_edges::AbstractVector;
        dim::Int = 1, weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_spatial_items(sim.u, _final_state, x_edges, dim, weights)
end

struct _StreamSpectrumOutput{T <: Real, WF}
    log_edges::Vector{T}
    weight_func::WF
end

function (of::_StreamSpectrumOutput{T})(sol, ctx) where {T}
    s = @inbounds sol.u[end]
    w = T(of.weight_func(sol, ctx))
    idx = _find_bin_halfopen(of.log_edges, @inbounds s[4])
    return ((idx, w), false)
end

struct _StreamSpectrumReduction{T <: Real}
    nb::Int
end

function (red::_StreamSpectrumReduction{T})(u, data, I) where {T}
    acc = isempty(u) ? zeros(T, red.nb) : u
    for (idx, w) in data
        if 1 <= idx <= red.nb
            @inbounds acc[idx] += w
        end
    end
    return (acc, false)
end

"""
    streaming_spectrum_ensemble(prob, edges; prob_func = (prob, ctx) -> prob, weight_func = (sol, ctx) -> 1.0)

Construct a `SciMLBase.EnsembleProblem` with a streaming `output_func` and `reduction`
that accumulates weighted momentum bin counts in O(1) memory per trajectory.
Convert the resulting `sim.u` vector to a [`MomentumSpectrum`](@ref) with
`spectrum_from_counts(sim.u, edges)`.
"""
function streaming_spectrum_ensemble(
        prob::SDEProblem, edges::AbstractVector;
        prob_func = (prob, ctx) -> prob,
        weight_func = (sol, ctx) -> 1.0
    )
    T = float(eltype(edges))
    ed = collect(T, edges)
    led = _log_edges(ed)
    nb = length(ed) - 1
    output_func = _StreamSpectrumOutput{T, typeof(weight_func)}(led, weight_func)
    reduction = _StreamSpectrumReduction{T}(nb)
    return EnsembleProblem(prob; prob_func, output_func, reduction, u_init = zeros(T, nb))
end

"""
    spectrum_from_counts(counts, edges)

Build a [`MomentumSpectrum`](@ref) from accumulated bin counts (e.g., from
[`streaming_spectrum_ensemble`](@ref)).
"""
function spectrum_from_counts(counts::AbstractVector, edges::AbstractVector)
    T = float(promote_type(eltype(counts), eltype(edges)))
    ed = collect(T, edges)
    c_vec = collect(T, counts)
    return _spectrum_from_owned_counts(c_vec, ed)
end

# --- Escaped-particle diagnostics ---

const _FACE_NAMES = ((:xmin, :xmax), (:ymin, :ymax), (:zmin, :zmax))

@inline function _escape_face_index(u, bounds::NTuple{N, Tuple{Real, Real}}) where {N}
    @inbounds for i in 1:N
        lo, hi = bounds[i]
        x = u[i]
        if x < lo
            return 2 * i - 1
        elseif x > hi
            return 2 * i
        end
    end
    return 0
end

"""
    escape_face(u, bounds) -> Symbol

Classify which boundary face of `bounds` (a 1-, 2-, or 3-tuple of `(lo, hi)` pairs) state
`u` exited through. Returns `:xmin`, `:xmax`, `:ymin`, `:ymax`, `:zmin`, `:zmax`, or
`:interior` if `u` lies inside all bounds.
"""
function escape_face(u, bounds::Tuple)
    n = length(bounds)
    @inbounds for i in 1:n
        lo, hi = bounds[i]
        x = u[i]
        if x < lo
            return _FACE_NAMES[i][1]
        elseif x > hi
            return _FACE_NAMES[i][2]
        end
    end
    return :interior
end

function _bin_escaped_items(
        items::AbstractVector, extract, bounds::Tuple, edges::AbstractVector,
        weights::Union{Nothing, AbstractVector{<:Real}}
    )
    b = _normalize_bounds(bounds)
    n = length(b)
    T = float(promote_type(eltype(edges), isnothing(weights) ? eltype(edges) : eltype(weights)))
    ed = collect(T, edges)
    _is_strictly_increasing(ed) ||
        throw(ArgumentError("`edges` must have at least 2 strictly increasing values."))
    led = _log_edges(ed)
    nb = length(ed) - 1
    nfaces = 2 * n
    mat = zeros(T, nb, nfaces)
    n_items = isnothing(weights) ? length(items) : min(length(items), length(weights))
    @inbounds for i in 1:n_items
        s = extract(items[i])
        fidx = _escape_face_index(s, b)
        if fidx != 0
            pidx = _find_bin_halfopen(led, s[4])
            if pidx != 0
                mat[pidx, fidx] += _weight_at(weights, i, T)
            end
        end
    end
    result = Dict{Symbol, MomentumSpectrum{T}}()
    sizehint!(result, nfaces)
    @inbounds for i in 1:n
        f1, f2 = _FACE_NAMES[i]
        result[f1] = _spectrum_from_owned_counts(mat[:, 2 * i - 1], copy(ed))
        result[f2] = _spectrum_from_owned_counts(mat[:, 2 * i], copy(ed))
    end
    return result
end

"""
    escaped_spectra(sol, bounds, edges; weights = nothing) -> Dict{Symbol, MomentumSpectrum}

Compute per-face [`MomentumSpectrum`](@ref) histograms for all particles that exited
`bounds` (e.g., via [`TerminateOutside`](@ref)). Keys are the active face symbols
(`:xmin`, `:xmax`, ...).
"""
function escaped_spectra(
        states::AbstractVector, bounds::Tuple, edges::AbstractVector;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_escaped_items(states, identity, bounds, edges, weights)
end

function escaped_spectra(res::SplittingResult, bounds::Tuple, edges::AbstractVector)
    return _bin_escaped_items(res.states, identity, bounds, edges, res.weights)
end

function escaped_spectra(
        sim::EnsembleSolution, bounds::Tuple, edges::AbstractVector;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_escaped_items(sim.u, _final_state, bounds, edges, weights)
end

struct _StreamEscapedOutput{N, TB <: Real, T <: Real, WF}
    bounds::NTuple{N, Tuple{TB, TB}}
    log_edges::Vector{T}
    weight_func::WF
end

function (of::_StreamEscapedOutput{N, TB, T})(sol, ctx) where {N, TB, T}
    u_end = @inbounds sol.u[end]
    fidx = _escape_face_index(u_end, of.bounds)
    if fidx == 0
        return ((0, 0, zero(T)), false)
    end
    pidx = _find_bin_halfopen(of.log_edges, @inbounds u_end[4])
    w = T(of.weight_func(sol, ctx))
    return ((pidx, fidx, w), false)
end

struct _StreamEscapedReduction{T <: Real}
    nb::Int
    nfaces::Int
end

function (red::_StreamEscapedReduction{T})(u, data, I) where {T}
    acc = isempty(u) ? zeros(T, red.nb, red.nfaces) : u
    for (pidx, fidx, w) in data
        if 1 <= pidx <= red.nb && 1 <= fidx <= red.nfaces
            @inbounds acc[pidx, fidx] += w
        end
    end
    return (acc, false)
end

"""
    streaming_escaped_ensemble(prob, bounds, edges; prob_func = (prob, ctx) -> prob, weight_func = (sol, ctx) -> 1.0)

Construct a `SciMLBase.EnsembleProblem` that accumulates escaped-particle momentum counts
per boundary face in O(1) memory per trajectory. The resulting `sim.u` is a `(nbins, 2*n)`
matrix whose columns correspond to `(:xmin, :xmax, ...)` in order.
"""
function streaming_escaped_ensemble(
        prob::SDEProblem, bounds::Tuple, edges::AbstractVector;
        prob_func = (prob, ctx) -> prob,
        weight_func = (sol, ctx) -> 1.0
    )
    b = _normalize_bounds(bounds)
    n = length(b)
    T = float(eltype(edges))
    ed = collect(T, edges)
    led = _log_edges(ed)
    nb = length(ed) - 1
    nfaces = 2 * n
    TB = typeof(b[1][1])
    output_func = _StreamEscapedOutput{n, TB, T, typeof(weight_func)}(b, led, weight_func)
    reduction = _StreamEscapedReduction{T}(nb, nfaces)
    return EnsembleProblem(
        prob; prob_func, output_func, reduction, u_init = zeros(T, nb, nfaces)
    )
end

# --- Multi-dimensional local phase-space distributions ---

"""
    LocalDistribution{N, T}

Multi-dimensional weighted particle distribution over 1D/2D/3D spatial bins, momentum bins,
and optional pitch-angle `μ` bins (for focused transport).

`counts` has axes `(spatial..., p)` when `mu_edges === nothing`, or `(spatial..., p, mu)`
when `mu_edges` is provided.
"""
struct LocalDistribution{N, T <: Real, SE, ME}
    spatial_edges::SE
    p_edges::Vector{T}
    mu_edges::ME
    counts::Array{T, N}
end

function _normalize_spatial_edges(spatial_edges, ::Type{T}) where {T}
    se_tup = spatial_edges isa Tuple ? spatial_edges : (spatial_edges,)
    n = length(se_tup)
    n in (1, 2, 3) ||
        throw(ArgumentError("`spatial_edges` must provide 1, 2, or 3 edge vectors."))
    eds = ntuple(
        i -> begin
            v = collect(T, se_tup[i])
            _is_strictly_increasing(v) ||
                throw(ArgumentError("Spatial edges must have >= 2 strictly increasing values."))
            v
        end,
        Val(n),
    )
    return eds
end

@inline function _accumulate_state!(
        counts::Array{T, ND}, s, w::T, se::NTuple{NS, Vector{T}},
        log_pe::Vector{T}, me::Union{Nothing, Vector{T}}
    ) where {ND, NS, T}
    ix = _find_bin(se[1], @inbounds s[1])
    ix == 0 && return nothing
    iy = NS >= 2 ? _find_bin(se[2], @inbounds s[2]) : 1
    iy == 0 && return nothing
    iz = NS == 3 ? _find_bin(se[3], @inbounds s[3]) : 1
    iz == 0 && return nothing
    pidx = _find_bin(log_pe, @inbounds s[4])
    pidx == 0 && return nothing

    if isnothing(me)
        @inbounds if NS == 1
            counts[ix, pidx] += w
        elseif NS == 2
            counts[ix, iy, pidx] += w
        else
            counts[ix, iy, iz, pidx] += w
        end
    else
        muidx = _find_bin(me, get_pitch_angle(s))
        muidx == 0 && return nothing
        @inbounds if NS == 1
            counts[ix, pidx, muidx] += w
        elseif NS == 2
            counts[ix, iy, pidx, muidx] += w
        else
            counts[ix, iy, iz, pidx, muidx] += w
        end
    end
    return nothing
end

function _bin_local_items(
        items::AbstractVector, extract, spatial_edges, p_edges::AbstractVector,
        mu_edges::Union{Nothing, AbstractVector},
        weights::Union{Nothing, AbstractVector{<:Real}}
    )
    T = float(
        promote_type(eltype(p_edges), isnothing(weights) ? eltype(p_edges) : eltype(weights))
    )
    se = _normalize_spatial_edges(spatial_edges, T)
    pe = collect(T, p_edges)
    _is_strictly_increasing(pe) ||
        throw(ArgumentError("`p_edges` must have >= 2 strictly increasing values."))
    log_pe = _log_edges(pe)
    me = if isnothing(mu_edges)
        nothing
    else
        v = collect(T, mu_edges)
        _is_strictly_increasing(v) ||
            throw(ArgumentError("`mu_edges` must have >= 2 strictly increasing values."))
        v
    end

    s_dims = map(v -> length(v) - 1, se)
    dims = isnothing(me) ?
        (s_dims..., length(pe) - 1) : (s_dims..., length(pe) - 1, length(me) - 1)
    counts = zeros(T, dims...)
    n = isnothing(weights) ? length(items) : min(length(items), length(weights))
    @inbounds for i in 1:n
        _accumulate_state!(counts, extract(items[i]), _weight_at(weights, i, T), se, log_pe, me)
    end
    return LocalDistribution(se, pe, me, counts)
end

"""
    local_distribution(sol, spatial_edges, p_edges; mu_edges = nothing, weights = nothing)

Bin states into a [`LocalDistribution`](@ref) over 1D/2D/3D `spatial_edges` (a single edge
vector or tuple of 1–3 edge vectors), momentum `p_edges`, and optional pitch-angle
`mu_edges`.
"""
function local_distribution(
        states::AbstractVector, spatial_edges, p_edges::AbstractVector;
        mu_edges::Union{Nothing, AbstractVector} = nothing,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_local_items(states, identity, spatial_edges, p_edges, mu_edges, weights)
end

function local_distribution(
        res::SplittingResult, spatial_edges, p_edges::AbstractVector;
        mu_edges::Union{Nothing, AbstractVector} = nothing
    )
    return _bin_local_items(
        res.states, identity, spatial_edges, p_edges, mu_edges, res.weights
    )
end

function local_distribution(
        sim::EnsembleSolution, spatial_edges, p_edges::AbstractVector;
        mu_edges::Union{Nothing, AbstractVector} = nothing,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _bin_local_items(sim.u, _final_state, spatial_edges, p_edges, mu_edges, weights)
end

struct _StreamDistOutput{T <: Real, WF}
    weight_func::WF
end

@inline function (of::_StreamDistOutput{T})(sol, ctx) where {T}
    return ((@inbounds(sol.u[end]), T(of.weight_func(sol, ctx))), false)
end

struct _StreamDistReduction{ND, NS, T <: Real, ME}
    dims::NTuple{ND, Int}
    se::NTuple{NS, Vector{T}}
    log_pe::Vector{T}
    me::ME
end

function (red::_StreamDistReduction{ND, NS, T})(u, data, I) where {ND, NS, T}
    acc = isempty(u) ? zeros(T, red.dims) : u
    for (s, w) in data
        _accumulate_state!(acc, s, w, red.se, red.log_pe, red.me)
    end
    return (acc, false)
end

struct _StreamSnapDistOutput{T <: Real, WF}
    ts::Vector{T}
    weight_func::WF
end

function (of::_StreamSnapDistOutput{T})(sol, ctx) where {T}
    w = T(of.weight_func(sol, ctx))
    snaps = [sol(t_s) for t_s in of.ts]
    return ((snaps, w), false)
end

struct _StreamSnapDistReduction{ND, NS, T <: Real, ME}
    dims::NTuple{ND, Int}
    se::NTuple{NS, Vector{T}}
    log_pe::Vector{T}
    me::ME
    nt::Int
end

function (red::_StreamSnapDistReduction{ND, NS, T})(u, data, I) where {ND, NS, T}
    acc = isempty(u) ? zeros(T, red.dims) : u
    se = red.se
    log_pe = red.log_pe
    me = red.me
    nt = red.nt
    for (snaps, w) in data
        @inbounds for k in 1:nt
            s = snaps[k]
            ix = _find_bin(se[1], s[1])
            ix == 0 && continue
            iy = NS >= 2 ? _find_bin(se[2], s[2]) : 1
            iy == 0 && continue
            iz = NS == 3 ? _find_bin(se[3], s[3]) : 1
            iz == 0 && continue
            pidx = _find_bin(log_pe, s[4])
            pidx == 0 && continue
            if isnothing(me)
                if NS == 1
                    acc[ix, pidx, k] += w
                elseif NS == 2
                    acc[ix, iy, pidx, k] += w
                else
                    acc[ix, iy, iz, pidx, k] += w
                end
            else
                muidx = _find_bin(me, get_pitch_angle(s))
                muidx == 0 && continue
                if NS == 1
                    acc[ix, pidx, muidx, k] += w
                elseif NS == 2
                    acc[ix, iy, pidx, muidx, k] += w
                else
                    acc[ix, iy, iz, pidx, muidx, k] += w
                end
            end
        end
    end
    return (acc, false)
end

"""
    streaming_distribution_ensemble(
        prob, spatial_edges, p_edges;
        mu_edges = nothing, saveat = nothing,
        prob_func = (prob, ctx) -> prob,
        weight_func = (sol, ctx) -> 1.0
    )

Construct an O(1)-memory streaming `EnsembleProblem` accumulating weighted counts into
`(spatial..., p[, mu])` (when `saveat === nothing`) or `(spatial..., p[, mu], n_snapshots)`
when `saveat` is a vector of snapshot times.
"""
function streaming_distribution_ensemble(
        prob::SDEProblem, spatial_edges, p_edges::AbstractVector;
        mu_edges::Union{Nothing, AbstractVector} = nothing,
        saveat::Union{Nothing, AbstractVector} = nothing,
        prob_func = (prob, ctx) -> prob,
        weight_func = (sol, ctx) -> 1.0
    )
    T = float(eltype(p_edges))
    se = _normalize_spatial_edges(spatial_edges, T)
    pe = collect(T, p_edges)
    log_pe = _log_edges(pe)
    me = isnothing(mu_edges) ? nothing : collect(T, mu_edges)
    s_dims = map(v -> length(v) - 1, se)
    base_dims = isnothing(me) ?
        (s_dims..., length(pe) - 1) : (s_dims..., length(pe) - 1, length(me) - 1)

    if isnothing(saveat)
        output_func = _StreamDistOutput{T, typeof(weight_func)}(weight_func)
        reduction = _StreamDistReduction(base_dims, se, log_pe, me)
        return EnsembleProblem(
            prob; prob_func, output_func, reduction, u_init = zeros(T, base_dims)
        )
    end

    ts = collect(T, saveat)
    nt = length(ts)
    full_dims = (base_dims..., nt)
    output_func = _StreamSnapDistOutput{T, typeof(weight_func)}(ts, weight_func)
    reduction = _StreamSnapDistReduction(full_dims, se, log_pe, me, nt)
    return EnsembleProblem(
        prob; prob_func, output_func, reduction, u_init = zeros(T, full_dims)
    )
end
