# Composable SciML callbacks for spatial, momentum, and pitch-angle boundary conditions.

@inline _set_component(u::SVector, i::Int, val) = Base.setindex(u, val, i)
@inline function _set_component(u::AbstractVector, i::Int, val)
    @inbounds u[i] = val
    return u
end

function _normalize_bounds(bounds::Tuple)
    n = length(bounds)
    n in (1, 2, 3) || throw(ArgumentError("`bounds` must have 1, 2, or 3 (lo, hi) pairs."))
    T = float(promote_type(map(b -> promote_type(typeof(b[1]), typeof(b[2])), bounds)...))
    return ntuple(i -> (T(bounds[i][1]), T(bounds[i][2])), Val(n))
end

struct _OutsideCondition{N, T <: Real}
    bounds::NTuple{N, Tuple{T, T}}
end

@inline function (c::_OutsideCondition{N})(u, t, integrator) where {N}
    @inbounds for i in 1:N
        lo, hi = c.bounds[i]
        (u[i] < lo || u[i] > hi) && return true
    end
    return false
end

struct _TerminateAffect end

@inline function (::_TerminateAffect)(integrator)
    terminate!(integrator)
    return nothing
end

struct _PeriodicCondition{N, T <: Real}
    bounds::NTuple{N, Tuple{T, T}}
end

@inline function (c::_PeriodicCondition{N})(u, t, integrator) where {N}
    @inbounds for i in 1:N
        lo, hi = c.bounds[i]
        (u[i] < lo || u[i] >= hi) && return true
    end
    return false
end

struct _PeriodicAffect{N, T <: Real}
    bounds::NTuple{N, Tuple{T, T}}
end

function (a::_PeriodicAffect{N})(integrator) where {N}
    u = integrator.u
    U = eltype(u)
    @inbounds for i in 1:N
        lo, hi = a.bounds[i]
        if u[i] < lo || u[i] >= hi
            L = hi - lo
            u = _set_component(u, i, U(lo + mod(u[i] - lo, L)))
        end
    end
    integrator.u = u
    return nothing
end

struct _ReflectingCondition{N, T <: Real}
    bounds::NTuple{N, Tuple{T, T}}
end

@inline function (c::_ReflectingCondition{N})(u, t, integrator) where {N}
    @inbounds for i in 1:N
        lo, hi = c.bounds[i]
        (u[i] < lo || u[i] > hi) && return true
    end
    return false
end

struct _ReflectingAffect{N, T <: Real}
    bounds::NTuple{N, Tuple{T, T}}
end

function (a::_ReflectingAffect{N})(integrator) where {N}
    u = integrator.u
    U = eltype(u)
    @inbounds for i in 1:N
        lo, hi = a.bounds[i]
        x = u[i]
        if x < lo || x > hi
            L = hi - lo
            # Fold into [0, 2L) then reflect [L, 2L) back into [0, L]
            r = mod(x - lo, 2 * L)
            x_ref = clamp(r <= L ? lo + r : hi - (r - L), lo, hi)
            u = _set_component(u, i, U(x_ref))
        end
    end
    integrator.u = u
    return nothing
end

struct _MomentumCondition{T <: Real}
    ymin::T
    ymax::T
end

@inline (c::_MomentumCondition)(u, t, integrator) = @inbounds(u[4] < c.ymin || u[4] > c.ymax)

struct _MomentumAffect{T <: Real}
    ymin::T
    ymax::T
    do_terminate::Bool
end

function (a::_MomentumAffect)(integrator)
    if a.do_terminate
        terminate!(integrator)
        return nothing
    end
    u = integrator.u
    U = eltype(u)
    y = @inbounds u[4]
    if y < a.ymin
        y = 2 * a.ymin - y
    elseif y > a.ymax
        y = 2 * a.ymax - y
    end
    integrator.u = _set_component(u, 4, U(clamp(y, a.ymin, a.ymax)))
    return nothing
end

struct _PitchAngleCondition end

@inline (::_PitchAngleCondition)(u, t, integrator) =
    @inbounds(u[5] < -one(u[5]) || u[5] > one(u[5]))

struct _PitchAngleAffect end

function (::_PitchAngleAffect)(integrator)
    u = integrator.u
    mu = @inbounds u[5]
    T = typeof(mu)
    # Fold into [0, 4) relative to -1, then reflect [2, 4) back into [-1, 1]
    r = mod(mu + one(T), T(4))
    mu_ref = clamp(r <= T(2) ? -one(T) + r : T(3) - r, -one(T), one(T))
    integrator.u = _set_component(u, 5, mu_ref)
    return nothing
end

"""
    TerminateOutside(bounds; save_positions = (false, false))

Return a `DiscreteCallback` that terminates a trajectory when any active spatial coordinate
leaves `bounds`, specified as a tuple of `(lo, hi)` pairs (length 1, 2, or 3).
"""
function TerminateOutside(bounds::Tuple; save_positions = (false, false))
    b = _normalize_bounds(bounds)
    return DiscreteCallback(_OutsideCondition(b), _TerminateAffect(); save_positions)
end

"""
    PeriodicBoundary(bounds; save_positions = (false, true))

Return a `DiscreteCallback` that wraps spatial coordinates periodically into `bounds`
(a tuple of `(lo, hi)` pairs of length 1, 2, or 3).
"""
function PeriodicBoundary(bounds::Tuple; save_positions = (false, true))
    b = _normalize_bounds(bounds)
    return DiscreteCallback(_PeriodicCondition(b), _PeriodicAffect(b); save_positions)
end

"""
    ReflectingBoundary(bounds; save_positions = (false, true))

Return a `DiscreteCallback` that reflects spatial coordinates across `bounds`
(a tuple of `(lo, hi)` pairs of length 1, 2, or 3).
"""
function ReflectingBoundary(bounds::Tuple; save_positions = (false, true))
    b = _normalize_bounds(bounds)
    return DiscreteCallback(_ReflectingCondition(b), _ReflectingAffect(b); save_positions)
end

"""
    MomentumBounds(; pmin = 0.0, pmax = Inf, action = :terminate, save_positions = (false, true))

Return a `DiscreteCallback` enforcing momentum bounds `pmin <= exp(u[4]) <= pmax`.
`action` may be `:terminate` (stop trajectory) or `:reflect` (reflect `ln p` at the boundary).
"""
function MomentumBounds(;
        pmin::Real = 0.0, pmax::Real = Inf, action::Symbol = :terminate,
        save_positions = (false, true)
    )
    pmin >= zero(pmin) || throw(ArgumentError("pmin must be non-negative."))
    pmax > pmin || throw(ArgumentError("pmax must exceed pmin."))
    action in (:terminate, :reflect) ||
        throw(ArgumentError("`action` must be `:terminate` or `:reflect`; got :$action."))

    T = float(promote_type(typeof(pmin), typeof(pmax)))
    ymin = pmin == zero(pmin) ? T(-Inf) : log(T(pmin))
    ymax = isinf(pmax) ? T(Inf) : log(T(pmax))
    cond = _MomentumCondition(ymin, ymax)
    aff = _MomentumAffect(ymin, ymax, action === :terminate)
    return DiscreteCallback(cond, aff; save_positions)
end

"""
    PitchAngleBounds(; save_positions = (false, false))

Return a `DiscreteCallback` reflecting pitch-angle cosine `u[5] = μ` back into `[-1, 1]`
when a finite SDE step overshoots `|μ| > 1` in focused transport simulations.
"""
function PitchAngleBounds(; save_positions = (false, false))
    return DiscreteCallback(_PitchAngleCondition(), _PitchAngleAffect(); save_positions)
end
