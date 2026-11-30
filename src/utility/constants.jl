# Physical constants and relativistic momentum/energy conversions.

"""
    c

Speed of light in vacuum (SI, m/s), re-exported from `PlasmaPopulations.C_SI`.
"""
const c = C_SI

"""
    eV

Elementary charge / electron-volt conversion factor (SI, J/eV), from `PlasmaPopulations.E_SI`.
"""
const eV = E_SI

@inline _primal(x) = x
@inline _primal(x::ForwardDiff.Dual) = _primal(ForwardDiff.value(x))

# AD-safe square root: checks primal > 0 so Dual(0, dv) avoids Inf/NaN derivatives.
@inline function _safe_sqrt(x)
    xf = float(x)
    p = _primal(xf)
    return p > zero(p) ? sqrt(xf) : zero(xf)
end

@inline function _is_zero_vec(v)
    @inbounds return iszero(_primal(v[1])) && iszero(_primal(v[2])) && iszero(_primal(v[3]))
end

function _is_strictly_increasing(v::AbstractVector)
    n = length(v)
    n >= 2 || return false
    @inbounds for i in 1:(n - 1)
        v[i + 1] > v[i] || return false
    end
    return true
end

"""
    make_state(x, p)
    make_state(x, p, mu)

Construct a 4-component Parker SDE state `SVector{4}(x[1], x[2], x[3], log(p))`, or a
5-component Focused Transport SDE state `SVector{5}(x[1], x[2], x[3], log(p), mu)` with
pitch-angle cosine `mu ∈ [-1, 1]`.
"""
@inline function make_state(x::AbstractVector, p::Real)
    p > zero(p) || throw(ArgumentError("Momentum p must be positive; got $p."))
    T = float(promote_type(eltype(x), typeof(p)))
    return SVector{4, T}(x[1], x[2], x[3], log(T(p)))
end

@inline function make_state(x::Real, p::Real)
    p > zero(p) || throw(ArgumentError("Momentum p must be positive; got $p."))
    T = float(promote_type(typeof(x), typeof(p)))
    return SVector{4, T}(x, zero(T), zero(T), log(T(p)))
end

@inline function make_state(x::AbstractVector, p::Real, mu::Real)
    p > zero(p) || throw(ArgumentError("Momentum p must be positive; got $p."))
    abs(mu) <= one(mu) ||
        throw(ArgumentError("Pitch-angle cosine mu must lie in [-1, 1]; got $mu."))
    T = float(promote_type(eltype(x), typeof(p), typeof(mu)))
    return SVector{5, T}(x[1], x[2], x[3], log(T(p)), mu)
end

@inline function make_state(x::Real, p::Real, mu::Real)
    p > zero(p) || throw(ArgumentError("Momentum p must be positive; got $p."))
    abs(mu) <= one(mu) ||
        throw(ArgumentError("Pitch-angle cosine mu must lie in [-1, 1]; got $mu."))
    T = float(promote_type(typeof(x), typeof(p), typeof(mu)))
    return SVector{5, T}(x, zero(T), zero(T), log(T(p)), mu)
end

"""
    get_position(u)

Extract the 3D spatial position `SVector{3}(u[1], u[2], u[3])` from a transport state.
"""
@inline get_position(u) = @inbounds SVector{3}(u[1], u[2], u[3])

"""
    get_momentum(u)

Extract the momentum `p = exp(u[4])` from a transport state.
"""
@inline get_momentum(u) = @inbounds exp(u[4])

"""
    get_pitch_angle(u)

Extract the pitch-angle cosine `μ = u[5]` from a 5-component focused transport state.
"""
@inline get_pitch_angle(u) = @inbounds u[5]

"""
    momentum2velocity(p, m, c_light = c)

Convert momentum magnitude `p` to speed `v`. Set `c_light = Inf` for non-relativistic kinematics.
"""
@inline function momentum2velocity(p::Real, m::Real, c_light::Real = c)
    T = float(promote_type(typeof(p), typeof(m), typeof(c_light)))
    pm = T(p) / T(m)
    if isinf(c_light)
        return pm
    end
    pmc = pm / T(c_light)
    return pm / sqrt(one(T) + pmc * pmc)
end

# Logarithmic derivative d(ln v) / d(ln p) = 1 / γ_L² (1 in the non-relativistic limit).
@inline function _dln_v_dln_p(p::Real, m::Real, c_light::Real = c)
    T = float(promote_type(typeof(p), typeof(m), typeof(c_light)))
    if isinf(c_light)
        return one(T)
    end
    pmc = T(p) / (T(m) * T(c_light))
    return inv(one(T) + pmc * pmc)
end

"""
    momentum2energy(p, m, c_light = c)

Convert momentum magnitude `p` to kinetic energy `E_k`. Uses a cancellation-free formula
valid from non-relativistic (`p ≪ m*c`) to ultra-relativistic (`p ≫ m*c`) regimes.
"""
@inline function momentum2energy(p::Real, m::Real, c_light::Real = c)
    T = float(promote_type(typeof(p), typeof(m), typeof(c_light)))
    pt = T(p)
    mt = T(m)
    if isinf(c_light)
        return (pt * pt) / (2 * mt)
    end
    pmc = pt / (mt * T(c_light))
    return (pt * pt) / (mt * (sqrt(one(T) + pmc * pmc) + one(T)))
end

"""
    energy2momentum(E, m, c_light = c)

Convert kinetic energy `E` to momentum magnitude `p`.
"""
@inline function energy2momentum(E::Real, m::Real, c_light::Real = c)
    E >= zero(E) || throw(ArgumentError("Kinetic energy E must be non-negative; got $E."))
    T = float(promote_type(typeof(E), typeof(m), typeof(c_light)))
    Et = T(E)
    mt = T(m)
    if isinf(c_light)
        return _safe_sqrt(2 * mt * Et)
    end
    ct = T(c_light)
    return _safe_sqrt(Et * (Et + 2 * mt * ct * ct)) / ct
end

"""
    get_energy(u, param::AbstractTransportParams)
    get_energy(u, m, c_light = c)

Extract kinetic energy from a transport state `u`.
"""
@inline get_energy(u, p::AbstractTransportParams) = momentum2energy(get_momentum(u), p.m, p.c)
@inline get_energy(u, m::Real, c_light::Real = c) = momentum2energy(get_momentum(u), m, c_light)
