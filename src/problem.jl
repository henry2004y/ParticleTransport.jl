# SciMLBase.SDEProblem constructors for Parker and Focused transport.

@inline _tspan_eltype(t::Integer) = Union{}
@inline _tspan_eltype(t::Real) = float(typeof(t))

@inline function _problem_eltype(::Type{T}, tspan, param::AbstractTransportParams) where {T}
    return promote_type(
        float(T), _param_eltype(param), _tspan_eltype(tspan[1]), _tspan_eltype(tspan[2])
    )
end

"""
    TransportProblem(u0, tspan, param::TransportParams; kwargs...)
    TransportProblem(u0, tspan, param::FocusedTransportParams; kwargs...)

Construct a standard `SciMLBase.SDEProblem` for Parker's transport equation (4-component
state `(x, y, z, ln p)`) or the Focused Transport Equation (5-component state
`(x, y, z, ln p, μ)`).

- When `u0` is an `SVector`, builds an out-of-place `SDEProblem{false}`.
- When `u0` is a mutable `AbstractVector`, builds an in-place `SDEProblem{true}`.

Additional keyword arguments are forwarded directly to `SciMLBase.SDEProblem`.
"""
function TransportProblem(
        u0::SVector{4, T}, tspan, param::TransportParams;
        noise_rate_prototype = nothing,
        kwargs...
    ) where {T <: Real}
    Tp = _problem_eltype(T, tspan, param)
    u0_f = SVector{4, Tp}(u0)
    nrp = isnothing(noise_rate_prototype) ? zero(SMatrix{4, 4, Tp}) : noise_rate_prototype
    return SDEProblem{false}(
        parker_drift, parker_diffusion, u0_f, tspan, param;
        noise_rate_prototype = nrp, kwargs...
    )
end

function TransportProblem(
        u0::AbstractVector{T}, tspan, param::TransportParams;
        noise_rate_prototype = nothing,
        kwargs...
    ) where {T <: Real}
    length(u0) == 4 || throw(
        ArgumentError(
            "Initial state `u0` must have length 4: (x, y, z, ln p); got $(length(u0))."
        )
    )
    Tp = _problem_eltype(T, tspan, param)
    u0_vec = collect(Tp, u0)
    nrp = isnothing(noise_rate_prototype) ? zeros(Tp, 4, 4) : noise_rate_prototype
    return SDEProblem{true}(
        parker_drift!, parker_diffusion!, u0_vec, tspan, param;
        noise_rate_prototype = nrp, kwargs...
    )
end

function TransportProblem(
        u0::SVector{5, T}, tspan, param::FocusedTransportParams;
        noise_rate_prototype = nothing,
        kwargs...
    ) where {T <: Real}
    Tp = _problem_eltype(T, tspan, param)
    u0_f = SVector{5, Tp}(u0)
    nrp = isnothing(noise_rate_prototype) ? zero(SMatrix{5, 5, Tp}) : noise_rate_prototype
    return SDEProblem{false}(
        focused_drift, focused_diffusion, u0_f, tspan, param;
        noise_rate_prototype = nrp, kwargs...
    )
end

function TransportProblem(
        u0::AbstractVector{T}, tspan, param::FocusedTransportParams;
        noise_rate_prototype = nothing,
        kwargs...
    ) where {T <: Real}
    length(u0) == 5 || throw(
        ArgumentError(
            "Initial state `u0` must have length 5: (x, y, z, ln p, μ); got $(length(u0))."
        )
    )
    Tp = _problem_eltype(T, tspan, param)
    u0_vec = collect(Tp, u0)
    nrp = isnothing(noise_rate_prototype) ? zeros(Tp, 5, 5) : noise_rate_prototype
    return SDEProblem{true}(
        focused_drift!, focused_diffusion!, u0_vec, tspan, param;
        noise_rate_prototype = nrp, kwargs...
    )
end
