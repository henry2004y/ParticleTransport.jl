# Gridded field interpolation powered by FastInterpolations.jl.

"""
    FieldInterpolator3D{T} <: AbstractFieldInterpolator

Static 3D gridded vector-field interpolator backed by `FastInterpolations.jl`.
Construct with [`build_interpolator`](@ref).
"""
struct FieldInterpolator3D{T} <: AbstractFieldInterpolator
    itp::T
end

@inline @inbounds (fi::FieldInterpolator3D)(x) = fi.itp((x[1], x[2], x[3]))
@inline (fi::FieldInterpolator3D)(x, t) = fi(x)

@inline @inbounds function _value_and_jacobian(fi::FieldInterpolator3D, x, t)
    val, grads = value_gradient(fi.itp, (x[1], x[2], x[3]))
    return (val, hcat(grads[1], grads[2], grads[3]))
end

@inline @inbounds function _value_and_divergence(fi::FieldInterpolator3D, x, t, ::Val{D}) where {D}
    val, grads = value_gradient(fi.itp, (x[1], x[2], x[3]))
    div_val = if D == 1
        grads[1][1]
    elseif D == 2
        grads[1][1] + grads[2][2]
    else
        grads[1][1] + grads[2][2] + grads[3][3]
    end
    return (val, div_val)
end

@inline @inbounds function jacobian(fi::FieldInterpolator3D, x, t)
    grads = gradient(fi.itp, (x[1], x[2], x[3]))
    return hcat(grads[1], grads[2], grads[3])
end

@inline @inbounds function divergence(fi::FieldInterpolator3D, x, t, ::Val{D} = Val(3)) where {D}
    grads = gradient(fi.itp, (x[1], x[2], x[3]))
    if D == 1
        return grads[1][1]
    elseif D == 2
        return grads[1][1] + grads[2][2]
    else
        return grads[1][1] + grads[2][2] + grads[3][3]
    end
end

Adapt.adapt_structure(to, fi::FieldInterpolator3D) = FieldInterpolator3D(Adapt.adapt(to, fi.itp))

"""
    FieldInterpolator2D{T} <: AbstractFieldInterpolator

Static 2D gridded vector-field interpolator in `(x, y)` backed by `FastInterpolations.jl`.
Construct with [`build_interpolator`](@ref).
"""
struct FieldInterpolator2D{T} <: AbstractFieldInterpolator
    itp::T
end

@inline @inbounds (fi::FieldInterpolator2D)(x) = fi.itp((x[1], x[2]))
@inline (fi::FieldInterpolator2D)(x, t) = fi(x)

@inline @inbounds function _value_and_jacobian(fi::FieldInterpolator2D, x, t)
    val, grads = value_gradient(fi.itp, (x[1], x[2]))
    z = zero(grads[1])
    return (val, hcat(grads[1], grads[2], z))
end

@inline @inbounds function _value_and_divergence(fi::FieldInterpolator2D, x, t, ::Val{D}) where {D}
    val, grads = value_gradient(fi.itp, (x[1], x[2]))
    div_val = D == 1 ? grads[1][1] : grads[1][1] + grads[2][2]
    return (val, div_val)
end

@inline @inbounds function jacobian(fi::FieldInterpolator2D, x, t)
    grads = gradient(fi.itp, (x[1], x[2]))
    z = zero(grads[1])
    return hcat(grads[1], grads[2], z)
end

@inline @inbounds function divergence(fi::FieldInterpolator2D, x, t, ::Val{D} = Val(3)) where {D}
    grads = gradient(fi.itp, (x[1], x[2]))
    return D == 1 ? grads[1][1] : grads[1][1] + grads[2][2]
end

Adapt.adapt_structure(to, fi::FieldInterpolator2D) = FieldInterpolator2D(Adapt.adapt(to, fi.itp))

"""
    FieldInterpolator1D{T} <: AbstractFieldInterpolator

Static 1D gridded vector-field interpolator along coordinate axis `dir` backed by
`FastInterpolations.jl`. Construct with [`build_interpolator`](@ref).
"""
struct FieldInterpolator1D{T} <: AbstractFieldInterpolator
    itp::T
    dir::Int
end

@inline @inbounds (fi::FieldInterpolator1D)(x) = fi.itp(x[fi.dir])
@inline (fi::FieldInterpolator1D)(x, t) = fi(x)

@inline @inbounds function _value_and_jacobian(fi::FieldInterpolator1D, x, t)
    xd = x[fi.dir]
    val = fi.itp(xd)
    d = deriv1(fi.itp)(xd)
    z = zero(d)
    J = if fi.dir == 1
        hcat(d, z, z)
    elseif fi.dir == 2
        hcat(z, d, z)
    else
        hcat(z, z, d)
    end
    return (val, J)
end

@inline @inbounds function _value_and_divergence(fi::FieldInterpolator1D, x, t, ::Val{D}) where {D}
    xd = x[fi.dir]
    val = fi.itp(xd)
    if fi.dir <= D
        d = deriv1(fi.itp)(xd)
        return (val, d[fi.dir])
    end
    return (val, zero(eltype(val)))
end

@inline @inbounds function jacobian(fi::FieldInterpolator1D, x, t)
    d = deriv1(fi.itp)(x[fi.dir])
    z = zero(d)
    if fi.dir == 1
        return hcat(d, z, z)
    elseif fi.dir == 2
        return hcat(z, d, z)
    else
        return hcat(z, z, d)
    end
end

@inline @inbounds function divergence(fi::FieldInterpolator1D, x, t, ::Val{D} = Val(3)) where {D}
    if fi.dir <= D
        d = deriv1(fi.itp)(x[fi.dir])
        return d[fi.dir]
    end
    return zero(eltype(fi.itp(x[fi.dir])))
end

Adapt.adapt_structure(to, fi::FieldInterpolator1D) =
    FieldInterpolator1D(Adapt.adapt(to, fi.itp), fi.dir)

"""
    LazyTimeInterpolator(times, fields)

Linearly interpolate between a sequence of static field snapshots `fields` sampled at
strictly increasing `times`.
"""
struct LazyTimeInterpolator{T <: AbstractVector, F <: AbstractVector} <: AbstractField{true}
    times::T
    fields::F
    function LazyTimeInterpolator(times::T, fields::F) where {T <: AbstractVector, F <: AbstractVector}
        length(times) == length(fields) ||
            throw(ArgumentError("`times` and `fields` must have the same length."))
        length(times) >= 2 ||
            throw(ArgumentError("At least two time snapshots are required."))
        _is_strictly_increasing(times) ||
            throw(ArgumentError("`times` must be strictly increasing."))
        return new{T, F}(times, fields)
    end
end

@inline function _time_bracket(times, t)
    n = length(times)
    Tα = float(promote_type(eltype(times), typeof(t)))
    if t <= @inbounds times[1]
        return 1, 1, zero(Tα)
    elseif t >= @inbounds times[n]
        return n, n, zero(Tα)
    end
    idx = clamp(searchsortedlast(times, t), 1, n - 1)
    @inbounds α = Tα(t - times[idx]) / Tα(times[idx + 1] - times[idx])
    return idx, idx + 1, α
end

@inline function (lti::LazyTimeInterpolator)(x, t)
    i1, i2, α = _time_bracket(lti.times, t)
    f1 = SVector{3}(@inbounds lti.fields[i1](x, t))
    if i1 == i2
        return one(α) * f1
    end
    f2 = SVector{3}(@inbounds lti.fields[i2](x, t))
    return (one(α) - α) * f1 + α * f2
end

@inline function _value_and_jacobian(lti::LazyTimeInterpolator, x, t)
    i1, i2, α = _time_bracket(lti.times, t)
    f1, J1 = _value_and_jacobian(@inbounds(lti.fields[i1]), x, t)
    if i1 == i2
        return (one(α) * f1, one(α) * J1)
    end
    f2, J2 = _value_and_jacobian(@inbounds(lti.fields[i2]), x, t)
    om = one(α) - α
    return (om * f1 + α * f2, om * J1 + α * J2)
end

@inline function _value_and_divergence(lti::LazyTimeInterpolator, x, t, ::Val{D}) where {D}
    i1, i2, α = _time_bracket(lti.times, t)
    f1, d1 = _value_and_divergence(@inbounds(lti.fields[i1]), x, t, Val(D))
    if i1 == i2
        return (one(α) * f1, one(α) * d1)
    end
    f2, d2 = _value_and_divergence(@inbounds(lti.fields[i2]), x, t, Val(D))
    om = one(α) - α
    return (om * f1 + α * f2, om * d1 + α * d2)
end

@inline function jacobian(lti::LazyTimeInterpolator, x, t)
    i1, i2, α = _time_bracket(lti.times, t)
    J1 = jacobian(@inbounds(lti.fields[i1]), x, t)
    if i1 == i2
        return one(α) * J1
    end
    J2 = jacobian(@inbounds(lti.fields[i2]), x, t)
    return (one(α) - α) * J1 + α * J2
end

@inline function divergence(lti::LazyTimeInterpolator, x, t, ::Val{D} = Val(3)) where {D}
    i1, i2, α = _time_bracket(lti.times, t)
    d1 = divergence(@inbounds(lti.fields[i1]), x, t, Val(D))
    if i1 == i2
        return one(α) * d1
    end
    d2 = divergence(@inbounds(lti.fields[i2]), x, t, Val(D))
    return (one(α) - α) * d1 + α * d2
end

Adapt.adapt_structure(to, lti::LazyTimeInterpolator) =
    LazyTimeInterpolator(Adapt.adapt(to, lti.times), Adapt.adapt(to, lti.fields))

function _as_svector_array(A::AbstractArray{<:SVector{3}})
    return A
end

function _as_svector_array(A::AbstractArray{T}) where {T <: Real}
    size(A, 1) == 3 || throw(
        ArgumentError("Leading dimension of a real vector-field array must be 3; got $(size(A, 1)).")
    )
    A_dense = A isa Array ? A : Array(A)
    return reinterpret(reshape, SVector{3, T}, A_dense)
end

function _build_fast_itp(grids, A_sv, order, bc_or_extrap)
    axes_t = grids isa Tuple ? grids : (grids,)
    for g in axes_t
        all(isfinite, g) && _is_strictly_increasing(g) ||
            throw(ArgumentError("Grid nodes must be finite and strictly increasing."))
    end
    policies = bc_or_extrap isa Tuple ? bc_or_extrap : map(Returns(bc_or_extrap), axes_t)
    length(policies) == length(axes_t) ||
        throw(ArgumentError("Provide one boundary/extrapolation policy per grid axis."))
    policies = map(policies) do policy
        if policy isa FillExtrap && policy.fill_value isa Number
            ET = eltype(A_sv)
            val = ET(ntuple(_ -> policy.fill_value, 3))
            return FillExtrap(val)
        end
        return policy
    end
    bcs = map(p -> p isa AbstractExtrap ? NoBC() : p, policies)
    extrap = map(p -> p isa AbstractExtrap ? p : NoExtrap(), policies)
    bc_val = grids isa Tuple ? bcs : only(bcs)
    extrap_val = grids isa Tuple ? extrap : only(extrap)

    if order == 1
        return linear_interp(grids, A_sv; bc = bc_val, extrap = extrap_val)
    elseif order == 3
        return cardinal_interp(grids, A_sv; bc = bc_val, extrap = extrap_val)
    elseif order == 0
        return constant_interp(grids, A_sv; bc = bc_val, extrap = extrap_val)
    else
        throw(ArgumentError("Unsupported interpolation order $order; expected 0, 1, or 3."))
    end
end

"""
    build_interpolator(A, grids; order = 1, bc = ClampExtrap(), dir = 1)

Construct a 1D, 2D, or 3D vector-field interpolator from array `A` and grid(s) `grids`.
`A` may be an array of `SVector{3}` or a real array with leading dimension `3`.
"""
Base.@constprop :aggressive function build_interpolator(
        A::AbstractArray, grids;
        order::Int = 1, bc = ClampExtrap(), dir::Int = 1
    )
    A_sv = _as_svector_array(A)
    nd = grids isa Tuple ? length(grids) : 1
    ndims(A_sv) == nd || throw(
        ArgumentError("Field array has $(ndims(A_sv)) spatial dimensions but $nd grid axes were given.")
    )
    if nd == 1
        g = grids isa Tuple ? only(grids) : grids
        itp = _build_fast_itp(g, A_sv, order, bc)
        return FieldInterpolator1D(itp, dir)
    elseif nd == 2
        itp = _build_fast_itp(grids, A_sv, order, bc)
        return FieldInterpolator2D(itp)
    elseif nd == 3
        itp = _build_fast_itp(grids, A_sv, order, bc)
        return FieldInterpolator3D(itp)
    else
        throw(ArgumentError("Only 1D, 2D, and 3D grids are supported; got $nd."))
    end
end
