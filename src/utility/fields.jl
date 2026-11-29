# Field wrappers and spatial differential operators.

"""
    ZeroField <: AbstractField{false}

A zero 3-vector field whose value and derivatives are identically zero.
"""
struct ZeroField <: AbstractField{false} end

@inline (::ZeroField)(x::AbstractVector{T}) where {T} = zero(SVector{3, T})
@inline (::ZeroField)(x::AbstractVector{T}, t) where {T} = zero(SVector{3, T})

Adapt.adapt_structure(to, f::ZeroField) = f

"""
    is_time_dependent(f)

Return `true` if field `f` accepts `(x, t)`, `false` if it is static `f(x)`.
"""
is_time_dependent(f) = applicable(f, SVector(0.0, 0.0, 0.0), 0.0)
is_time_dependent(::AbstractField{itd}) where {itd} = itd
is_time_dependent(::AbstractFieldInterpolator) = false

"""
    Field(f; time_dependent = is_time_dependent(f))

Wrap a callable `f(x)` or `f(x, t)` as an `AbstractField`.
"""
struct Field{itd, F} <: AbstractField{itd}
    f::F
    function Field{itd, F}(f::F) where {itd, F}
        itd isa Bool || throw(ArgumentError("itd must be a Bool."))
        return new{itd, F}(f)
    end
end

Field(f; time_dependent::Bool = is_time_dependent(f)) =
    Field{time_dependent, typeof(f)}(f)

@inline (f::Field{true})(x, t) = SVector{3}(f.f(x, t))
@inline function (f::Field{true})(x)
    throw(ArgumentError("Time-dependent field requires a time argument `t`."))
end
@inline (f::Field{false})(x, t) = SVector{3}(f.f(x))
@inline (f::Field{false})(x) = SVector{3}(f.f(x))

function Adapt.adapt_structure(to, f::Field{itd}) where {itd}
    f_a = Adapt.adapt(to, f.f)
    return Field{itd, typeof(f_a)}(f_a)
end

prepare_field(f; kwargs...) = Field(f; kwargs...)
prepare_field(f::AbstractField; kwargs...) = f
prepare_field(f::AbstractFieldInterpolator; kwargs...) = f
prepare_field(::Nothing; kwargs...) = ZeroField()

@inline _eval_field_raw(f::Field{false}, x, t) = SVector{3}(f.f(x))
@inline _eval_field_raw(f::Field{true}, x, t) = SVector{3}(f.f(x, t))
@inline _eval_field_raw(f, x, t) = SVector{3}(f(x, t))

# Single-pass value + 3×3 spatial Jacobian via ForwardDiff.Dual with tag hygiene for nested AD.
@inline function _value_and_jacobian(::ZeroField, x::AbstractVector{T}, t) where {T}
    Tf = float(T)
    return (zero(SVector{3, Tf}), zero(SMatrix{3, 3, Tf}))
end

@inline function _value_and_jacobian(f, x, t)
    xv = float.(SVector{3}(x))
    T = eltype(xv)
    Tag = typeof(ForwardDiff.Tag(f, promote_type(T, typeof(t))))
    z = zero(T)
    o = one(T)
    xd = @inbounds SVector{3}(
        ForwardDiff.Dual{Tag}(xv[1], o, z, z),
        ForwardDiff.Dual{Tag}(xv[2], z, o, z),
        ForwardDiff.Dual{Tag}(xv[3], z, z, o),
    )
    res = _eval_field_raw(f, xd, t)
    @inbounds begin
        val = SVector{3}(
            ForwardDiff.value(Tag, res[1]),
            ForwardDiff.value(Tag, res[2]),
            ForwardDiff.value(Tag, res[3]),
        )
        J = SMatrix{3, 3}(
            ForwardDiff.partials(Tag, res[1], 1),
            ForwardDiff.partials(Tag, res[2], 1),
            ForwardDiff.partials(Tag, res[3], 1),
            ForwardDiff.partials(Tag, res[1], 2),
            ForwardDiff.partials(Tag, res[2], 2),
            ForwardDiff.partials(Tag, res[3], 2),
            ForwardDiff.partials(Tag, res[1], 3),
            ForwardDiff.partials(Tag, res[2], 3),
            ForwardDiff.partials(Tag, res[3], 3),
        )
        return (val, J)
    end
end

# Single-pass value + D-dimensional spatial divergence (avoids unused dual partials in 1D/2D).
@inline function _value_and_divergence(
        ::ZeroField, x::AbstractVector{T}, t, ::Val{D} = Val(3)
    ) where {T, D}
    Tf = float(T)
    return (zero(SVector{3, Tf}), zero(Tf))
end

@inline function _value_and_divergence(f, x, t, ::Val{D}) where {D}
    return if D == 1
        xv = float.(SVector{3}(x))
        T = eltype(xv)
        Tag = typeof(ForwardDiff.Tag(f, promote_type(T, typeof(t))))
        z = zero(T)
        xd = @inbounds SVector{3}(
            ForwardDiff.Dual{Tag}(xv[1], one(T)),
            ForwardDiff.Dual{Tag}(xv[2], z),
            ForwardDiff.Dual{Tag}(xv[3], z),
        )
        res = _eval_field_raw(f, xd, t)
        @inbounds begin
            val = SVector{3}(
                ForwardDiff.value(Tag, res[1]),
                ForwardDiff.value(Tag, res[2]),
                ForwardDiff.value(Tag, res[3]),
            )
            return (val, ForwardDiff.partials(Tag, res[1], 1))
        end
    elseif D == 2
        xv = float.(SVector{3}(x))
        T = eltype(xv)
        Tag = typeof(ForwardDiff.Tag(f, promote_type(T, typeof(t))))
        z = zero(T)
        o = one(T)
        xd = @inbounds SVector{3}(
            ForwardDiff.Dual{Tag}(xv[1], o, z),
            ForwardDiff.Dual{Tag}(xv[2], z, o),
            ForwardDiff.Dual{Tag}(xv[3], z, z),
        )
        res = _eval_field_raw(f, xd, t)
        @inbounds begin
            val = SVector{3}(
                ForwardDiff.value(Tag, res[1]),
                ForwardDiff.value(Tag, res[2]),
                ForwardDiff.value(Tag, res[3]),
            )
            div_val = ForwardDiff.partials(Tag, res[1], 1) +
                ForwardDiff.partials(Tag, res[2], 2)
            return (val, div_val)
        end
    else
        val, J = _value_and_jacobian(f, x, t)
        @inbounds return (val, J[1, 1] + J[2, 2] + J[3, 3])
    end
end

"""
    jacobian(f, x, t)

Compute the 3×3 spatial Jacobian `J[i, j] = ∂f_i / ∂x_j` of vector field `f` at `(x, t)`.
"""
@inline jacobian(::ZeroField, x::AbstractVector{T}, t) where {T} = zero(SMatrix{3, 3, float(T)})

@inline function jacobian(f, x, t)
    return _value_and_jacobian(f, x, t)[2]
end

"""
    divergence(f, x, t, ::Val{D} = Val(3))

Compute the spatial divergence `∑_{i=1}^D ∂f_i / ∂x_i` of field `f` at `(x, t)`.
"""
@inline divergence(::ZeroField, x::AbstractVector{T}, t, ::Val{D} = Val(3)) where {T, D} =
    zero(float(T))

@inline function divergence(f, x, t, ::Val{D} = Val(3)) where {D}
    return _value_and_divergence(f, x, t, Val(D))[2]
end

@inline function _curl_b_over_b2(B, J)
    T = promote_type(eltype(B), eltype(J))
    _is_zero_vec(B) && return zero(SVector{3, T})
    B2 = dot(B, B)
    B2 > zero(B2) || return zero(SVector{3, T})
    invB2 = inv(B2)
    two_invB4 = 2 * invB2 * invB2
    # ∂(B_i / B²)/∂x_j = J[i,j]/B² - 2 B_i (B ⋅ J[:,j]) / B⁴
    @inbounds begin
        bdot_j1 = B[1] * J[1, 1] + B[2] * J[2, 1] + B[3] * J[3, 1]
        bdot_j2 = B[1] * J[1, 2] + B[2] * J[2, 2] + B[3] * J[3, 2]
        bdot_j3 = B[1] * J[1, 3] + B[2] * J[2, 3] + B[3] * J[3, 3]

        dg3_dx2 = J[3, 2] * invB2 - two_invB4 * B[3] * bdot_j2
        dg2_dx3 = J[2, 3] * invB2 - two_invB4 * B[2] * bdot_j3

        dg1_dx3 = J[1, 3] * invB2 - two_invB4 * B[1] * bdot_j3
        dg3_dx1 = J[3, 1] * invB2 - two_invB4 * B[3] * bdot_j1

        dg2_dx1 = J[2, 1] * invB2 - two_invB4 * B[2] * bdot_j1
        dg1_dx2 = J[1, 2] * invB2 - two_invB4 * B[1] * bdot_j2

        return SVector{3, T}(dg3_dx2 - dg2_dx3, dg1_dx3 - dg3_dx1, dg2_dx1 - dg1_dx2)
    end
end

"""
    curl_b_over_b2(B_field, x, t)

Compute `∇ × (B / B²)` at `(x, t)` analytically from `B` and its spatial Jacobian `∂B_i/∂x_j`.
Returns the zero vector if `|B| == 0`.
"""
@inline function curl_b_over_b2(::ZeroField, x::AbstractVector{T}, t) where {T}
    return zero(SVector{3, float(T)})
end

@inline function curl_b_over_b2(B_field, x, t)
    B, J = _value_and_jacobian(B_field, x, t)
    return _curl_b_over_b2(B, J)
end
