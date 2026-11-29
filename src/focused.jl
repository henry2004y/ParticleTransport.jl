# Focused transport equation (FTE) Itô SDE drift and diffusion kernels in
# (x, y, z, ln p, μ) or spherical (r, θ, φ, ln p, μ).

@inline function _time_deriv_u(u_field::AbstractField{false}, x, t)
    return zero(SVector{3, float(eltype(x))})
end

@inline function _time_deriv_u(u_field::AbstractFieldInterpolator, x, t)
    return zero(SVector{3, float(eltype(x))})
end

@inline function _time_deriv_u(lti::LazyTimeInterpolator, x, t)
    n = length(lti.times)
    T = float(promote_type(eltype(x), eltype(lti.times), typeof(t)))
    if t <= @inbounds(lti.times[1]) || t >= @inbounds(lti.times[n])
        return zero(SVector{3, T})
    end
    idx = clamp(searchsortedlast(lti.times, t), 1, n - 1)
    @inbounds dt_snap = lti.times[idx + 1] - lti.times[idx]
    f1 = SVector{3}(@inbounds lti.fields[idx](x, t))
    f2 = SVector{3}(@inbounds lti.fields[idx + 1](x, t))
    return SVector{3, T}((f2 - f1) / dt_snap)
end

@inline function _time_deriv_u(u_field, x, t)
    tf = float(t)
    Tt = typeof(tf)
    Tag = typeof(ForwardDiff.Tag(u_field, promote_type(eltype(x), Tt)))
    res = SVector{3}(u_field(x, ForwardDiff.Dual{Tag}(tf, one(Tt))))
    return @inbounds SVector{3}(
        ForwardDiff.partials(Tag, res[1], 1),
        ForwardDiff.partials(Tag, res[2], 1),
        ForwardDiff.partials(Tag, res[3], 1),
    )
end

@inline function _cartesian_curl(J)
    @inbounds return SVector{3}(J[3, 2] - J[2, 3], J[1, 3] - J[3, 1], J[2, 1] - J[1, 2])
end

@inline function _focused_magnetic_drift_from_BJ(
        B, Bmag, b, J_B, p, v, mu, param::FocusedTransportParams{D, CartesianCoordinates}
    ) where {D}
    T = float(promote_type(typeof(p), typeof(v), typeof(mu), eltype(B), eltype(J_B)))
    if Bmag <= zero(Bmag)
        return zero(SVector{3, T})
    end
    grad_B = J_B' * b
    B_dot_grad_B = J_B * B
    curl_B = _cartesian_curl(J_B)

    invB = inv(Bmag)
    invB2 = invB * invB
    invB3 = invB2 * invB
    mu2 = mu * mu
    half_1m = (one(T) - mu2) / 2

    term_grad = half_1m * _cross3(B, grad_B) * invB2
    term_curv = mu2 * _cross3(B, B_dot_grad_B) * invB3
    term_para = half_1m * B * (dot(B, curl_B) * invB3)

    return SVector{3, T}(((p * v) / (param.q * Bmag)) * (term_grad + term_curv + term_para))
end

@inline function _focused_magnetic_drift_from_BJ(
        B, Bmag, b, J_B, metrics, p, v, mu,
        param::FocusedTransportParams{D, SphericalCoordinates}
    ) where {D}
    T = float(
        promote_type(
            typeof(p), typeof(v), typeof(mu), eltype(B), eltype(J_B), typeof(metrics[1])
        )
    )
    if Bmag <= zero(Bmag)
        return zero(SVector{3, T})
    end
    grad_B = _spherical_grad_scalar(J_B' * b, metrics, Val(D))
    B_dot_grad_B = _spherical_v_dot_grad_w(B, B, J_B, metrics, Val(D))
    curl_B = _spherical_curl(B, J_B, metrics, Val(D))

    invB = inv(Bmag)
    invB2 = invB * invB
    invB3 = invB2 * invB
    mu2 = mu * mu
    half_1m = (one(T) - mu2) / 2

    term_grad = half_1m * _cross3(B, grad_B) * invB2
    term_curv = mu2 * _cross3(B, B_dot_grad_B) * invB3
    term_para = half_1m * B * (dot(B, curl_B) * invB3)

    return SVector{3, T}(((p * v) / (param.q * Bmag)) * (term_grad + term_curv + term_para))
end

"""
    focused_magnetic_drift(B_field, x, p, mu, t, param::FocusedTransportParams)

Compute the pitch-angle-dependent guiding-center drift velocity (grad-B + curvature + parallel):
```math
\\mathbf{v}_d(\\mu) = \\frac{p v}{q B} \\left[
  \\frac{1 - \\mu^2}{2} \\frac{\\mathbf{B} \\times \\nabla B}{B^2}
  + \\mu^2 \\frac{\\mathbf{B} \\times [(\\mathbf{B}\\cdot\\nabla)\\mathbf{B}]}{B^3}
  + \\frac{1 - \\mu^2}{2} \\frac{\\mathbf{B}(\\mathbf{B}\\cdot\\nabla\\times\\mathbf{B})}{B^3}
\\right].
```
"""
@inline function focused_magnetic_drift(
        B_field, x, p, mu, t, param::FocusedTransportParams{D, CartesianCoordinates}
    ) where {D}
    B, J_B = _value_and_jacobian(B_field, x, t)
    v = momentum2velocity(p, param.m, param.c)
    T = float(promote_type(typeof(p), typeof(v), typeof(mu), eltype(B), eltype(J_B)))
    _is_zero_vec(B) && return zero(SVector{3, T})
    Bmag = norm(B)
    b = B / Bmag
    return _focused_magnetic_drift_from_BJ(B, Bmag, b, J_B, p, v, mu, param)
end

@inline function focused_magnetic_drift(
        B_field, x, p, mu, t, param::FocusedTransportParams{D, SphericalCoordinates}
    ) where {D}
    B, J_B = _value_and_jacobian(B_field, x, t)
    metrics = _spherical_metrics(x, Val(max(D, 2)))
    v = momentum2velocity(p, param.m, param.c)
    T = float(
        promote_type(
            typeof(p), typeof(v), typeof(mu), eltype(B), eltype(J_B), typeof(metrics[1])
        )
    )
    _is_zero_vec(B) && return zero(SVector{3, T})
    Bmag = norm(B)
    b = B / Bmag
    return _focused_magnetic_drift_from_BJ(B, Bmag, b, J_B, metrics, p, v, mu, param)
end

"""
    focused_drift(u, param::FocusedTransportParams, t)

Out-of-place 5-component drift vector `SVector{5}` for the forward-in-time Focused
Transport Equation SDE in `u = (x, y, z, ln p, μ)` (Cartesian) or `(r, θ, φ, ln p, μ)`
(Spherical).
"""
@inline function focused_drift(
        u, param::FocusedTransportParams{D, CartesianCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = get_momentum(u)
    mu = get_pitch_angle(u)

    v = momentum2velocity(p, param.m, param.c)
    # Single-pass field + Jacobian evaluation for B and u (reused by all drift terms).
    B, J_B = _value_and_jacobian(param.B, x, t)
    T0 = float(promote_type(typeof(p), typeof(v), typeof(mu), eltype(B), eltype(J_B)))
    has_B = !_is_zero_vec(B)
    Bmag = has_B ? norm(B) : zero(T0)
    b = has_B ? SVector{3, T0}(B / Bmag) : zero(SVector{3, T0})

    u_flow, J_u = _value_and_jacobian(param.u, x, t)
    div_u = @inbounds (
        D == 1 ? J_u[1, 1] :
            D == 2 ? J_u[1, 1] + J_u[2, 2] :
            J_u[1, 1] + J_u[2, 2] + J_u[3, 3]
    )

    div_kperp, kpara = _div_perp_diffusion_tensor_and_kpara(
        param.kappa, B, J_B, x, p, t, Val(D), Val(TRACK3D)
    )
    v_tot = v * mu * b + u_flow + div_kperp
    if DRIFT
        v_tot = v_tot + _focused_magnetic_drift_from_BJ(B, Bmag, b, J_B, p, v, mu, param)
    end
    v_masked = _mask_vec(v_tot, Val(D), Val(TRACK3D))

    # Adiabatic focusing and momentum change terms
    bJb = has_B ? dot(b, J_u * b) : zero(T0)
    dudt = _time_deriv_u(param.u, x, t) + J_u * u_flow
    b_dudt = has_B ? dot(b, dudt) : zero(T0)
    inv_v = v > zero(v) ? inv(v) : zero(v)

    b_dot_grad_lnB = if has_B
        grad_B = J_B' * b
        dot(b, grad_B) / Bmag
    else
        zero(T0)
    end

    one_m_mu2 = max(one(T0) - mu * mu, zero(T0))
    in_acc = in_acceleration_region(param.acc_region, x, t)
    if isnothing(param.acc_region)
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(
            (one_m_mu2 / 2) * (div_u - bJb) + mu * mu * bJb + mu * inv_v * b_dudt
        ) + dpp_drift
    elseif in_acc
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(
            (one_m_mu2 / 2) * (div_u - bJb) + mu * mu * bJb + mu * inv_v * b_dudt
        ) + dpp_drift
    else
        dy = zero(promote_type(T0, typeof(div_u), _param_eltype(param)))
    end

    dmu_det = (one_m_mu2 / 2) * (
        -v * b_dot_grad_lnB + mu * div_u - 3 * mu * bJb - 2 * inv_v * b_dudt
    )
    dDmu_dmu = _pitch_angle_diffusion_drift(param.dmu, B, x, p, mu, t)
    dmu = dmu_det + dDmu_dmu

    T = promote_type(eltype(v_masked), typeof(dy), typeof(dmu))
    return @inbounds SVector{5, T}(v_masked[1], v_masked[2], v_masked[3], dy, dmu)
end

@inline function focused_drift(
        u, param::FocusedTransportParams{D, SphericalCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = get_momentum(u)
    mu = get_pitch_angle(u)
    metrics = _spherical_metrics(x, Val(max(D, 2)))

    v = momentum2velocity(p, param.m, param.c)
    B, J_B = _value_and_jacobian(param.B, x, t)
    T0 = float(
        promote_type(
            typeof(p), typeof(v), typeof(mu), eltype(B), eltype(J_B), typeof(metrics[1])
        )
    )
    has_B = !_is_zero_vec(B)
    Bmag = has_B ? norm(B) : zero(T0)
    b = has_B ? SVector{3, T0}(B / Bmag) : zero(SVector{3, T0})

    u_flow, J_u = _value_and_jacobian(param.u, x, t)
    div_u = _spherical_divergence(u_flow, J_u, metrics, Val(D))

    v_phys = v * mu * b + u_flow
    if DRIFT
        v_phys = v_phys +
            _focused_magnetic_drift_from_BJ(B, Bmag, b, J_B, metrics, p, v, mu, param)
    end
    v_coord = _spherical_coord_velocity(v_phys, metrics, Val(D))
    diff_drift, kpara = _spherical_div_diffusion_tensor_and_kpara(
        param.kappa, B, J_B, metrics, x, p, t, Val(D), Val(true)
    )
    v_masked = _mask_vec(v_coord + diff_drift, Val(D), Val(TRACK3D))

    bJb = has_B ? dot(b, _spherical_v_dot_grad_w(b, u_flow, J_u, metrics, Val(D))) :
        zero(T0)
    dudt = _time_deriv_u(param.u, x, t) +
        _spherical_v_dot_grad_w(u_flow, u_flow, J_u, metrics, Val(D))
    b_dudt = has_B ? dot(b, dudt) : zero(T0)
    inv_v = v > zero(v) ? inv(v) : zero(v)

    b_dot_grad_lnB = if has_B
        grad_B = _spherical_grad_scalar(J_B' * b, metrics, Val(D))
        dot(b, grad_B) / Bmag
    else
        zero(T0)
    end

    one_m_mu2 = max(one(T0) - mu * mu, zero(T0))
    in_acc = in_acceleration_region(param.acc_region, x, t)
    if isnothing(param.acc_region)
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(
            (one_m_mu2 / 2) * (div_u - bJb) + mu * mu * bJb + mu * inv_v * b_dudt
        ) + dpp_drift
    elseif in_acc
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(
            (one_m_mu2 / 2) * (div_u - bJb) + mu * mu * bJb + mu * inv_v * b_dudt
        ) + dpp_drift
    else
        dy = zero(promote_type(T0, typeof(div_u), _param_eltype(param)))
    end

    dmu_det = (one_m_mu2 / 2) * (
        -v * b_dot_grad_lnB + mu * div_u - 3 * mu * bJb - 2 * inv_v * b_dudt
    )
    dDmu_dmu = _pitch_angle_diffusion_drift(param.dmu, B, x, p, mu, t)
    dmu = dmu_det + dDmu_dmu

    T = promote_type(eltype(v_masked), typeof(dy), typeof(dmu))
    return @inbounds SVector{5, T}(v_masked[1], v_masked[2], v_masked[3], dy, dmu)
end

"""
    focused_drift!(du, u, param::FocusedTransportParams, t)

In-place 5-component drift vector for the Focused Transport Equation SDE.
"""
@inline function focused_drift!(du, u, param::FocusedTransportParams, t)
    d = focused_drift(u, param, t)
    @inbounds for i in 1:5
        du[i] = d[i]
    end
    return nothing
end

@inline function _pack_focused_diffusion(
        σ, σ_y, σ_mu, ::Val{D}, ::Val{TRACK3D}
    ) where {D, TRACK3D}
    T = promote_type(eltype(σ), typeof(σ_y), typeof(σ_mu))
    z = zero(T)
    @inbounds if D == 1
        return SMatrix{5, 5, T}(
            σ[1, 1], z, z, z, z,
            z, z, z, z, z,
            z, z, z, z, z,
            z, z, z, σ_y, z,
            z, z, z, z, σ_mu,
        )
    elseif D == 2 && !TRACK3D
        return SMatrix{5, 5, T}(
            σ[1, 1], σ[2, 1], z, z, z,
            σ[1, 2], σ[2, 2], z, z, z,
            z, z, z, z, z,
            z, z, z, σ_y, z,
            z, z, z, z, σ_mu,
        )
    else
        return SMatrix{5, 5, T}(
            σ[1, 1], σ[2, 1], σ[3, 1], z, z,
            σ[1, 2], σ[2, 2], σ[3, 2], z, z,
            σ[1, 3], σ[2, 3], σ[3, 3], z, z,
            z, z, z, σ_y, z,
            z, z, z, z, σ_mu,
        )
    end
end

@inline function _focused_dpp_sigma(param::FocusedTransportParams, x, p, t, B, kpara, in_acc)
    if isnothing(param.acc_region)
        J_u = param.dpp isa FlowShearMomentumDiffusion ? jacobian(param.u, x, t) : nothing
        return _momentum_diffusion_sigma(param.dpp, x, p, t, param, B, J_u, kpara)
    elseif in_acc
        J_u = param.dpp isa FlowShearMomentumDiffusion ? jacobian(param.u, x, t) : nothing
        return _momentum_diffusion_sigma(param.dpp, x, p, t, param, B, J_u, kpara)
    else
        return zero(promote_type(typeof(p), eltype(B), _param_eltype(param)))
    end
end

"""
    focused_diffusion(u, param::FocusedTransportParams, t)

Out-of-place 5×5 diffusion matrix `SMatrix{5, 5}` for the Focused Transport Equation SDE.
Upper-left 3×3 block is the cross-field square root `σ_⊥ = √(2 κ_⊥) (I - b b')`,
`(4, 4)` is `√(2 D_pp) / p`, and `(5, 5)` is `√(2 D_μμ)`.
"""
@inline function focused_diffusion(
        u, param::FocusedTransportParams{D, CartesianCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = get_momentum(u)
    mu = get_pitch_angle(u)
    B = param.B(x, t)
    in_acc = in_acceleration_region(param.acc_region, x, t)

    σ, kpara = _perp_diffusion_sqrt_and_kpara(param.kappa, B, x, p, t)
    σ_y = _focused_dpp_sigma(param, x, p, t, B, kpara, in_acc)
    σ_mu = _pitch_angle_diffusion_sigma(param.dmu, B, x, p, mu, t)
    return _pack_focused_diffusion(σ, σ_y, σ_mu, Val(D), Val(TRACK3D))
end

@inline function focused_diffusion(
        u, param::FocusedTransportParams{D, SphericalCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = get_momentum(u)
    mu = get_pitch_angle(u)
    B = param.B(x, t)
    in_acc = in_acceleration_region(param.acc_region, x, t)

    σ_phys, kpara = _perp_diffusion_sqrt_and_kpara(param.kappa, B, x, p, t)
    σ = spherical_diffusion_sqrt(σ_phys, x, Val(D))
    σ_y = _focused_dpp_sigma(param, x, p, t, B, kpara, in_acc)
    σ_mu = _pitch_angle_diffusion_sigma(param.dmu, B, x, p, mu, t)
    T = promote_type(eltype(σ), typeof(σ_y), typeof(σ_mu))
    z = zero(T)
    @inbounds return SMatrix{5, 5, T}(
        σ[1, 1], σ[2, 1], σ[3, 1], z, z,
        σ[1, 2], σ[2, 2], σ[3, 2], z, z,
        σ[1, 3], σ[2, 3], σ[3, 3], z, z,
        z, z, z, σ_y, z,
        z, z, z, z, σ_mu,
    )
end

"""
    focused_diffusion!(du, u, param::FocusedTransportParams, t)

In-place 5×5 diffusion matrix for the Focused Transport Equation SDE.
"""
@inline function focused_diffusion!(du, u, param::FocusedTransportParams, t)
    G = focused_diffusion(u, param, t)
    @inbounds for j in 1:5, i in 1:5
        du[i, j] = G[i, j]
    end
    return nothing
end
