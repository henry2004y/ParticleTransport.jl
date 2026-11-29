# Parker transport Itô SDE drift and diffusion kernels in (x, y, z, ln p)
# or spherical (r, θ, φ, ln p).

@inline function _needs_momentum_drift(
        param::TransportParams{D, COORD, DRIFT}
    ) where {D, COORD, DRIFT}
    return DRIFT || _needs_spatial_momentum(param.kappa) || _needs_dpp_momentum(param.dpp)
end

@inline function _needs_momentum_diffusion(param::TransportParams)
    return _needs_spatial_momentum(param.kappa) || _needs_dpp_momentum(param.dpp)
end

@inline function _magnetic_drift_from_BJ(
        B, J_B, p, param::TransportParams{D, CartesianCoordinates}
    ) where {D}
    v = momentum2velocity(p, param.m, param.c)
    coeff = (p * v) / (3 * param.q)
    return coeff * _curl_b_over_b2(B, J_B)
end

@inline function _magnetic_drift_from_BJ(
        B, J_B, metrics, p, param::TransportParams{D, SphericalCoordinates}
    ) where {D}
    v = momentum2velocity(p, param.m, param.c)
    coeff = (p * v) / (3 * param.q)
    return coeff * _spherical_curl_b_over_b2(B, J_B, metrics, Val(D))
end

"""
    magnetic_drift(B_field, x, p, t, param::TransportParams)

Compute the isotropic guiding-center magnetic drift velocity
`v_d = (p * v / (3 * q)) * ∇ × (B / B²)`.
"""
@inline function magnetic_drift(
        B_field, x, p, t, param::TransportParams{D, CartesianCoordinates}
    ) where {D}
    v = momentum2velocity(p, param.m, param.c)
    coeff = (p * v) / (3 * param.q)
    return coeff * curl_b_over_b2(B_field, x, t)
end

@inline function magnetic_drift(
        B_field, x, p, t, param::TransportParams{D, SphericalCoordinates}
    ) where {D}
    v = momentum2velocity(p, param.m, param.c)
    coeff = (p * v) / (3 * param.q)
    return coeff * spherical_curl_b_over_b2(B_field, x, t, Val(D))
end

"""
    parker_drift(u, param::TransportParams, t)

Out-of-place drift vector `SVector{4}` for the forward-in-time Parker transport SDE in
`u = (x, y, z, ln p)` (Cartesian) or `u = (r, θ, φ, ln p)` (Spherical):
- Cartesian: `dx/dt = u_flow + v_d + ∇ ⋅ κ`
- Spherical: coordinate rates for `F_1 = F r² sin θ`
- `d(ln p)/dt = -(1/3) ∇ ⋅ u_flow + (1/p²) ∂(p D_pp)/∂p` (when inside `param.acc_region`)
"""
@inline function parker_drift(
        u, param::TransportParams{D, CartesianCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = _needs_momentum_drift(param) ? get_momentum(u) : one(float(eltype(u)))
    in_acc = in_acceleration_region(param.acc_region, x, t)

    if param.dpp isa FlowShearMomentumDiffusion
        if in_acc
            u_flow, J_u = _value_and_jacobian(param.u, x, t)
            div_u = @inbounds (
                D == 1 ? J_u[1, 1] :
                    D == 2 ? J_u[1, 1] + J_u[2, 2] :
                    J_u[1, 1] + J_u[2, 2] + J_u[3, 3]
            )
        else
            u_flow = param.u(x, t)
            J_u = zero(SMatrix{3, 3, eltype(u_flow)})
            div_u = zero(eltype(u_flow))
        end
    else
        J_u = nothing
        if in_acc
            u_flow, div_u = _value_and_divergence(param.u, x, t, Val(D))
        else
            u_flow = param.u(x, t)
            div_u = zero(eltype(u_flow))
        end
    end

    need_JB = (DRIFT || _needs_B_jacobian(param.kappa)) && !(param.B isa ZeroField)
    need_B = need_JB || (
        in_acc && (
            param.dpp isa AlfvenWaveMomentumDiffusion ||
                (param.dpp isa FlowShearMomentumDiffusion && param.dpp.use_kappa)
        )
    )
    if need_JB
        B, J_B = _value_and_jacobian(param.B, x, t)
    elseif need_B
        B = param.B(x, t)
        J_B = zero(SMatrix{3, 3, eltype(B)})
    else
        Tx = float(eltype(x))
        B = zero(SVector{3, Tx})
        J_B = zero(SMatrix{3, 3, Tx})
    end

    div_k, kpara = _div_diffusion_tensor_and_kpara(
        param.kappa, B, J_B, x, p, t, Val(D), Val(TRACK3D)
    )
    v_tot = u_flow + div_k
    if DRIFT
        v_tot = v_tot + _magnetic_drift_from_BJ(B, J_B, p, param)
    end
    v_masked = _mask_vec(v_tot, Val(D), Val(TRACK3D))

    if isnothing(param.acc_region)
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(div_u / 3) + dpp_drift
    elseif in_acc
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(div_u / 3) + dpp_drift
    else
        dy = zero(promote_type(typeof(div_u), typeof(p), _param_eltype(param)))
    end

    T = promote_type(eltype(v_masked), typeof(dy))
    return @inbounds SVector{4, T}(v_masked[1], v_masked[2], v_masked[3], dy)
end

@inline function parker_drift(
        u, param::TransportParams{D, SphericalCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = _needs_momentum_drift(param) ? get_momentum(u) : one(float(eltype(u)))
    in_acc = in_acceleration_region(param.acc_region, x, t)
    metrics = _spherical_metrics(x, Val(DRIFT ? max(D, 2) : D))

    if in_acc
        u_flow, J_u = _value_and_jacobian(param.u, x, t)
        div_u = _spherical_divergence(u_flow, J_u, metrics, Val(D))
    else
        u_flow = param.u(x, t)
        J_u = zero(SMatrix{3, 3, eltype(u_flow)})
        div_u = zero(promote_type(eltype(u_flow), typeof(metrics[1])))
    end

    need_JB = (DRIFT || _needs_B_jacobian(param.kappa)) && !(param.B isa ZeroField)
    need_B = need_JB || (
        in_acc && (
            param.dpp isa AlfvenWaveMomentumDiffusion ||
                (param.dpp isa FlowShearMomentumDiffusion && param.dpp.use_kappa)
        )
    )
    if need_JB
        B, J_B = _value_and_jacobian(param.B, x, t)
    elseif need_B
        B = param.B(x, t)
        J_B = zero(SMatrix{3, 3, eltype(B)})
    else
        Tx = float(eltype(x))
        B = zero(SVector{3, Tx})
        J_B = zero(SMatrix{3, 3, Tx})
    end

    v_phys = u_flow
    if DRIFT
        v_phys = v_phys + _magnetic_drift_from_BJ(B, J_B, metrics, p, param)
    end
    v_coord = _spherical_coord_velocity(v_phys, metrics, Val(D))
    diff_drift, kpara = _spherical_div_diffusion_tensor_and_kpara(
        param.kappa, B, J_B, metrics, x, p, t, Val(D), Val(false)
    )
    v_masked = _mask_vec(v_coord + diff_drift, Val(D), Val(TRACK3D))

    if isnothing(param.acc_region)
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(div_u / 3) + dpp_drift
    elseif in_acc
        dpp_drift = _momentum_diffusion_drift(param.dpp, x, p, t, param, B, J_u, kpara)
        dy = -(div_u / 3) + dpp_drift
    else
        dy = zero(promote_type(typeof(div_u), typeof(p), _param_eltype(param)))
    end

    T = promote_type(eltype(v_masked), typeof(dy))
    return @inbounds SVector{4, T}(v_masked[1], v_masked[2], v_masked[3], dy)
end

"""
    parker_drift!(du, u, param::TransportParams, t)

In-place drift vector for the forward-in-time Parker transport SDE.
"""
@inline function parker_drift!(du, u, param::TransportParams, t)
    d = parker_drift(u, param, t)
    @inbounds begin
        du[1] = d[1]
        du[2] = d[2]
        du[3] = d[3]
        du[4] = d[4]
    end
    return nothing
end

@inline function _pack_parker_diffusion(
        σ, σ_y, ::Val{D}, ::Val{TRACK3D}
    ) where {D, TRACK3D}
    T = promote_type(eltype(σ), typeof(σ_y))
    z = zero(T)
    @inbounds if D == 1
        return SMatrix{4, 4, T}(
            σ[1, 1], z, z, z,
            z, z, z, z,
            z, z, z, z,
            z, z, z, σ_y,
        )
    elseif D == 2 && !TRACK3D
        return SMatrix{4, 4, T}(
            σ[1, 1], σ[2, 1], z, z,
            σ[1, 2], σ[2, 2], z, z,
            z, z, z, z,
            z, z, z, σ_y,
        )
    else
        return SMatrix{4, 4, T}(
            σ[1, 1], σ[2, 1], σ[3, 1], z,
            σ[1, 2], σ[2, 2], σ[3, 2], z,
            σ[1, 3], σ[2, 3], σ[3, 3], z,
            z, z, z, σ_y,
        )
    end
end

@inline function _parker_dpp_sigma(param::TransportParams, x, p, t, B, kpara, in_acc)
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
    parker_diffusion(u, param::TransportParams, t)

Out-of-place 4×4 diffusion matrix `SMatrix{4, 4}` for the forward-in-time Parker transport SDE.
The upper-left 3×3 block is the exact symmetric square root `σ` of `2 κ` (scaled by spherical
metrics when `SphericalCoordinates` is active), and entry `(4, 4)` is `√(2 D_pp) / p`.
"""
@inline function parker_diffusion(
        u, param::TransportParams{D, CartesianCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = _needs_momentum_diffusion(param) ? get_momentum(u) : one(float(eltype(u)))
    in_acc = in_acceleration_region(param.acc_region, x, t)

    need_B = _needs_B_value(param.kappa) || (
        in_acc && (
            param.dpp isa AlfvenWaveMomentumDiffusion ||
                (param.dpp isa FlowShearMomentumDiffusion && param.dpp.use_kappa)
        )
    )
    B = need_B ? param.B(x, t) : zero(SVector{3, float(eltype(x))})

    σ, kpara = _diffusion_sqrt_and_kpara(param.kappa, B, x, p, t)
    σ_y = _parker_dpp_sigma(param, x, p, t, B, kpara, in_acc)
    return _pack_parker_diffusion(σ, σ_y, Val(D), Val(TRACK3D))
end

@inline function parker_diffusion(
        u, param::TransportParams{D, SphericalCoordinates, DRIFT, TRACK3D}, t
    ) where {D, DRIFT, TRACK3D}
    x = get_position(u)
    p = _needs_momentum_diffusion(param) ? get_momentum(u) : one(float(eltype(u)))
    in_acc = in_acceleration_region(param.acc_region, x, t)

    need_B = _needs_B_value(param.kappa) || (
        in_acc && (
            param.dpp isa AlfvenWaveMomentumDiffusion ||
                (param.dpp isa FlowShearMomentumDiffusion && param.dpp.use_kappa)
        )
    )
    B = need_B ? param.B(x, t) : zero(SVector{3, float(eltype(x))})

    σ_phys, kpara = _diffusion_sqrt_and_kpara(param.kappa, B, x, p, t)
    σ = spherical_diffusion_sqrt(σ_phys, x, Val(D))
    σ_y = _parker_dpp_sigma(param, x, p, t, B, kpara, in_acc)
    # Note: in spherical 1D/2D, row 1 (or rows 1:2) have non-zeros across all 3 columns of
    # σ_phys, so preserve all 3 noise columns in the packed 4×4 matrix.
    T = promote_type(eltype(σ), typeof(σ_y))
    z = zero(T)
    @inbounds return SMatrix{4, 4, T}(
        σ[1, 1], σ[2, 1], σ[3, 1], z,
        σ[1, 2], σ[2, 2], σ[3, 2], z,
        σ[1, 3], σ[2, 3], σ[3, 3], z,
        z, z, z, σ_y,
    )
end

"""
    parker_diffusion!(du, u, param::TransportParams, t)

In-place 4×4 diffusion matrix for the forward-in-time Parker transport SDE.
"""
@inline function parker_diffusion!(du, u, param::TransportParams, t)
    G = parker_diffusion(u, param, t)
    @inbounds for j in 1:4, i in 1:4
        du[i, j] = G[i, j]
    end
    return nothing
end
