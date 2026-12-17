/**
 * @file aegis_microros_wrapper.c
 * @brief Zero-copy Micro-ROS wrapper over static AegisFusion4 storage.
 */

#include "aegis_microros_wrapper.h"

AegisStatusCode aegis_microros_init(
    aegis_static_fusion_t *ctx,
    aegis_real x0,
    aegis_real p0,
    aegis_real q
) {
    if (!ctx) {
        return AEGIS_ERR_NULL_POINTER;
    }
    ctx->handle = (AegisFusion4 *)(void *)ctx->storage;
    return aegis_fusion4_init(ctx->handle, x0, p0, q);
}

AegisStatusCode aegis_microros_register_sensor(
    aegis_static_fusion_t *ctx,
    uint8_t sensor_id,
    aegis_real variance,
    uint32_t max_anomalies,
    aegis_real gate_sigma,
    uint32_t recovery_samples
) {
    if (!ctx || !ctx->handle) {
        return AEGIS_ERR_NULL_POINTER;
    }
    return aegis_fusion4_register_sensor(
        ctx->handle,
        sensor_id,
        variance,
        max_anomalies,
        gate_sigma,
        recovery_samples
    );
}

AegisStatusCode aegis_microros_step(
    aegis_static_fusion_t *ctx,
    const aegis_microros_sample_t *sample,
    aegis_microros_state_t *out_state
) {
    if (!ctx || !ctx->handle || !sample || !out_state) {
        return AEGIS_ERR_NULL_POINTER;
    }

    AegisStatusCode rc = aegis_fusion4_predict(ctx->handle, sample->control_u);
    if (rc != AEGIS_OK) {
        return rc;
    }

    AegisFusionStatusCode fstatus = AEGIS_FUSION_FUSED;
    rc = aegis_fusion4_fuse(
        ctx->handle,
        sample->sensor_id,
        sample->measurement,
        &fstatus
    );
    if (rc != AEGIS_OK) {
        return rc;
    }

    out_state->state_estimate = aegis_fusion4_get_state(ctx->handle);
    out_state->error_variance = aegis_fusion4_get_variance(ctx->handle);
    out_state->fusion_status = fstatus;
    out_state->sensor_quarantined =
        (uint8_t)(aegis_fusion4_is_sensor_quarantined(ctx->handle, sample->sensor_id) == 1);
    return AEGIS_OK;
}
