/**
 * @file aegis_microros_wrapper.h
 * @brief Zero-copy, zero-heap C wrapper matching Micro-ROS message layouts
 *        for STM32F4/G4 FreeRTOS flight controllers.
 */

#ifndef AEGIS_MICROROS_WRAPPER_H
#define AEGIS_MICROROS_WRAPPER_H

#include <stddef.h>
#include <stdint.h>
#include "aegis_filter.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Static storage size for AegisFusion4 (bytes).
 * Sized generously and 8-byte aligned to avoid dynamic allocation.
 */
#define AEGIS_FUSION4_STATIC_BYTES 512U

typedef struct {
    _Alignas(8) uint8_t storage[AEGIS_FUSION4_STATIC_BYTES];
    AegisFusion4 *handle;
} aegis_static_fusion_t;

/** Flat zero-copy sample mirroring a Micro-ROS sensor payload. */
typedef struct {
    uint8_t sensor_id;
    aegis_real control_u;
    aegis_real measurement;
} aegis_microros_sample_t;

/** Flat zero-copy output mirroring a Micro-ROS state estimate topic. */
typedef struct {
    aegis_real state_estimate;
    aegis_real error_variance;
    AegisFusionStatusCode fusion_status;
    uint8_t sensor_quarantined;
} aegis_microros_state_t;

AegisStatusCode aegis_microros_init(
    aegis_static_fusion_t *ctx,
    aegis_real x0,
    aegis_real p0,
    aegis_real q
);

AegisStatusCode aegis_microros_register_sensor(
    aegis_static_fusion_t *ctx,
    uint8_t sensor_id,
    aegis_real variance,
    uint32_t max_anomalies,
    aegis_real gate_sigma,
    uint32_t recovery_samples
);

AegisStatusCode aegis_microros_step(
    aegis_static_fusion_t *ctx,
    const aegis_microros_sample_t *sample,
    aegis_microros_state_t *out_state
);

#ifdef __cplusplus
}
#endif

#endif /* AEGIS_MICROROS_WRAPPER_H */
