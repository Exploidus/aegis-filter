/**
 * @file freertos_sensor_task.c
 * @brief Bare-metal STM32F4/G4 FreeRTOS periodic task using zero-heap static
 *        allocation for aegis-filter + Micro-ROS telemetry publishing.
 */

#include <stdint.h>
#include "aegis_microros_wrapper.h"

/* Minimal FreeRTOS static-allocation stubs when compiled outside CubeMX/IDF. */
#ifdef AEGIS_FREERTOS_HEADERS
#include "FreeRTOS.h"
#include "task.h"
#else
typedef uint32_t TickType_t;
typedef uint32_t StackType_t;
typedef struct { uint8_t opaque[128]; } StaticTask_t;
#define pdMS_TO_TICKS(ms) ((TickType_t)(ms))
static inline TickType_t xTaskGetTickCount(void) { return 0; }
static inline void vTaskDelayUntil(TickType_t *pxPreviousWakeTime, TickType_t xTimeIncrement) {
    (void)pxPreviousWakeTime;
    (void)xTimeIncrement;
}
#endif

#define SENSOR_TASK_STACK_WORDS 512U
#define SENSOR_PERIOD_MS        10U /* 100 Hz flight control loop */

static StaticTask_t g_sensor_tcb;
static StackType_t g_sensor_stack[SENSOR_TASK_STACK_WORDS];
static aegis_static_fusion_t g_fusion_ctx;

/* Board-specific hooks implemented by the flight firmware. */
extern void stm32_read_baro_lidar(aegis_microros_sample_t *sample);
extern void microros_publish_state(const aegis_microros_state_t *state);

void aegis_sensor_task(void *pvParameters) {
    (void)pvParameters;

    if (aegis_microros_init(&g_fusion_ctx, (aegis_real)0.0, (aegis_real)1.0, (aegis_real)0.02) != AEGIS_OK) {
        for (;;) {}
    }
    (void)aegis_microros_register_sensor(&g_fusion_ctx, 1U, (aegis_real)0.25, 3U, (aegis_real)3.0, 5U);
    (void)aegis_microros_register_sensor(&g_fusion_ctx, 2U, (aegis_real)0.05, 3U, (aegis_real)3.0, 5U);

    TickType_t last_wake = xTaskGetTickCount();
    aegis_microros_sample_t sample = {0};
    aegis_microros_state_t state_msg = {0};

    for (;;) {
        stm32_read_baro_lidar(&sample);
        if (aegis_microros_step(&g_fusion_ctx, &sample, &state_msg) == AEGIS_OK) {
            microros_publish_state(&state_msg);
        }
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(SENSOR_PERIOD_MS));
    }
}

/* Reference static task creation helper (zero heap / pvPortMalloc-free). */
void aegis_start_static_task(void) {
#ifdef AEGIS_FREERTOS_HEADERS
    xTaskCreateStatic(
        aegis_sensor_task,
        "aegis_fdir",
        SENSOR_TASK_STACK_WORDS,
        NULL,
        configMAX_PRIORITIES - 2,
        g_sensor_stack,
        &g_sensor_tcb
    );
#else
    (void)g_sensor_tcb;
    (void)g_sensor_stack;
#endif
}
