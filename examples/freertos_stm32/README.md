# FreeRTOS STM32F4/G4 & Micro-ROS Zero-Copy Integration

Standalone bare-metal integration example demonstrating **zero-heap static allocation** (`#![no_std]`, `panic = "abort"`) for STM32F4/G4 flight microcontrollers.

## Files

- `aegis_microros_wrapper.h` / `.c`: Zero-copy C wrapper matching flat Micro-ROS topic structs (`aegis_microros_sample_t`, `aegis_microros_state_t`) backed by statically allocated `aegis_static_fusion_t`.
- `freertos_sensor_task.c`: Periodic 100 Hz FreeRTOS task using `xTaskCreateStatic` and `vTaskDelayUntil` with no `malloc` or `pvPortMalloc`.

## Building the Static Library for Cortex-M4F / Cortex-M7F

```bash
cargo build --release \
  --no-default-features \
  --features "ffi,single-precision" \
  --target thumbv7em-none-eabihf
```

Link `target/thumbv7em-none-eabihf/release/libaegis_filter.a` into your STM32CubeIDE / CMake target with `-DAEGIS_SINGLE_PRECISION`.

## Static Memory Layout & WCET Bounds

- **Heap allocation**: `0 bytes` (`#![no_std]`, no `alloc` crate).
- **`g_fusion_ctx` (`aegis_static_fusion_t`)**: `512 bytes` in `.bss` (`8-byte` aligned).
- **Task stack (`g_sensor_stack`)**: `512` words (`2 KiB`) in `.bss`.
- **Execution time determinism**: `aegis_microros_step()` executes fixed-size `O(1)` scalar/4-channel FDIR arithmetic with no loops over unbounded memory and no dynamic dispatch, yielding bounded constant-time WCET suitable for hard real-time 100 Hz–1 kHz control loops on Cortex-M4F/G4 @ 168 MHz (`single-precision` hardware FPU).
