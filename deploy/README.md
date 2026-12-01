[English](README.md) | [繁體中文](README_cn.md)

# MirrorNetV1 Bare-Metal Embedded Deployment Guide (ESP32 / ESP32-CAM)

This directory contains the complete bare-metal C++ INT8 inference engine and hardware deployment firmwares for **MirrorNetV1** on standard scalar microcontrollers without dedicated AI/SIMD vector extensions (Standard Scalar ESP32, Xtensa LX6 architecture).

All projects have **zero dependencies on TensorFlow Lite Micro, ESP-DL, or any third-party inference frameworks**, and require **no Wi-Fi or cloud connectivity**. Through hand-written low-level C++ operators and static buffer scheduling, a classic ESP32 is transformed into a standalone edge visual wake sensor.

---

## 1. Deployment Projects Overview

This directory includes **6 standalone compilable projects**, categorized into real-time camera wake vision sensors and static paper benchmarks:

### A. ESP32-CAM Real-Time Visual Wake Sensors (Wake Vision, INT8 Quantized Inference)
Standalone edge sensing modules designed for person detection, integrating OV2640 camera drivers, on-the-fly image downsampling/quantization, dual-core task isolation, and physical GPIO hardware wake triggers:

| Project Directory | Width ($\alpha$) | Input Size | Memory Strategy | Positioning & Target Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **`esp32_cam_wakevision_w0.5_48`** | `w0.5` | `48 × 48` | **Pure Internal SRAM** | **Ultra-Low Latency First Choice** (`114 ms` pure inference, `~260 KB` free SRAM) |
| **`esp32_cam_wakevision_w1.0_48`** | `w1.0` | `48 × 48` | **Pure Internal SRAM** | **Accuracy-Latency Sweet Spot** (`246 ms` pure inference, `~242 KB` free SRAM) |
| **`esp32_cam_wakevision_w0.5_96`** | `w0.5` | `96 × 96` | **Pure Internal SRAM** | High spatial detail pure internal SRAM baseline (`457 ms` pure inference) |
| **`esp32_cam_wakevision_w1.0_96`** | `w1.0` | `96 × 96` | **SRAM + PSRAM** | High-capacity and high-resolution hybrid memory scaling verification |

### B. Paper Benchmark Verification Projects (CIFAR-10 Static Evaluation)
Corresponds to the register-fusion ablation study in Section VI-B of the IEEE IoT-J paper, verifying zero heap fragmentation and deterministic latency over 10,000 consecutive inferences:
- **`esp32_cifar10_baseline`**: Unfused baseline (intermediate tensors written back to SRAM; `24.0 KB` inference SRAM, `140.63 ms` per frame).
- **`esp32_cifar10_fused`**: Register-fused version (MirrorAct evaluated in-place within CPU registers; inference SRAM reduced to `16.0 KB`, `100.87 ms` per frame).

---

## 2. Hardware Specifications & Pinout

- **Target Board for Wake Vision Projects**: `AI-Thinker ESP32-CAM` (equipped with ESP32-S chip and OV2640 camera module).
- **Target Board for CIFAR-10 Projects**: Standard `ESP32 Dev Module` (requires no external camera or PSRAM).
- **Hardware Wake Trigger Pin (Wake Trigger Output, ESP32-CAM projects only)**:
  - **Default Pin**: `GPIO 13` (configurable via `#define WAKE_OUTPUT_PIN` at the top of the `.ino` sketch).
  - **Trigger Logic**: **Active-HIGH** (outputs `3.3V HIGH` when person confidence $\ge 0.35$, otherwise remains `LOW`). Can be wired directly to the external interrupt pin (EXTI) of a host MCU (such as STM32, nRF52, or other main processors) to enable a system-wide sleep-and-wake architecture.
  - *(Note: When flashing or powering the ESP32-CAM via a USB-TTL adapter, ensure a stable 5V power supply to prevent brownout resets triggered by OV2640 startup current spikes.)*

---

## 3. Build & Flash Settings (Arduino IDE / PlatformIO)

To prevent heap fragmentation and stack overflows, configure the board parameters according to your target project before compiling:

| Setting | Wake Vision (`w0.5_48` / `w1.0_48` / `w0.5_96`) | Wake Vision (`w1.0_96`) | CIFAR-10 (`baseline` / `fused`) |
| :--- | :--- | :--- | :--- |
| **Board** | `AI Thinker ESP32-CAM` | `AI Thinker ESP32-CAM` | `ESP32 Dev Module` |
| **CPU Frequency** | `240MHz (WiFi/BT)` | `240MHz (WiFi/BT)` | `240MHz (WiFi/BT)` |
| **Flash Mode / Freq** | `DIO` / `80MHz` | `DIO` / `80MHz` | `QIO` / `80MHz` |
| **Partition Scheme** | `Huge APP (3MB No OTA/1MB SPIFFS)` | `Huge APP (3MB No OTA/1MB SPIFFS)` | `Default 4MB with spiffs` |
| **PSRAM** | **Disabled** (No PSRAM required) | **Enabled** (Must be enabled) | **Disabled** (No PSRAM required) |

---

## 4. Core C++ Inference Engine Architecture & Cross-Platform Portability

The inference core inside every project directory is engineered with **Zero Platform Lock-in**, relying solely on standard ISO C/C++ headers (`<stdint.h>`, `<cstdint>`, `<stdbool.h>`, `<cmath>`, `<algorithm>`) without binding to any ESP-IDF or Arduino-specific APIs:

| Core File | Functional Responsibility |
| :--- | :--- |
| **`MirrorConv.cpp` / `MirrorConv.h`** | Low-level `MirrorConv` convolution operator implementation. |
| **`NN_Blocks_int8.cpp` / `NN_Blocks_int8.h`** | General network modules, including Stem convolution, Residual Connections, and Global Average Pooling (GAP). |
| **`AI_inference.h` / `AI_inference.cpp`** | Top-level inference interface exposing a single `run_inference(int8_t* image_data);` function for one-line execution. |
| **`best_model_weight.h`** | Pre-quantized INT8 model weights and scaling parameters unrolled as static C arrays. |

### Cross-Platform Porting & Custom Model Weights
- **Seamless Porting to Other MCUs**: Simply copy the `.cpp` and `.h` files listed above into any toolchain supporting standard C++11/14 (such as **STM32**, **RP2040**, **nRF52**, or **RISC-V MCUs**), allocate the required static SRAM buffers in global scope according to the header comments in `AI_inference.h`, and call `run_inference()` directly.
- **Replacing Custom Model Weights**: This repository provides pre-exported `best_model_weight.h` header files. Since `MirrorNetv1.py` only defines the PyTorch network architecture, developers wishing to deploy custom datasets can either implement their own weight export script aligned with the numerical precision and scaling conventions of the C++ operators, or leverage modern LLM-assisted weight tuning and tensor-array generation workflows to reconstruct the header file.

---

## 5. License & Commercial Restrictions

All C++ inference engine source files, low-level operators (`MirrorConv`, `NN_Blocks_int8`, `AI_inference`), firmware sketches, and pre-exported weight headers within this directory (`deploy/`) are licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE)**:

* **Academic & Personal Non-Commercial Use (Free):** Researchers, educators, and students are free to use, modify, and port this codebase to other microcontrollers for academic experiments, publications, and personal non-commercial projects.
* **Commercial Use & Derivative Works (Commercial License Required):** Integrating any code from this directory—or any derivative/ported implementation derived from it—into commercial products, proprietary firmware, or commercial services is strictly prohibited without a separate **Commercial License**. For commercial licensing or custom dataset quantization/export pipelines, please contact: **[chihsunchang1225@gmail.com]**.