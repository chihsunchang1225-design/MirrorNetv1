English | [繁體中文](README_cn.md)

# MirrorNetV1 Bare-Metal Embedded Deployment Guide (ESP32 / ESP32-CAM)

This directory contains the complete bare-metal C++ INT8 inference engine and hardware deployment firmware for **MirrorNetV1** on scalar microcontrollers without dedicated AI/SIMD vector acceleration instructions (Standard Scalar ESP32, Xtensa LX6 architecture).

All projects have **zero dependencies on TensorFlow Lite Micro, ESP-DL, or any third-party inference frameworks**, and require **no Wi-Fi or cloud connectivity**. Through hand-crafted low-level C++ operators and static buffer scheduling, a classic ESP32 is transformed into a standalone edge wake-vision sensor.

---

## 1. Deployment Projects & Test Dataset Overview

This directory includes **6 standalone compilable projects** and **1 static test sample set**, categorized into real-time camera wake-vision sensors and static paper benchmark verification:

### A. ESP32-CAM Real-Time Wake Vision Sensors (Wake Vision, INT8 Inference)
Standalone edge sensing modules designed for person presence detection, featuring built-in OV2640 camera drivers, image downsampling/quantization, dual-core task isolation, and physical GPIO hardware wake-up signal output:

| Project Directory | Width Multiplier ($\alpha$) | Input Resolution | Memory Strategy | Target Use Case & Characteristics |
| :--- | :---: | :---: | :---: | :--- |
| **`esp32_cam_wakevision_w0.5_48`** | `w0.5` | `48 × 48` | **Internal SRAM Only** | **Ultra-low latency choice** (`114 ms` pure inference, `~260 KB` free SRAM) |
| **`esp32_cam_wakevision_w1.0_48`** | `w1.0` | `48 × 48` | **Internal SRAM Only** | **Accuracy-speed sweet spot** (`246 ms` pure inference, `~242 KB` free SRAM) |
| **`esp32_cam_wakevision_w0.5_96`** | `w0.5` | `96 × 96` | **Internal SRAM Only** | High spatial detail internal-SRAM baseline (`457 ms` pure inference) |
| **`esp32_cam_wakevision_w1.0_96`** | `w1.0` | `96 × 96` | **SRAM + PSRAM** | High-capacity & high-resolution hybrid memory upper-bound verification |

### B. Paper Benchmark Verification Projects & Test Samples (CIFAR-10 Static Benchmark)
Corresponding to the Register Fusion ablation study in Section VI-B of the IEEE IoT-J manuscript, verifying zero memory fragmentation and deterministic latency across 10,000 consecutive inferences:
- **`esp32_cifar10_baseline`**: Unfused baseline (intermediate tensors written back to SRAM; `24.0 KB` inference SRAM footprint, `140.63 ms` per frame).
- **`esp32_cifar10_fused`**: Register-fused version (MirrorAct computed in-place within CPU registers; inference SRAM reduced to `16.0 KB`, `100.87 ms` per frame).
- **`test_sample/`**: **CIFAR-10 Static Verification Test Samples** (input test data derived from the public CIFAR-10 dataset and formatted as C static arrays, not proprietary inference code). Provided specifically for the two CIFAR-10 projects above to directly benchmark on-device inference latency, peak SRAM consumption, and numerical classification consistency without requiring an external camera sensor or SD card.

---

## 2. Hardware Specifications & Pinout

- **Target Board for Wake Vision Projects**: `AI-Thinker ESP32-CAM` (equipped with ESP32-S chip and OV2640 camera module).
- **Target Board for CIFAR-10 Projects**: Standard `ESP32 Dev Module` (no external camera or PSRAM required; directly loads `test_sample/` for performance benchmarking).
- **Hardware Wake Trigger Output (ESP32-CAM Projects Only)**:
  - **Default Pin**: `GPIO 13` (configurable via `#define WAKE_OUTPUT_PIN` at the top of the main `.ino` sketch).
  - **Trigger Logic**: **Active-HIGH** (outputs `3.3V HIGH` when person detection confidence $\ge 0.35$, otherwise remains `LOW`). Can be connected directly to the external interrupt pin (EXTI) of a host MCU (e.g., STM32, nRF52, or main application processor) to implement a system-wide sleep-and-wake architecture.
  - *(Note: When flashing or powering the ESP32-CAM via a USB-TTL adapter, ensure a stable 5V power supply to prevent brownout resets when the OV2640 camera initializes.)*

---

## 3. Build & Flash Configuration (Arduino IDE / PlatformIO)

To avoid memory fragmentation and stack overflows, please configure the board parameters according to your target project before compiling:

| Configuration | Wake Vision (`w0.5_48` / `w1.0_48` / `w0.5_96`) | Wake Vision (`w1.0_96`) | CIFAR-10 (`baseline` / `fused`) |
| :--- | :--- | :--- | :--- |
| **Board** | `AI Thinker ESP32-CAM` | `AI Thinker ESP32-CAM` | `ESP32 Dev Module` |
| **CPU Frequency** | `240MHz (WiFi/BT)` | `240MHz (WiFi/BT)` | `240MHz (WiFi/BT)` |
| **Flash Mode / Freq** | `DIO` / `80MHz` | `DIO` / `80MHz` | `QIO` / `80MHz` |
| **Partition Scheme** | `Huge APP (3MB No OTA/1MB SPIFFS)` | `Huge APP (3MB No OTA/1MB SPIFFS)` | `Default 4MB with spiffs` |
| **PSRAM** | **Disabled** (Not required) | **Enabled** (Required) | **Disabled** (Not required) |

---

## 4. Core C++ Inference Engine Architecture & Cross-Platform Porting

The inference core in each project directory is designed with **Zero Platform Lock-in**, relying solely on standard ISO C/C++ headers (`<stdint.h>`, `<cstdint>`, `<stdbool.h>`, `<cmath>`, `<algorithm>`) without any ESP-IDF or Arduino-specific API bindings:

| Core File | Responsibility & Description |
| :--- | :--- |
| **`MirrorConv.cpp` / `MirrorConv.h`** | Low-level `MirrorConv` convolution operator implementation. |
| **`NN_Blocks_int8.cpp` / `NN_Blocks_int8.h`** | Auxiliary neural network modules, including Stem convolution, Residual Connections, and Global Average Pooling (GAP). |
| **`AI_inference.h` / `AI_inference.cpp`** | Top-level inference API exposing a single entry function `run_inference(int8_t* image_data);` for one-call execution. |
| **`best_model_weight.h`** | Pre-quantized INT8 model weights and scaling parameters unrolled into static C arrays. |

### Cross-Platform Porting & Custom Model Weights
- **Seamless Porting to Other MCUs**: Simply copy the `.cpp` and `.h` files listed above into any standard C++11/14 development environment (such as **STM32**, **RP2040**, **nRF52**, or **RISC-V MCUs**), allocate the required static SRAM buffers in global memory (per the specifications documented in `AI_inference.h`), and invoke `run_inference()`.
- **Deploying Custom Model Weights**: This repository provides pre-exported `best_model_weight.h` header files. Since `MirrorNetv1.py` provides only the PyTorch model architecture definition, developers deploying custom datasets can implement their own weight export script aligned with the underlying C++ operator quantization precision and scaling rules, or leverage modern LLM-assisted quantization and tensor array generation workflows to reconstruct the header file.

---

## 5. License & Commercial Use Restrictions

This directory (`deploy/`) maintains a clear distinction between proprietary inference engine code and public benchmark test data:

- **Bare-Metal C++ Inference Engine & Firmware (Licensed under [PolyForm Noncommercial License 1.0.0](LICENSE))**:
  Applies to all custom C++ inference engine source code, operator implementations (`MirrorConv`, `NN_Blocks_int8`, `AI_inference`), firmware examples, and pre-exported weight headers (`best_model_weight.h`) inside this directory:
  - **Academic Research & Personal Non-Commercial Use (Free)**: Academic institutions, researchers, and students are welcome to freely use, modify, or port the code to other microcontrollers for paper experiments and benchmarking.
  - **Commercial Use & Derivative Works (Commercial License Required)**: Unauthorized use of the source code, static memory scheduling architecture, or any modified/ported derivative works from this directory in commercial products, internal corporate commercial projects, or mass production is strictly prohibited. For commercial licensing or custom model quantization/export services, please contact: **chihsunchang1225@gmail.com**.

- **Static Test Samples (`test_sample/`, Exempt from PolyForm Noncommercial Restrictions)**:
  The test tensors inside `test_sample/` originate from the public **CIFAR-10** dataset and are provided strictly as standard benchmark inputs (not proprietary code produced by this project), remaining governed by the original dataset's open-source terms (MIT License).