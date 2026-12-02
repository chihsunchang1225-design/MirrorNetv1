# MirrorNetv1

Official PyTorch and Zero-Dependency Bare-Metal C++ Inference Implementation of **MirrorNetv1**:  
*"MirrorNetv1: An Ultra-Low Memory Architecture for Resource-Constrained Microcontrollers"*

English | [繁體中文](README_cn.md)

---

## Status

⏳ **Core Code Release Pending (Under IP & Pre-Release Clearance)**  
The **experimental benchmark protocols**, **hardware deployment guides**, and **split-licensing terms** are now publicly available in this repository. The core PyTorch model architecture, pre-trained weights, and ESP32 bare-metal C++ inference engine will be officially released upon manuscript revision (R&R) submission.

Please click ⭐ **Star** in the top-right corner to follow this project and receive notifications as soon as the full codebase goes live!

---

## Highlights & Documentation

- **Ultra-Low Peak SRAM Footprint:** Designed specifically for kilobyte-scale, resource-constrained microcontrollers (e.g., ESP32, ESP32-CAM), running stably without relying on external PSRAM.
- **Zero-Dependency Bare-Metal C++ Inference Engine:** Custom INT8 quantized operators (`MirrorConv`, `NN_Blocks_int8`) paired with static memory scheduling—completely free of TensorFlow Lite Micro or any third-party inference runtime overhead.
- **Currently Available Documentation:**
  - 📋 [Benchmark Configurations & Experimental Protocols (English)](docs/BENCHMARKS_en.md) | [繁體中文版](docs/BENCHMARKS_cn.md) *(Covers training hyperparameters, dataset splits, and two-tier alignment protocols from Sec. III-C to V-E of the paper)*
  - 🛠️ [ESP32 / Microcontroller Deployment & Porting Guide (English)](deploy/README.md) | [繁體中文版](deploy/README_cn.md)

---

## Repository Structure

| Directory / File | Description | License | Status |
| :--- | :--- | :---: | :---: |
| `mirrornetv1/` | Core PyTorch model architecture definitions (`MirrorNetV1`) | MIT | Releasing Soon |
| `model/` | Pre-trained FP32 models and weights (`Wake Vision`, `CIFAR-10`) | MIT | Releasing Soon |
| `example/` | PyTorch model loading and inference example scripts | MIT | Releasing Soon |
| `deploy/` | Bare-metal INT8 C++ inference engine and ESP32 firmware examples | PolyForm NC 1.0.0 | Deployment Docs Available |
| `docs/` | Training hyperparameters, dataset splits, and experimental alignment protocols | MIT | **Available** |

---

## License & Commercial Use

This repository adopts a **Split-Licensing Model** to support open academic reproducibility and citation while protecting the intellectual property of the underlying bare-metal embedded inference engine:

- **PyTorch Model Architecture, Pre-Trained Weights & Documentation (`mirrornetv1/`, `model/`, `example/`, `docs/`)**  
  Licensed under the **[MIT License](LICENSE)**. You are free to use, modify, and deploy this model architecture and pre-trained weights in academic research or commercial products via standard third-party inference runtimes (e.g., TensorFlow Lite Micro, ONNX Runtime, ESP-DL).

- **Bare-Metal C++ Inference Engine & Firmware Implementation (`deploy/`)**  
  Licensed under the **[PolyForm Noncommercial License 1.0.0](deploy/LICENSE)**:
  - **Academic Research & Personal Non-Commercial Use (Free):** Academic institutions, researchers, and students are welcome to freely use, modify, or port the code to other microcontrollers for paper experiments, benchmarking, and personal non-commercial projects.
  - **Commercial Use & Derivative Works (Commercial License Required):** Unauthorized integration of the C++ source code inside `deploy/` (including `MirrorConv`, `NN_Blocks_int8`, `AI_inference` operators, and static memory scheduling implementations) into commercial products, cross-platform commercial porting, or selling derivative firmware is strictly prohibited without obtaining a formal **Commercial License**.

### Commercial Licensing Inquiries
To integrate the bare-metal C++ inference engine into commercial mass-production products, or to request custom INT8 quantization and model export pipelines for your proprietary datasets, please contact: **chihsunchang1225@gmail.com**

---

## Citation

If this project or paper is helpful to your research, we welcome you to cite our work:

> The core architecture and comprehensive experiments have been submitted to a journal. Citation details will be updated here upon official acceptance.