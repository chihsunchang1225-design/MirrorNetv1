# MirrorNetv1
Official PyTorch Implementation of MirrorNetv1

This repository will contain the official PyTorch implementation for the paper: "MirrorNetv1: An Ultra-Low Memory Architecture for
Resource-Constrained Microcontrollers"

## Status
⏳ **Coming Soon!** The code is currently under internal IP (Intellectual Property) review and clearance. The core implementation of MirrorNetv1, and the pre-trained weights will be released here upon publication.

Please ⭐ **Star** this repository and stay tuned for updates!

## License & Commercial Use

This repository adopts a **Split-Licensing Model** to support open academic research while protecting the bare-metal embedded inference engine:

* **PyTorch Model Architecture, Pretrained Weights & Benchmarks (`mirrornetv1/`, `model/`, `example/`, `docs/`)**  
  Licensed under the **MIT License**. You are free to use, modify, and deploy the model architecture or weights in commercial products using standard third-party runtimes (e.g., TensorFlow Lite Micro, ONNX Runtime, ESP-DL).

* **Bare-Metal C++ Inference Engine & Firmware (`deploy/`)**  
  Licensed under the **PolyForm Noncommercial License 1.0.0** (see [`deploy/LICENSE`](deploy/LICENSE)).  
  * **Academic & Personal Use (Free):** Free for academic research, teaching, benchmarking, and personal non-commercial projects.
  * **Commercial Use & Derivative Works (Paid License Required):** Any commercial use—including integrating `deploy/` source files into commercial products, porting/customizing the C++ operators (`MirrorConv`, `NN_Blocks_int8`, `AI_inference`) to other MCUs for commercial deployment, or selling derivative firmware—is strictly prohibited without a separate **Commercial License**.

### Commercial Licensing Inquiries
For commercial licensing of the bare-metal C++ inference engine or custom dataset quantization/export pipelines, please contact: **[chihsunchang1225@gmail.com]**