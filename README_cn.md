# MirrorNetv1

**MirrorNetv1** 官方 PyTorch 與零依賴裸機 C++ 推論實作：  
*"MirrorNetv1: An Ultra-Low Memory Architecture for Resource-Constrained Microcontrollers"*

[English](README.md) | 繁體中文

---

## 專案狀態 (Status)

⏳ **核心程式碼釋出準備中（正進行智慧財產權與預發布審查）**  
目前本倉庫已先行公開**實驗基準測試規範**、**硬體部署指南**與**雙軌授權條款**。核心 PyTorch 模型架構、預訓練權重以及 ESP32 裸機 C++ 推論引擎，將於論文修訂稿（R&R）送出時正式發布。

歡迎先點擊右上角 ⭐ **Star** 關注本專案，以便在完整程式碼上線時第一時間收到通知！

---

## 核心亮點與可用文件 (Highlights & Documentation)

* **極限低峰值 SRAM 佔用：** 專為 KB 級別資源受限微控制器（如 ESP32、ESP32-CAM）設計，無需依賴外部 PSRAM 即可穩定運行。
* **零依賴裸機 C++ 推論引擎：** 自建 INT8 量化算子（`MirrorConv`、`NN_Blocks_int8`）搭配靜態記憶體排程，完全不依賴 TensorFlow Lite Micro 或任何第三方推論框架。
* **目前已公開文件：**
  * 📋 [基準測試設定與實驗規範 (繁體中文版)](docs/BENCHMARKS_cn.md) | [English](docs/BENCHMARKS_en.md)（涵蓋論文 Sec. III-C 至 V-E 之訓練超參數、資料集切分與雙層對齊規範）
  * 🛠️ [ESP32 / 微控制器部署與移植指南 (繁體中文版)](deploy/README_cn.md) | [English](deploy/README.md)

---

## 倉庫目錄結構 (Repository Structure)

| 目錄 / 檔案 | 說明 | 授權條款 | 目前狀態 |
| :--- | :--- | :---: | :---: |
| `mirrornetv1/` | 核心 PyTorch 模型架構定義（`MirrorNetV1`） | MIT | 即將釋出 |
| `model/` | 預訓練 FP32 模型與權重（`Wake Vision`、`CIFAR-10`） | MIT | 即將釋出 |
| `example/` | PyTorch 模型載入與推論範例腳本 | MIT | 即將釋出 |
| `deploy/` | 裸機 INT8 C++ 推論引擎與 ESP32 韌體範例 | PolyForm NC 1.0.0 | 已公開部署文件 |
| `docs/` | 論文各章節訓練超參數、資料集切分與實驗對齊規範 | MIT | **已公開** |

---

## 授權條款與商業使用規範 (License & Commercial Use)

本倉庫採用**雙軌分層授權模式（Split-Licensing Model）**，在支持學術界自由重現研究與引用的同時，保護底層裸機嵌入式推論引擎之智慧財產權：

* **PyTorch 模型架構、預訓練權重與實驗文件（`mirrornetv1/`、`model/`、`example/`、`docs/`）**  
  採用 **[MIT License](LICENSE)** 授權。您可自由在學術研究或商業產品中使用、修改本模型架構與預訓練權重，並透過標準第三方推論引擎（如 TensorFlow Lite Micro、ONNX Runtime、ESP-DL 等）進行部署。

* **裸機 C++ 推論引擎與韌體實作（`deploy/`）**  
  採用 **[PolyForm Noncommercial License 1.0.0](deploy/LICENSE)** 授權：
  * **學術研究與個人非商業用途（免費）：** 歡迎學術機構、研究人員與學生免費使用、修改或移植至其他微控制器進行論文實驗、基準測試與個人非商業專案。
  * **商業用途與衍生開發（需購買商業授權）：** 嚴禁未經授權將 `deploy/` 目錄內之 C++ 原始碼（包含 `MirrorConv`、`NN_Blocks_int8`、`AI_inference` 等算子與記憶體排程實作）整合至商業產品、進行跨平台商業移植，或販售任何基於本目錄修改之衍生韌體。如需商業授權，請聯繫取得正式授權合約。

### 商業授權洽詢
如欲將裸機 C++ 推論引擎導入商業量產產品，或需要針對您自有資料集之客製化 INT8 量化與模型匯出管線，請聯繫：**chihsunchang1225@gmail.com**

---

## 引用格式 (Citation)

若本專案或論文對您的研究有所幫助，歡迎引用我們的工作：

> 核心架構與完整實驗目前已投稿至期刊，待正式接收後將於此處更新引用資訊。