[English](README.md) | 繁體中文

# MirrorNetV1 嵌入式裸機部署指南（ESP32 / ESP32-CAM）

本目錄收錄 **MirrorNetV1** 在無專用 AI/SIMD 向量加速指令集之標量微控制器（Standard Scalar ESP32，Xtensa LX6 架構）上的完整 C++ 裸機 INT8 推論引擎與硬體部署韌體。

所有專案均**不依賴 TensorFlow Lite Micro、ESP-DL 或任何第三方推論框架**，亦**無需連接 Wi-Fi 或雲端伺服器**，透過手寫底層 C++ 算子與靜態緩衝區排程，將經典 ESP32 轉化為獨立運作的邊緣視覺喚醒感測器（Standalone Wake Vision Sensor）。

---

## 1. 部署專案與測試資料總覽

本目錄共包含 **6 個獨立可編譯專案**與 **1 組靜態測試樣本集**，分為「即時相機視覺喚醒感測器」與「論文靜態基準驗證」兩大類：

### A. ESP32-CAM 即時視覺喚醒感測器（Wake Vision, INT8 量化推論）
針對人員存在偵測（Person Detection）設計的獨立邊緣感測模組，內建 OV2640 相機驅動、影像降採樣量化、雙核任務隔離與實體 GPIO 硬體喚醒訊號輸出：

| 專案目錄 | 模型寬度 ($\alpha$) | 輸入解析度 | 記憶體配置策略 | 定位與適用場景 |
| :--- | :---: | :---: | :---: | :--- |
| **`esp32_cam_wakevision_w0.5_48`** | `w0.5` | `48 × 48` | **純內部 SRAM** | **極致低延遲首選**（純推論 `114 ms`，剩餘 SRAM 高達 `~260 KB`） |
| **`esp32_cam_wakevision_w1.0_48`** | `w1.0` | `48 × 48` | **純內部 SRAM** | **精度與速度黃金甜蜜點**（純推論 `246 ms`，剩餘 SRAM `~242 KB`） |
| **`esp32_cam_wakevision_w0.5_96`** | `w0.5` | `96 × 96` | **純內部 SRAM** | 高空間細節純內部 SRAM 基準線（純推論 `457 ms`） |
| **`esp32_cam_wakevision_w1.0_96`** | `w1.0` | `96 × 96` | **SRAM + PSRAM** | 大容量與高解析度混合記憶體擴展上限驗證 |

### B. 論文基準驗證專案與測試樣本（CIFAR-10 靜態測試）
對應 IEEE IoT-J 論文 Section VI-B 之暫存器融合（Register Fusion）消融實驗，於連續 10,000 次推論中驗證零記憶體碎片化與確定性延遲：
- **`esp32_cifar10_baseline`**：未融合基準版（中間張量落盤至 SRAM，推論 SRAM 佔用 `24.0 KB`，單幀 `140.63 ms`）。
- **`esp32_cifar10_fused`**：暫存器融合版（MirrorAct 於 CPU 暫存器內原地計算，推論 SRAM 降至 `16.0 KB`，單幀 `100.87 ms`）。
- **`test_sample/`**：**CIFAR-10 靜態驗證測試樣本集**（取自公開 CIFAR-10 資料集並轉換為 C 靜態陣列之純輸入測試資料，非本專案專有推論程式碼）。專供上述兩個 CIFAR-10 專案在無需外接相機感測器或 SD 卡的條件下，直接進行端上推論速度（Latency）、峰值 SRAM 佔用量與分類數值一致性之基準性能驗證。

---

## 2. 硬體規格與腳位定義

- **Wake Vision 專案目標開發板**：`AI-Thinker ESP32-CAM`（搭載 ESP32-S 晶片與 OV2640 鏡頭模組）。
- **CIFAR-10 專案目標開發板**：標準 `ESP32 Dev Module`（無需外接鏡頭與 PSRAM，直接載入 `test_sample/` 進行效能基準測試）。
- **硬體喚醒觸發腳位（Wake Trigger Output，僅 ESP32-CAM 專案）**：
  - **預設腳位**：`GPIO 13`（可在主程式 `.ino` 頂部修改 `#define WAKE_OUTPUT_PIN`）。
  - **觸發邏輯**：**Active-HIGH**（當偵測到人員信心度 $\ge 0.35$ 時輸出 `3.3V HIGH`，否則維持 `LOW`），可直接連接至主控 MCU（如 STM32、nRF52 或其他主處理器）的外部中斷腳位（EXTI），實現全系統休眠喚醒架構。
  - *(註：燒錄 ESP32-CAM 時若透過 USB-TTL 供電，請確保 5V 電源供應穩定，避免 OV2640 啟動瞬間壓降導致晶片重啟。)*

---

## 3. 編譯與燒錄設定（Arduino IDE / PlatformIO）

為避免記憶體碎片化與堆疊溢位，編譯前請務必依據目標專案調整開發板參數：

| 設定項目 | Wake Vision (`w0.5_48` / `w1.0_48` / `w0.5_96`) | Wake Vision (`w1.0_96`) | CIFAR-10 (`baseline` / `fused`) |
| :--- | :--- | :--- | :--- |
| **Board（開發板）** | `AI Thinker ESP32-CAM` | `AI Thinker ESP32-CAM` | `ESP32 Dev Module` |
| **CPU Frequency** | `240MHz (WiFi/BT)` | `240MHz (WiFi/BT)` | `240MHz (WiFi/BT)` |
| **Flash Mode / Freq** | `DIO` / `80MHz` | `DIO` / `80MHz` | `QIO` / `80MHz` |
| **Partition Scheme** | `Huge APP (3MB No OTA/1MB SPIFFS)` | `Huge APP (3MB No OTA/1MB SPIFFS)` | `Default 4MB with spiffs` |
| **PSRAM** | **Disabled**（無需 PSRAM） | **Enabled**（必須開啟） | **Disabled**（無需 PSRAM） |

---

## 4. 核心 C++ 推論引擎架構與跨平台移植

每個專案目錄下的推論核心均採用**零平台相依（Zero Platform Lock-in）**設計，僅依賴標準 ISO C/C++ 函式庫（`<stdint.h>`、`<cstdint>`、`<stdbool.h>`、`<cmath>`、`<algorithm>`），未綁定任何 ESP-IDF 或 Arduino 專屬 API：

| 核心檔案 | 功能職責說明 |
| :--- | :--- |
| **`MirrorConv.cpp` / `MirrorConv.h`** | 底層 `MirrorConv` 卷積算子運算實作。 |
| **`NN_Blocks_int8.cpp` / `NN_Blocks_int8.h`** | 一般其他模組，包含 Stem 卷積、殘差連接（Residual Connection）與全局平均池化（GAP）。 |
| **`AI_inference.h` / `AI_inference.cpp`** | 頂層推論接口，提供單一函式 `run_inference(int8_t* image_data);` 供主程式一鍵呼叫。 |
| **`best_model_weight.h`** | 預先量化完成並展開為 C 靜態陣列的 INT8 模型權重與縮放參數。 |

### 跨平台移植與自訂模型權重
- **無痛移植至其他 MCU**：只需將上述 `.cpp` 與 `.h` 檔案複製到任何支援標準 C++11/14 的開發環境（如 **STM32**、**RP2040**、**nRF52** 或 **RISC-V MCU**），並在主程式全域空間配置所需的靜態 SRAM 緩衝區（依據 `AI_inference.h` 標頭註解規格），即可直接呼叫 `run_inference()` 執行推論。
- **替換自訂模型權重**：本倉庫提供預先匯出完成的 `best_model_weight.h` 權重標頭檔；由於 `MirrorNetv1.py` 僅提供 PyTorch 網路架構定義，若需部署自訂資料集，開發者可自行實作對齊底層 C++ 算子數值精度與縮放規則的權重匯出腳本，或結合現代 LLM 輔助權重微調與張量陣列生成流程來重構該標頭檔。

---

## 5. 授權條款與商業使用限制（License）

本目錄（`deploy/`）採嚴格的權屬區分：

- **C++ 推論引擎與韌體實作（採用 [PolyForm Noncommercial License 1.0.0](LICENSE) 授權）**：
  適用於本目錄內之所有自研 C++ 推論引擎原始碼、算子實作（`MirrorConv`、`NN_Blocks_int8`、`AI_inference`）、韌體範例與預匯出模型權重標頭檔（`best_model_weight.h`）：
  - **學術研究與個人非商業用途（免費）**：歡迎學術機構、研究人員與學生免費使用、修改或移植至其他微控制器進行論文實驗與基準測試。
  - **商業用途與衍生開發（需購買商業授權）**：嚴禁未經授權將上述程式碼、記憶體排程架構或任何基於本目錄修改／移植之衍生版本用於商業產品開發、企業內部商業專案或量產出貨。如需商業授權或客製化模型量化匯出服務，請聯繫：**chihsunchang1225@gmail.com**。

- **靜態測試樣本集（`test_sample/`，不受 PolyForm 非商業條款限制）**：
  `test_sample/` 內之測試張量源自公開的 **CIFAR-10** 資料集，僅作為評估效能的標準輸入資料（非本專案專有產出），其使用遵循原資料集之開源授權規範（MIT License）。