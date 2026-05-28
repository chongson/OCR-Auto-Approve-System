這是一份專為提交給教授設計的 **`README.md`** 模板。

整體採用高規格的學術與工業界標準（全英文撰寫），重點突出了你的**演算法亮點**（如 Checksum 校驗、Dual-Track 影像強化、Dynamic Anchor 定位），這能讓教授一眼看出這個專案不僅僅是套用 EasyOCR，而是有深度優化的影像處理邏輯。

你可以直接複製以下內容並儲存為專案根目錄下的 `README.md`：

---

```markdown
# HKID Card OCR Engine — Production API

An enterprise-grade, high-performance Optical Character Recognition (OCR) web service custom-built for extracting identity information from Hong Kong Identity Cards (HKID). Powered by **FastAPI**, **EasyOCR**, and **OpenCV**, this engine features an advanced dual-track image processing pipeline and structural checksum verification to overcome anti-counterfeiting background noise and common OCR optical misinterpretations.

---

## 🚀 Key Features

* **Structural Checksum Verification**: Implements the official HKID mathematical checksum algorithm to eliminate false positives in ID number parsing.
* **Adaptive Fallback Pipeline**: Utilizing dynamic anchor positioning relative to the birthdate, the engine executes localized `3x Bicubic upscaling`, `Gaussian smoothing`, and `Adaptive Gaussian Thresholding` to combat complex security micro-patterns.
* **Intelligent Text Alignment & Merging**: Reconstructs multi-line English names and aligns broken characters based on dynamic spatial bounding-box heuristics.
* **Production-Ready Architecture**: Asynchronous endpoint serving structured validation states via Pydantic schemas.

---

## 🛠️ System Architecture & Workflow

1.  **Image Standardization**: Rescales incoming binary streams to a uniform width ($1000\text{px}$) while preserving native aspect ratios.
2.  **Primary OCR Pass**: Performs global structural parsing to fetch spatial coordinates ($x, y, w, h$) and text semantics.
3.  **Heuristic Segmentation**: Segments elements into high-probability regions (Chinese Name, English Name, Birth Date, ID Number) based on relative geographic ratios.
4.  **Dynamic Anchor Fallback**: If the primary pass fails to resolve a valid HKID number due to optical noise, the engine crops a dynamic Region of Interest (ROI) relative to the Birth Date and applies the **Dual-Track Anti-Noise** sub-routine.

---

## 📦 Prerequisites & Installation

### Environment Requirements
* Python 3.8 or higher
* CPU/GPU (Configured for CPU execution by default for compatibility)

### Dependencies Installation
```bash
pip install fastapi uvicorn easyocr opencv-python numpy pydantic

```

---

## 💻 How to Run the Application

Start the local production server using Uvicorn:

```bash
python main.py

```

*The server will be initialized and hosted natively at `http://0.0.0.0:8000`.*

---

## 🔌 API Specification

### **POST** `/api/v1/verify/hkid`

Uploads an image file of an HKID card for synchronous extraction and validation.

#### **Request Constraints**

* **Content-Type**: `multipart/form-data`
* **Payload**: `file` (Binary Image: JPG, PNG, WebP)

#### **Response Schema (JSON)**

| Field | Type | Description |
| --- | --- | --- |
| `name_en` | `String (Optional)` | Sanitized and merged Full English Name (e.g., `CHAN TAI MAN, ALBERT`) |
| `name_cn` | `String (Optional)` | Extracted Traditional Chinese characters (e.g., `陳大文`) |
| `id_number` | `String (Optional)` | Validated HKID Number formatted with parentheses (e.g., `Z123456(A)`) |
| `birth_date` | `String (Optional)` | Normalized ISO date format `YYYY-MM-DD` |
| `status_msg` | `String` | API diagnostic metadata or execution state |

#### **Example Success Response**

```json
{
  "name_en": "CHAN TAI MAN",
  "name_cn": "陳大文",
  "id_number": "A123456(7)",
  "birth_date": "1995-07-21",
  "status_msg": "Processing completed successfully."
}

```

---

## 🧠 Core Algorithmic Highlights (For Review)

### 1. The HKID Checksum Formula

Each identity letter prefix is mapped to its corresponding alphabetic index plus structural weights. The script computes:


$$\text{Remainder} = \left( \sum (\text{Character Value} \times \text{Weight}) \right) \bmod 11$$


The calculated check digit must match the character wrapped inside the parenthesis, providing a robust mathematical boundary for text parsing.

### 2. Dual-Track Anti-Noise Mechanism

To neutralize the complex holographic security patterns embedded in modern smart card surfaces, the fallback mechanism runs two parallel pipelines on zoomed-in ROIs:

* **Track 1 (Multi-Channel Scaling)**: Converts a high-resolution 3x cubic-interpolated grayscale canvas back to standard 3-channel structures to boost EasyOCR deep-learning character recognition.
* **Track 2 (Adaptive Binarization)**: Couples low-pass Gaussian blurring with customized structural thresholds to completely isolate structural text strokes from background grain.

```

```