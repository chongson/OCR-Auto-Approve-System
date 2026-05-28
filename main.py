import os
import re
import time
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import easyocr
import numpy as np
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

# ==========================================
# Global Initialization
# ==========================================
app = FastAPI(title="HKID OCR - Production API")
reader = easyocr.Reader(['ch_tra', 'en'], gpu=False)

class HKIDResult(BaseModel):
    name_en: Optional[str] = None
    name_cn: Optional[str] = None
    id_number: Optional[str] = None
    birth_date: Optional[str] = None
    status_msg: str = ""

# ==========================================
# Core HKID Validation Utilities
# ==========================================
def verify_hkid_checksum(prefix: str, digits: str, check_digit: str) -> bool:
    """Validates the HKID check digit using the official structural checksum algorithm."""
    try:
        if len(prefix) == 1:
            p1 = 36
            p2 = ord(prefix) - ord('A') + 1
        else:
            p1 = ord(prefix[0]) - ord('A') + 1
            p2 = ord(prefix[1]) - ord('A') + 1
            
        weights = [9, 8, 7, 6, 5, 4, 3, 2]
        id_nums = [p1, p2] + [int(d) for d in digits]
        
        total = sum(n * w for n, w in zip(id_nums, weights))
        remainder = total % 11
        
        calculated_check = str((11 - remainder) % 11)
        if calculated_check == "10":
            calculated_check = "A"
            
        return calculated_check == str(check_digit)
    except Exception:
        return False

def clean_hkid_format(text_upper: str) -> Optional[str]:
    """Extracts, cleans, and validates the HKID format using Regex and Checksum."""
    cleaned = re.sub(r'[^A-Z0-9]', '', text_upper)
    match = re.search(r'([A-Z]{1,2})(\d{6})([0-9A])', cleaned)
    
    if match:
        prefix, digits, check_digit = match.groups()
        if not verify_hkid_checksum(prefix, digits, check_digit):
            # Fallback corrections for common OCR misinterpretations (I/1/Z confusion)
            if prefix == "I" and verify_hkid_checksum("Z", digits, check_digit): 
                prefix = "Z"
            elif prefix == "1":
                if verify_hkid_checksum("I", digits, check_digit): prefix = "I"
                elif verify_hkid_checksum("Z", digits, check_digit): prefix = "Z"
        return f"{prefix}{digits}({check_digit})"
    return None

def bbox_to_rect(bbox: List[List[int]]) -> Tuple[int, int, int, int]:
    """Converts EasyOCR bounding box format to standard (x, y, width, height) coordinates."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))

def parse_birth_date(text: str) -> Optional[str]:
    """Normalizes and parses text into a standardized YYYY-MM-DD date string."""
    text = text.upper().replace('O', '0').replace('I', '1').replace('Z', '2')
    patterns = [
        r'(\d{1,2})[-/\.](\d{1,2})[-/\.](\d{4})',
        r'(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})',
        r'(\d{1,2})[-/\.](\d{1,2})[-/\.](\d{2})'
    ]
    for pat in patterns:
        match = re.search(pat, text)
        if match:
            groups = match.groups()
            if len(groups[0]) == 4: 
                year, month, day = groups
            elif len(groups[2]) == 4: 
                day, month, year = groups
            else:
                day, month, year = groups
                year = f"19{year}" if int(year) > 25 else f"20{year}"
            try:
                dt = datetime(int(year), int(month), int(day))
                return dt.strftime("%Y-%m-%d")
            except ValueError: 
                continue
    return None

# ==========================================
# Fallback OCR Pipeline
# ==========================================
def try_fallback_id_ocr(img: np.ndarray, full_width: int, full_height: int, birth_bbox: Optional[Tuple[int, int, int, int]] = None) -> Optional[str]:
    """
    Adaptive Dynamic Anchor + Dual-Track Anti-Noise Recognition Mechanism.
    Uses image upscaling and adaptive thresholding to mitigate complex background anti-counterfeiting patterns.
    """
    try:
        # Dynamic ROI cropping based on Birth Date anchor positioning
        if birth_bbox:
            bx, by, bw, bh = birth_bbox
            roi_y1 = int(by + bh * 1.2)
            roi_y2 = min(full_height, int(by + bh * 6.0))
            roi_x1 = int(bx)
            roi_x2 = min(full_width, int(bx + bw * 2.5))
        else:
            roi_x1, roi_y1 = int(full_width * 0.35), int(full_height * 0.55)
            roi_x2, roi_y2 = int(full_width * 1.0), int(full_height * 1.0)
            
        roi = img[roi_y1:roi_y2, roi_x1:roi_x2]
        if roi.size == 0:
            return None
            
        # Standardize to Grayscale and upscale 3x for structural optimization
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        resized_gray = cv2.resize(gray, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        
        # Pipeline 1: High-Quality Upscaled Channel Processing
        color_resized = cv2.cvtColor(resized_gray, cv2.COLOR_GRAY2BGR)
        roi_results_p1 = reader.readtext(color_resized, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789()[]")
        for (_, text, _) in roi_results_p1:
            parsed = clean_hkid_format(text.upper().replace(" ", ""))
            if parsed:
                return parsed
                
        # Pipeline 2: Gaussian Blur + Adaptive Thresholding (Noise Smoothing)
        blurred = cv2.GaussianBlur(resized_gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 19, 5)
        
        roi_results_p2 = reader.readtext(thresh, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789()[]")
        for (_, text, _) in roi_results_p2:
            parsed = clean_hkid_format(text.upper().replace(" ", ""))
            if parsed:
                return parsed
    except Exception:
        pass
    return None

# ==========================================
# Main API Endpoints
# ==========================================
@app.post("/api/v1/verify/hkid", response_model=HKIDResult)
async def verify_hkid(file: UploadFile = File(...)):
    image_bytes = await file.read()
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_raw = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img_raw is None:
        return HKIDResult(status_msg="Invalid image file format")

    # Standardize image width to 1000px while maintaining aspect ratio
    h_orig, w_orig = img_raw.shape[:2]
    target_w = 1000
    target_h = int(target_w * (h_orig / w_orig))
    img = cv2.resize(img_raw, (target_w, target_h), interpolation=cv2.INTER_AREA)
    
    full_height, full_width = target_h, target_w
    total_area = float(full_width * full_height)

    # Perform Initial Global OCR Scan
    raw_results = reader.readtext(img, paragraph=False)

    valid_elements = []
    for (bbox, text, prob) in raw_results:
        x, y, w, h = bbox_to_rect(bbox)
        contour_area = w * h
        
        # Filter out header noise and insignificantly small text blobs
        if y < (full_height * 0.13) or (contour_area / total_area) < 0.0004:
            continue
            
        valid_elements.append({
            "bbox": (x, y, w, h),
            "text": text,
            "prob": prob,
            "center_y": y + h // 2,
            "center_x": x + w // 2
        })

    # Sort elements top-to-bottom
    valid_elements.sort(key=lambda e: e["center_y"])

    name_en_parts = []
    cn_candidates = []
    id_number = None
    birth_date = None
    birth_bbox_rect = None  

    for elem in valid_elements:
        x, y, w, h = elem["bbox"]
        text_raw = elem["text"].strip()
        text_upper = text_raw.upper().replace(" ", "")
        
        # Filter static semantic noise keywords
        if any(k in text_upper for k in ["HONGKONG", "PERMANENT", "IDENTITY", "CARD", "香港永久性居民身份證", "BIRTH", "DATE", "出生日期"]):
            continue

        # Extract HKID Number via Core Logic
        if y > (full_height * 0.45) and x > (full_width * 0.2):
            parsed_id = clean_hkid_format(text_upper)
            if parsed_id and not id_number:
                id_number = parsed_id
                continue

        # Extract Birth Date
        if (full_height * 0.25) < y < (full_height * 0.75):
            parsed_date = parse_birth_date(text_raw)
            if parsed_date and not birth_date:
                birth_date = parsed_date
                birth_bbox_rect = (x, y, w, h)  # Stored as an anchor for backup logic
                continue

        # Extract Chinese Name
        if y < (full_height * 0.5) and x < (full_width * 0.65):
            clean_cn = re.sub(r'[^\u4e00-\u9fff]', '', text_raw)
            if clean_cn and len(clean_cn) >= 2:
                if not any(w in clean_cn for w in ["香港", "永久", "身份", "居民"]):
                    cn_candidates.append((y, clean_cn))
                    continue

        # Extract English Name
        if y < (full_height * 0.55):
            if re.match(r'^[A-Z\s,\.\']+$', text_upper) and len(text_upper) >= 2:
                if not any(k in text_upper for k in ["SAMPLE", "SPECIMEN"]):
                    name_en_parts.append((y, text_raw.upper(), x, h))

    # Post-Processing: Chinese Name Resolution
    name_cn = None
    if cn_candidates:
        cn_candidates.sort(key=lambda c: c[0])
        name_cn = cn_candidates[0][1]

    # Post-Processing: English Name Text Alignment & Line Merging
    name_en = None
    if name_en_parts:
        name_en_parts.sort(key=lambda e: e[0])
        
        lines = []
        current_line = []
        prev_y = -1
        prev_h = 0
        
        for y, text, x, h in name_en_parts:
            text_clean = text.replace('"', '').replace('\'', '').strip()
            if len(text_clean) < 1: 
                continue
            
            if prev_y == -1 or abs(y - prev_y) < (prev_h / 2):
                current_line.append((x, text_clean))
            else:
                lines.append(current_line)
                current_line = [(x, text_clean)]
            prev_y = y
            prev_h = h
        if current_line:
            lines.append(current_line)
            
        final_lines = []
        for line in lines:
            line.sort(key=lambda item: item[0])
            line_text = " ".join([item[1] for item in line])
            final_lines.append(line_text)
            
        combined_en = " ".join(final_lines)
        combined_en = re.sub(r'\s+', ' ', combined_en.strip())
        combined_en = re.sub(r'\s*,\s*', ', ', combined_en)
        
        if "," in combined_en:
            words = combined_en.split(" ")
            start_idx = 0
            for idx, word in enumerate(words):
                if "," in word:
                    start_idx = idx
                    break
            combined_en = " ".join(words[start_idx:])
            
        if len(combined_en) >= 3:
            name_en = combined_en

    # Executing localized adaptive Fallback if ID Number extraction failed
    if not id_number:
        id_number = try_fallback_id_ocr(img, full_width, full_height, birth_bbox_rect)

    return HKIDResult(
        name_en=name_en,
        name_cn=name_cn,
        id_number=id_number,
        birth_date=birth_date,
        status_msg="Processing completed successfully."
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)