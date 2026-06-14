# attributes.py
import cv2
import numpy as np
import config as _config

# config에서 HSV 범위 로드
_HSV_RANGES = _config.HSV_RANGES
_MIN_RATIO  = 0.08


def _normalize_brightness(crop):
    """CLAHE로 밝기 보정 (거리에 따른 밝기 변화 완화)"""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def classify_color(frame, bbox) -> str:
    """상체 영역(상단 45%) HSV 기반 색상 분류"""
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    w = x2 - x1
    if h <= 0 or w <= 0:
        return "unknown"

    crop = frame[y1: y1 + int(h * 0.45), x1:x2]
    if crop.size == 0:
        return "unknown"

    crop  = _normalize_brightness(crop)
    hsv   = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    total = crop.shape[0] * crop.shape[1]

    scores = {}
    for color, ranges in _HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        scores[color] = int(np.sum(mask > 0))

    best = max(scores, key=scores.get)
    return best if scores[best] >= total * _MIN_RATIO else "unknown"


class AttributeClassifier:
    """HSV 기반 색상 분류기"""

    def __init__(self):
        print("[Attr] HSV color classifier (lightweight mode)")

    def classify_batch(self, frame, bboxes: list) -> list:
        return [{"color": classify_color(frame, b)} for b in bboxes]


def debug_hsv(frame, bbox):
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    crop = frame[y1: y1 + int(h * 0.45), x1:x2]
    if crop.size == 0:
        return
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    cy, cx = hsv.shape[0] // 2, hsv.shape[1] // 2
    r = hsv[max(0, cy-5):cy+5, max(0, cx-5):cx+5]
    print(f"[HSV DEBUG] mean H:{r[:,:,0].mean():.1f} "
          f"S:{r[:,:,1].mean():.1f} V:{r[:,:,2].mean():.1f}")
