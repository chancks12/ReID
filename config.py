# config.py

# ── 입력 ──────────────────────────────────────────
SOURCE = "assets/45353-448489443_medium.mp4"

# ── Detection ─────────────────────────────────────
YOLO_MODEL     = "yolo11m.pt"
CONF_THRESHOLD = 0.4
IOU_THRESHOLD  = 0.3

# ── Counting Line ─────────────────────────────────
# LINE_MODE 선택:
#   "horizontal" - 가로선 (상하 이동)
#   "vertical"   - 세로선 (좌우 이동)
#   "diagonal"   - 대각선 (두 점 직접 지정)
LINE_MODE = "diagonal"

# diagonal 모드: 화면 비율로 두 점 지정 (0.0~1.0)
LINE_START = (1.0, 0.60)
LINE_END   = (0.0, 0.78)

# horizontal/vertical 모드용
LINE_AXIS     = "horizontal"
LINE_POSITION = 0.75

# 카운팅 방향: "both" | "down" | "up"
COUNT_DIRECTION = "down"

# ── 퇴장 영역 기반 카운팅 ──────────────────────────
# 트래킹 소실 시 마지막 위치가 이 영역이면 카운팅
EXIT_ZONE_ENABLED = False
EXIT_ZONE_X = 0.5   # 화면 오른쪽 50% 이상
EXIT_ZONE_Y = 0.6   # 화면 아래쪽 60% 이상

# ── 속성 필터 ──────────────────────────────────────
FILTER_COLOR = None   # "red"|"blue"|"black"|"white"|"gray"|"green"|"yellow"|"orange"|None

# ── ReID ──────────────────────────────────────────
REID_THRESHOLD   = 0.70   # OSNet 기준
REID_GALLERY_TTL = 300

# ── HSV 색상 범위 ──────────────────────────────────
HSV_RANGES = {
    "red":    [((0,   60,  60), (10,  255, 255)),
               ((170, 60,  60), (180, 255, 255))],
    "blue":   [((90,  20,  30), (130, 255, 255))],
    "green":  [((40,  50,  40), (80,  255, 220))],
    "yellow": [((20,  60,  80), (35,  255, 255))],
    "orange": [((10,  80,  80), (20,  255, 255))],
    "black":  [((0,   0,   0),  (180, 255, 55))],
    "white":  [((0,   0,  200), (180, 18,  255))],
    "gray":   [((0,   0,   55), (180, 35,  195))],
}

# ── 출력 ──────────────────────────────────────────
SHOW_WINDOW = True
SAVE_OUTPUT = True
OUTPUT_PATH = "assets/output.mp4"
LOG_DIR     = "logs"
