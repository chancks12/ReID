# People Counter with Attribute-Based Filtering

단일 카메라 영상에서 사람을 탐지·추적하고, 옷 색상 속성으로 특정 대상만 선별하여 카운팅하는 시스템입니다.

---

## 시스템 구조

```
영상 입력
    ↓
YOLO11m (Detection)         # 사람 bbox 검출
    ↓
ByteTrack (Tracking)        # 프레임 간 track_id 부여
    ↓
OSNet x0.25 (ReID)          # 동일인 재식별 (화면 재진입 대응)
    ↓
HSV 색상 분류               # 상의 색상 분류 (8가지)
    ↓
속성 필터링 + 카운팅        # 라인 크로싱 기반 카운팅
    ↓
시각화 + CSV 로그 저장
```

---

## 개발 환경

- Python 3.12.10
- CUDA 12.9
- NVIDIA GeForce RTX 2060 SUPER (8GB)
- Windows 11

---

## 설치 방법

### 1. 저장소 클론

```bash
git clone https://github.com/<your-username>/PeopleCounter.git
cd PeopleCounter
```

### 2. 가상환경 생성 (선택)

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

### 3. PyTorch 설치 (CUDA 12.4)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 4. 나머지 패키지 설치

```bash
pip install -r requirements.txt
```

---

## 구동 방법

### 기본 실행

```bash
python main.py
```

### 옵션

```bash
# 영상 파일 지정
python main.py --source assets/video.mp4

# 색상 필터 적용 (blue 옷 입은 사람만 카운팅)
python main.py --filter-color blue

# 웹캠 사용
python main.py --source 0

# 미리보기 창 없이 실행
python main.py --no-window

# 출력 영상 경로 지정
python main.py --output assets/result.mp4
```

### config.py 주요 설정

```python
# 영상 소스
SOURCE = "assets/video.mp4"

# 카운팅 라인 방향
LINE_MODE = "diagonal"   # "horizontal" | "vertical" | "diagonal"

# 대각선 라인 위치 (화면 비율 0.0~1.0)
LINE_START = (1.0, 0.60)
LINE_END   = (0.0, 0.78)

# 색상 필터 (None = 전체 카운팅)
FILTER_COLOR = None   # "red"|"blue"|"black"|"white"|"gray"|"green"|"yellow"|"orange"

# ReID 임계값
REID_THRESHOLD = 0.70
```

---

## 지원 색상

| 색상 | 키워드 |
|------|--------|
| 빨강 | `red` |
| 파랑 | `blue` |
| 초록 | `green` |
| 노랑 | `yellow` |
| 주황 | `orange` |
| 검정 | `black` |
| 흰색 | `white` |
| 회색 | `gray` |

---

## 출력 결과

### 실시간 화면

- 사람 bbox + 색상 라벨
- ReID ID (R:번호)
- 카운팅 라인
- 좌상단 패널: Unique Persons / DOWN / UP / TOTAL / 색상 분포

### 터미널 로그

```
[NEW]   tid:  1  blue      (frame 12)
[CROSS] tid:  1  ↓  blue      (frame 87)
[EXIT]  tid:  3  orange    (frame 210)

[성능]
  평균 속도    : 24.9 FPS
  YOLO + Track : 27.9 ms/frame
  ReID 매칭    : 2.5 ms/frame
  속성 분류    : 0.3 ms/frame
  시각화       : 3.6 ms/frame

[카운팅 결과]
  DOWN  (in)  : 12
  UP    (out) : 0
  TOTAL       : 12
```

### CSV 로그 (`logs/` 폴더)

- `all_YYYYMMDD_HHMMSS.csv` : 전체 등장 인원
- `crossed_YYYYMMDD_HHMMSS.csv` : 라인 통과 인원

---

## 기술 스택 및 설계 결정

### Detection: YOLO11m + ByteTrack
- YOLO11m 선택 이유: nano 대비 정확도 향상, 2060 Super에서 25fps 이상 유지 가능
- ByteTrack: 프레임 간 track_id 안정적 유지, 가려짐(occlusion) 대응

### ReID: OSNet x0.25
- 사람 재식별 전용 경량 모델
- 화면에서 사라졌다 재진입하는 인물 동일인 인식
- EMA(지수이동평균)로 특징 벡터 안정적 갱신

### 색상 분류: HSV 규칙 기반
- 상체 영역(bbox 상단 45%) 추출
- CLAHE 밝기 보정으로 거리/조명 변화 대응
- 8가지 색상 범위 HSV 매칭

### 카운팅 방식
- **라인 크로싱**: 대각선/가로/세로 라인을 bbox 하단(발 위치) 기준으로 감지
- **track_id 기반**: ByteTrack ID 기준 중복 카운팅 방지
- **카운팅 방향**: `COUNT_DIRECTION`으로 단방향/양방향 설정 가능

### 성능 최적화
- 신규 track_id 등장 시에만 색상 분류 실행 (매 프레임 X)
- ReID는 30프레임마다 갱신 (매 프레임 X)
- YOLO 입력 해상도 960으로 제한 (속도/정확도 균형)
- 4K 영상 자동 리사이즈 (비율 유지)

---

## 한계 및 개선 방향

- HSV 색상 분류는 조명 환경에 따라 오차 발생 가능 (특히 파란색 계열)
- 여러 사람이 완전히 겹치면 단일 bbox로 탐지될 수 있음
- ReID 정확도는 카메라 각도/조명 변화에 민감

---

## 파일 구조

```
PeopleCounter/
├── main.py          # 실행 진입점
├── tracker.py       # YOLO11m + ByteTrack
├── reid.py          # OSNet x0.25 ReID
├── attributes.py    # HSV 색상 분류
├── counter.py       # 라인 크로싱 카운팅
├── person_log.py    # 인물 로그 + CSV 저장
├── visualizer.py    # 시각화
├── config.py        # 설정값
├── requirements.txt
└── assets/          # 영상 파일
```
