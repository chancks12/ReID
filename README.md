# People Counter with Attribute-Based Filtering & ReID

단일 카메라 영상에서 사람을 탐지·추적하고, **옷 색상 속성으로 특정 대상만 선별하여 카운팅**하는 시스템입니다.

---

## 문제 정의

### 핵심 과제
피플 카운터를 구현할 때 마주하는 세 가지 핵심 문제:

1. **중복 카운팅 문제**: 같은 사람이 화면에서 잠시 사라졌다 재등장하면 새로운 사람으로 카운팅됨
2. **속성 분류 신뢰도**: 거리·조명 변화에 따라 같은 옷도 다른 색으로 인식될 수 있음
3. **정면 카메라 특성**: 위에서 내려다보는 CCTV와 달리, 정면 카메라는 사람이 겹치거나 서로를 가리는 상황이 빈번함

### 해결 방향
- **ReID(OSNet x0.25)**: 화면 재진입 인물을 동일인으로 식별, 중복 카운팅 방지
- **HSV 색상 분류 + CLAHE 보정**: 조명 변화에 강인한 색상 분류
- **발 위치(bbox 하단) 기준 크로싱**: 정면 카메라에서 가려짐 문제를 최소화
- **track_id 기반 카운팅**: ByteTrack ID 기준으로 카운팅하여 안정성 확보

---

## 시스템 아키텍처

```
영상 입력 (파일 / 웹캠)
        ↓
YOLO11m ─── 사람 bbox 검출 (person class only)
        ↓
ByteTrack ── 프레임 간 track_id 부여 및 유지
        ↓
OSNet x0.25 ─ 동일인 재식별 (Re-Identification)
        ↓
HSV 분류기 ── 상의 색상 분류 (8종 / CLAHE 밝기 보정)
        ↓
PeopleCounter ─ 라인 크로싱 감지 (발 위치 기준)
        ↓
시각화 + CSV 로그 저장
```

---

## 개발 환경

| 항목 | 사양 |
|------|------|
| OS | Windows 11 |
| Python | 3.12.10 |
| GPU | NVIDIA RTX 2060 SUPER (8GB VRAM) |
| CUDA | 12.9 |
| PyTorch | 2.6.0+cu124 |

---

## 설치 방법

### 1. 저장소 클론

```bash
git clone https://github.com/<your-username>/PeopleCounter.git
cd PeopleCounter
```

### 2. 가상환경 생성

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac
```

### 3. PyTorch 설치 (CUDA 12.4)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

> CPU 환경: `pip install torch torchvision torchaudio`

### 4. 나머지 패키지 설치

```bash
pip install -r requirements.txt
```

> YOLO 모델(`yolo11m.pt`)과 OSNet 모델은 첫 실행 시 자동 다운로드됩니다.

---

## 구동 방법

### 기본 실행

```bash
python main.py
```

### 명령줄 옵션

```bash
# 영상 파일 지정
python main.py --source assets/video.mp4

# 특정 색상만 카운팅 (파란 옷 입은 사람만)
python main.py --filter-color blue

# 웹캠 사용
python main.py --source 0

# 미리보기 없이 실행
python main.py --no-window

# 출력 영상 경로 지정
python main.py --output assets/result.mp4
```

### config.py 주요 설정

```python
SOURCE = "assets/video.mp4"       # 영상 소스

# 카운팅 라인 모드
LINE_MODE  = "diagonal"            # "horizontal" | "vertical" | "diagonal"
LINE_START = (1.0, 0.60)          # 대각선 시작점 (x비율, y비율)
LINE_END   = (0.0, 0.78)          # 대각선 끝점
COUNT_DIRECTION = "down"           # "both" | "down" | "up"

# 색상 필터
FILTER_COLOR = None                # None = 전체 | "blue" | "red" | ...

# ReID
REID_THRESHOLD   = 0.70           # 동일인 판단 유사도 임계값
REID_GALLERY_TTL = 300            # 갤러리 유지 프레임 수
```

---

## 지원 색상

| 색상 | 키워드 | HSV 범위 |
|------|--------|----------|
| 빨강 | `red` | H: 0-10, 170-180 |
| 파랑 | `blue` | H: 90-130 |
| 초록 | `green` | H: 40-80 |
| 노랑 | `yellow` | H: 20-35 |
| 주황 | `orange` | H: 10-20 |
| 검정 | `black` | V: 0-55 |
| 흰색 | `white` | S: 0-18, V: 200+ |
| 회색 | `gray` | S: 0-35, V: 55-195 |

---

## 성능 검증

### 측정 환경
- 영상: 1280×720, 30fps 보행자 영상
- GPU: RTX 2060 SUPER

### 처리 속도

| 단계 | 처리 시간 |
|------|----------|
| YOLO11m + ByteTrack | ~28 ms/frame |
| OSNet ReID | ~2.5 ms/frame |
| HSV 색상 분류 | ~0.3 ms/frame (신규 ID만) |
| 시각화 | ~3.6 ms/frame |
| **평균 FPS** | **~25 FPS** |

### 설계별 성능 트레이드오프

| 선택 | 대안 | 선택 이유 |
|------|------|----------|
| YOLO11m | YOLO11n | 정확도 우선, RTX 2060에서 25fps 유지 가능 |
| OSNet x0.25 | ResNet-18 | ReID 전용 경량 모델, 더 정교한 특징 추출 |
| HSV 규칙 기반 | CLIP zero-shot | 속도 우선 (0.3ms vs ~20ms), 실시간 처리에 적합 |
| 발 위치(y2) 기준 | bbox 중심 기준 | 정면 카메라에서 실제 지면 위치와 일치 |
| track_id 기반 카운팅 | reid_id 기반 | ByteTrack 안정성이 높아 카운팅 신뢰도 확보 |

---

## 출력 결과

### 실시간 화면
- 사람 bbox + 색상 라벨 + ReID 번호
- 카운팅 라인 (대각선/가로/세로)
- 좌상단 패널: Unique Persons / DOWN / UP / TOTAL / 색상 분포

### 터미널 로그

```
[NEW]   tid:  1  blue      (frame 12)
[CROSS] tid:  1  ↓  blue   (frame 87)

[성능]
  평균 속도    : 24.9 FPS
  YOLO + Track : 27.9 ms/frame
  ReID 매칭    : 2.5 ms/frame
  속성 분류    : 0.3 ms/frame  (신규 ID만 실행)
  시각화       : 3.6 ms/frame

[카운팅 결과]
  DOWN  (in)  : 12
  UP    (out) : 0
  TOTAL       : 12
```

### CSV 로그 (`logs/` 폴더)

- `all_YYYYMMDD_HHMMSS.csv` : 전체 등장 인원 (track_id, 등장 시각, 색상)
- `crossed_YYYYMMDD_HHMMSS.csv` : 라인 통과 인원 (방향, 통과 시각, 색상)

---

## 개발 과정

### 1단계: 기반 파이프라인 구축
YOLO11m + ByteTrack으로 기본 탐지·추적 파이프라인 구성. nano 모델 대비 medium 모델이 정확도 면에서 우수하면서 RTX 2060에서 25fps 이상 유지 가능함을 확인.

### 2단계: ReID 통합
처음 ResNet-18로 ReID를 구현했으나, 일반 이미지 분류 모델이라 사람 재식별에 최적화되지 않은 한계 발견. ReID 전용 경량 모델인 OSNet x0.25로 교체하여 동일인 식별 정확도 개선.

### 3단계: 색상 분류 최적화
CLIP zero-shot 분류기를 먼저 적용했으나 처리 속도 문제(~20ms)와 색상 오분류 문제 발생. HSV 규칙 기반으로 전환하고 CLAHE 밝기 보정을 추가하여 거리 변화에 따른 색상 오인식 문제를 완화.

### 4단계: 카운팅 라인 설계
가로선 → 세로선 → 대각선 순으로 개선. 정면 카메라 영상에서 사람들이 대각선 방향으로 이동하는 특성을 반영하여 대각선 라인 도입. bbox 중심 대신 발 위치(y2) 기준으로 크로싱 판단하여 가려짐 문제 최소화.

### 5단계: 중복 카운팅 방지
ReID 오작동 시 중복 카운팅 발생 문제를 분석. ByteTrack의 track_id가 단일 영상 내에서 안정적으로 유지됨을 확인하고, 카운팅 기준을 reid_id에서 track_id로 변경하여 신뢰도 확보.

---

## 한계 및 개선 방향

- HSV 색상 분류는 조명 환경에 따라 오차 발생 가능 (특히 파란색 계열이 흰색으로 오인식)
- 여러 사람이 완전히 겹치면 단일 bbox로 탐지될 수 있음
- 카메라가 고정되지 않은 영상에서는 라인 크로싱 기반 카운팅이 부정확

---

## 파일 구조

```
PeopleCounter/
├── main.py          # 실행 진입점, 파이프라인 통합
├── tracker.py       # YOLO11m + ByteTrack 탐지·추적
├── reid.py          # OSNet x0.25 ReID
├── attributes.py    # HSV 색상 분류 + CLAHE 보정
├── counter.py       # 라인 크로싱 카운팅 (대각선/가로/세로)
├── person_log.py    # 인물 로그 + CSV 저장
├── visualizer.py    # 실시간 시각화
├── config.py        # 전체 설정값
├── requirements.txt
└── assets/          # 영상 파일 위치
```

---

## 설계 결정 및 제외 사유

### 성별 분류 제외

초기 설계에서 성별을 속성으로 포함했으나 아래 이유로 제외했습니다.

**1. 영상 환경의 한계**
수집한 영상의 피사체 대부분이 마스크를 착용하고 있어 얼굴 기반 성별 판단이 불가능했습니다. 체형·실루엣 기반 휴리스틱(종횡비, 치마 감지)은 오분류율이 높아 SW 우수성 입증이 어렵다고 판단했습니다.

**2. 정확성 우선 원칙**
부정확한 속성을 포함하는 것보다 신뢰할 수 있는 속성(색상)에 집중하여 정확도를 높이는 방향을 선택했습니다. 성별 분류는 전용 모델(DeepFace, InsightFace 등) 도입 시 추후 확장 가능합니다.

### 영상 선택 기준

다양한 보행자가 넓은 공간에 분산된 영상(예: 광장, 교차로 CCTV)도 검토했으나 채택하지 않았습니다.

**이유: 거리에 따른 속성 분류 정확도 저하**

카메라에서 멀리 있는 사람일수록 bbox 크기가 작아집니다(예: 30×80px 이하). 이 경우 상의 색상 분류를 위한 픽셀 정보가 부족해지고, HSV 히스토그램의 노이즈 비율이 높아져 색상 오분류가 급격히 증가합니다.

따라서 카메라와 피사체 간 거리가 가깝고 bbox가 충분히 큰 영상을 선택하여, 속성 분류 정확도를 실질적으로 검증할 수 있는 환경을 확보했습니다.
