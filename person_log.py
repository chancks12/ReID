# person_log.py
import os
import csv
from collections import Counter
from datetime import datetime


class PersonLog:
    """
    고유 인물(reid_id 기준) 속성 및 등장 정보 기록.
    라인 통과 인원은 별도로 crossed_records에 저장.
    """

    def __init__(self, fps: float):
        self.fps = fps
        self.records: dict         = {}   # reid_id → record (전체 등장 인원)
        self.crossed_records: dict = {}   # reid_id → crossed record (라인 통과 인원만)

    def add(self, reid_id: int, attributes: dict, frame_idx: int):
        """신규 인물 등록"""
        if reid_id is None or reid_id in self.records:
            return
        self.records[reid_id] = {
            'reid_id'    : reid_id,
            'first_frame': frame_idx,
            'first_sec'  : round(frame_idx / max(self.fps, 1), 1),
            'color'      : attributes.get('color', 'unknown'),
        }

    def add_crossed(self, reid_id: int, direction: str, frame_idx: int):
        """라인 통과 인원 기록 (중복 방지)"""
        if reid_id is None or reid_id in self.crossed_records:
            return
        base = self.records.get(reid_id, {})
        self.crossed_records[reid_id] = {
            'reid_id'      : reid_id,
            'direction'    : direction,   # 'down' | 'up'
            'crossed_frame': frame_idx,
            'crossed_sec'  : round(frame_idx / max(self.fps, 1), 1),
            'color'        : base.get('color', 'unknown'),
        }

    @property
    def total(self) -> int:
        return len(self.records)

    def color_counts(self) -> Counter:
        return Counter(r['color'] for r in self.records.values())

    def crossed_color_counts(self) -> Counter:
        return Counter(r['color'] for r in self.crossed_records.values())

    def filter(self, color: str | None = None) -> list:
        rows = list(self.records.values())
        if color:
            rows = [r for r in rows if r['color'] == color]
        return rows

    def print_stats(self, filter_color: str | None = None):
        total  = self.total
        sep    = '━' * 54

        print(f"\n{sep}")
        print(f"[전체 등장]  총 {total}명")
        print(sep)

        if total == 0:
            print("  감지된 인원 없음")
            print(sep)
            return

        c      = self.color_counts()
        c_parts = [f"{k} {v}명" for k, v in c.most_common()]
        print(f"  상의색 : {'  '.join(c_parts)}")

        # 라인 통과 인원 통계
        crossed_total = len(self.crossed_records)
        print(f"\n[라인 통과]  총 {crossed_total}명")
        if crossed_total > 0:
            cc = self.crossed_color_counts()
            cc_parts = [f"{k} {v}명" for k, v in cc.most_common()]
            print(f"  상의색 : {'  '.join(cc_parts)}")
            print()
            for r in sorted(self.crossed_records.values(), key=lambda x: x['crossed_frame']):
                arrow = "↓ DOWN" if r['direction'] == 'down' else "↑ UP"
                print(f"  reid:{r['reid_id']:3d}  {arrow}  {r['color']:<8}  "
                      f"({r['crossed_sec']}s)")

        if filter_color:
            filtered = self.filter(filter_color)
            print(f"\n[필터: {filter_color}]  전체 {len(filtered)}명 등장")
            crossed_filtered = [r for r in self.crossed_records.values()
                                if r['color'] == filter_color]
            print(f"  라인 통과: {len(crossed_filtered)}명")

        print(sep)

    def save_csv(self, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 전체 등장 인원 CSV
        all_path = os.path.join(out_dir, f"all_{ts}.csv")
        with open(all_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['reid_id','first_frame','first_sec','color'])
            w.writeheader()
            w.writerows(sorted(self.records.values(), key=lambda x: x['first_frame']))

        # 라인 통과 인원 CSV
        crossed_path = os.path.join(out_dir, f"crossed_{ts}.csv")
        with open(crossed_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['reid_id','direction','crossed_frame','crossed_sec','color'])
            w.writeheader()
            w.writerows(sorted(self.crossed_records.values(), key=lambda x: x['crossed_frame']))

        return all_path, crossed_path
