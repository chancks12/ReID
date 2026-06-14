# main.py
import argparse
import time
from collections import deque

import cv2
import config
from tracker import PersonTracker
from attributes import AttributeClassifier
from reid import ReIDManager
from counter import PeopleCounter
from person_log import PersonLog
from visualizer import Visualizer


def parse_args():
    p = argparse.ArgumentParser(description="Attribute-Selective People Counter with ReID")
    p.add_argument("--source",       default=None)
    p.add_argument("--filter-color", default=None)
    p.add_argument("--no-window",    action="store_true")
    p.add_argument("--output",       default=None)
    return p.parse_args()


def _apply_args(args):
    if args.source is not None:
        config.SOURCE = int(args.source) if args.source.isdigit() else args.source
    if args.filter_color is not None:
        config.FILTER_COLOR = args.filter_color
    if args.no_window:
        config.SHOW_WINDOW = False
    if args.output is not None:
        config.OUTPUT_PATH = args.output


def main():
    _apply_args(parse_args())

    cap = cv2.VideoCapture(config.SOURCE)
    if not cap.isOpened():
        print(f"[ERROR] 영상을 열 수 없어요: {config.SOURCE}")
        return

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src      = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    max_w, max_h = 1920, 1080
    scale        = min(max_w / frame_width, max_h / frame_height)
    proc_w = int(frame_width  * scale) - (int(frame_width  * scale) % 2)
    proc_h = int(frame_height * scale) - (int(frame_height * scale) % 2)

    print(f"[INFO] 원본 해상도: {frame_width}x{frame_height}, "
          f"FPS: {fps_src:.1f}, 총 프레임: {total_frames}")
    print(f"[INFO] 처리 해상도: {proc_w}x{proc_h}")
    print(f"[INFO] 라인 모드  : {getattr(config, 'LINE_MODE', config.LINE_AXIS)}")
    print(f"[INFO] 색상 필터  : {config.FILTER_COLOR or 'ALL'}")

    tracker    = PersonTracker()
    attr_clf   = AttributeClassifier()
    reid_mgr   = ReIDManager()
    counter    = PeopleCounter(proc_w, proc_h)
    person_log = PersonLog(fps_src)
    visualizer = Visualizer(proc_w, proc_h)

    writer = None
    if config.SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(config.OUTPUT_PATH, fourcc, fps_src, (proc_w, proc_h))

    perf       = {"yolo": [], "reid": [], "attr": [], "viz": [], "total": []}
    fps_window = deque(maxlen=30)

    attribute_cache:   dict = {}   # reid_id → {'color'}
    track_reid_map:    dict = {}   # track_id → reid_id
    track_color_cache: dict = {}   # track_id → color (색상은 track_id 기반)
    last_bbox_map:     dict = {}   # track_id → 마지막 bbox
    prev_track_set:    set  = set()
    REID_REFRESH_EVERY = 30

    frame_count = 0
    print("[INFO] 실행 중… 종료하려면 'q' 키를 누르세요.")

    while True:
        t_total = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            print("[INFO] 영상 종료")
            break
        frame_count += 1

        if (frame_width, frame_height) != (proc_w, proc_h):
            frame = cv2.resize(frame, (proc_w, proc_h))

        # 1. Detection + Tracking
        t0 = time.perf_counter()
        detections = tracker.update(frame)
        perf["yolo"].append(time.perf_counter() - t0)

        # 2. ReID (화면 표시용)
        t0 = time.perf_counter()
        reid_ids = []
        for det in detections:
            tid       = det["track_id"]
            need_reid = (tid not in track_reid_map or
                         frame_count % REID_REFRESH_EVERY == 0)
            if need_reid:
                rid = reid_mgr.match_or_register(frame, det["bbox"], {})
                if rid is not None:
                    track_reid_map[tid] = rid
            else:
                rid = track_reid_map.get(tid)
                if rid is not None:
                    reid_mgr.refresh_ttl(rid)
            reid_ids.append(rid)

        active_tids    = {det["track_id"] for det in detections}
        track_reid_map = {k: v for k, v in track_reid_map.items() if k in active_tids}
        perf["reid"].append(time.perf_counter() - t0)

        # 3. 속성 분류 (track_id 기반 - ReID와 무관하게 각 객체 색상 분류)
        t0 = time.perf_counter()
        for det in detections:
            tid = det["track_id"]
            if tid not in track_color_cache:
                color = attr_clf.classify_batch(frame, [det["bbox"]])[0]["color"]
                track_color_cache[tid] = color
        perf["attr"].append(time.perf_counter() - t0)

        # 4. 카운팅 + 로그 (track_id 기반)
        curr_track_set = set()
        results = []
        for det, rid in zip(detections, reid_ids):
            tid   = det["track_id"]
            color = track_color_cache.get(tid, "unknown")
            attrs = {"color": color}

            # 카운팅 - track_id 기반
            crossed = counter.update(tid, det["bbox"], attrs)

            # 마지막 bbox 갱신
            last_bbox_map[tid] = det["bbox"]
            curr_track_set.add(tid)

            # Unique Persons - track_id 기반
            is_new = tid not in person_log.records
            person_log.add(tid, attrs, frame_count)
            if is_new:
                print(f"[NEW]   tid:{tid:3d}  reid:{str(rid):<4}  "
                      f"{attrs['color']:<8}  (frame {frame_count})")

            if crossed is not None:
                person_log.add_crossed(tid, crossed, frame_count)
                arrow = "↓" if crossed == 'down' else "↑"
                print(f"[CROSS] tid:{tid:3d}  {arrow}  {attrs['color']:<8}  (frame {frame_count})")

            results.append({
                "track_id"  : tid,
                "reid_id"   : rid,
                "bbox"      : det["bbox"],
                "attributes": attrs,
                "crossed"   : crossed,
            })

        # 5. 퇴장 영역 기반 카운팅 (track_id 기반)
        lost_tids = prev_track_set - curr_track_set
        for lost_tid in lost_tids:
            last_bbox  = last_bbox_map.get(lost_tid)
            last_attrs = {"color": track_color_cache.get(lost_tid, "unknown")}
            if last_bbox and counter.check_exit(lost_tid, last_bbox, last_attrs):
                person_log.add_crossed(lost_tid, 'down', frame_count)
                print(f"[EXIT]  tid:{lost_tid:3d}  {last_attrs['color']:<8}  (frame {frame_count})")

        prev_track_set = curr_track_set

        for expired_id in reid_mgr.tick():
            attribute_cache.pop(expired_id, None)

        # 6. 시각화
        t0 = time.perf_counter()
        frame = visualizer.draw(frame, results, counter, person_log)
        perf["viz"].append(time.perf_counter() - t0)

        frame_ms = time.perf_counter() - t_total
        perf["total"].append(frame_ms)
        fps_window.append(frame_ms)

        if config.SHOW_WINDOW:
            dh, dw = frame.shape[:2]
            if dw > 1920 or dh > 1080:
                sc   = min(1920 / dw, 1080 / dh)
                disp = cv2.resize(frame, (int(dw * sc), int(dh * sc)))
            else:
                disp = frame

            rolling_fps = len(fps_window) / sum(fps_window)
            cv2.putText(disp, f"FPS: {rolling_fps:.1f}",
                        (disp.shape[1] - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("People Counter", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] 사용자 종료")
                break

        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    reid_mgr.print_sim_stats()

    def ms(lst):
        return f"{sum(lst) / max(len(lst), 1) * 1000:.1f} ms/frame"

    avg_fps = frame_count / max(sum(perf["total"]), 1e-9)
    print(f"\n[성능]")
    print(f"  평균 속도    : {avg_fps:.1f} FPS")
    print(f"  YOLO + Track : {ms(perf['yolo'])}")
    print(f"  ReID 매칭    : {ms(perf['reid'])}")
    print(f"  속성 분류    : {ms(perf['attr'])}")
    print(f"  시각화       : {ms(perf['viz'])}")

    mode  = getattr(config, 'LINE_MODE', config.LINE_AXIS)
    lbl_a = "RIGHT (in)" if mode == "vertical" else "DOWN  (in)"
    lbl_b = "LEFT  (out)" if mode == "vertical" else "UP    (out)"

    print(f"\n[카운팅 결과]")
    print(f"  {lbl_a}  : {counter.count_down}")
    print(f"  {lbl_b} : {counter.count_up}")
    print(f"  TOTAL      : {counter.total}")

    person_log.print_stats(config.FILTER_COLOR)

    if config.SAVE_OUTPUT:
        print(f"[출력 영상]  {config.OUTPUT_PATH}")

    all_path, crossed_path = person_log.save_csv(config.LOG_DIR)
    print(f"[로그 저장]  전체: {all_path}")
    print(f"[로그 저장]  통과: {crossed_path}")


if __name__ == "__main__":
    main()
