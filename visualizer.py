# visualizer.py
import cv2
import config

COLOR_LINE     = (0, 255, 255)
COLOR_BOX      = (0, 255, 0)
COLOR_BOX_OUT  = (128, 128, 128)
COLOR_TEXT     = (255, 255, 255)
COLOR_DOWN     = (0, 100, 255)
COLOR_UP       = (255, 100, 0)
COLOR_PANEL_BG = (0, 0, 0)


class Visualizer:
    def __init__(self, frame_width: int, frame_height: int):
        self.W = frame_width
        self.H = frame_height

        mode = getattr(config, 'LINE_MODE', config.LINE_AXIS)
        self.mode = mode

        if mode == "diagonal":
            sx, sy = config.LINE_START
            ex, ey = config.LINE_END
            self.p1 = (int(sx * frame_width),  int(sy * frame_height))
            self.p2 = (int(ex * frame_width),  int(ey * frame_height))
        elif mode == "vertical":
            self.line_pos = int(frame_width  * config.LINE_POSITION)
        else:
            self.line_pos = int(frame_height * config.LINE_POSITION)

    def draw(self, frame, detections: list, counter, person_log):
        self._draw_line(frame)

        for det in detections:
            bbox       = det['bbox']
            track_id   = det['track_id']
            reid_id    = det.get('reid_id')
            attributes = det.get('attributes', {})
            crossed    = det.get('crossed')

            x1, y1, x2, y2 = bbox
            box_color = COLOR_BOX if self._pass_filter(attributes) else COLOR_BOX_OUT

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            color = attributes.get('color', '?')
            label = f"ID:{track_id} {color}"
            if reid_id is not None:
                label += f" R:{reid_id}"
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1)

            cross_labels = {'down': 'DOWN', 'up': 'UP'}
            if self.mode == "vertical":
                cross_labels = {'down': 'RIGHT', 'up': 'LEFT'}

            if crossed in cross_labels:
                cv2.putText(frame, cross_labels[crossed], (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DOWN, 2)

        self._draw_panel(frame, counter, person_log)
        return frame

    def _draw_line(self, frame):
        if self.mode == "diagonal":
            cv2.line(frame, self.p1, self.p2, COLOR_LINE, 2)
        elif self.mode == "vertical":
            cv2.line(frame, (self.line_pos, 0), (self.line_pos, self.H),
                     COLOR_LINE, 2)
        else:
            cv2.line(frame, (0, self.line_pos), (self.W, self.line_pos),
                     COLOR_LINE, 2)

    def _draw_panel(self, frame, counter, person_log):
        has_filter = bool(config.FILTER_COLOR)
        panel_h    = 185 if has_filter else 160
        overlay    = frame.copy()
        cv2.rectangle(overlay, (10, 10), (370, 10 + panel_h), COLOR_PANEL_BG, -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        if self.mode == "vertical":
            lbl_a, lbl_b = "RIGHT(in) :", "LEFT (out):"
        else:
            lbl_a, lbl_b = "DOWN (in) :", "UP   (out):"

        y = 35
        cv2.putText(frame, f"Unique Persons : {person_log.total}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
        y += 28
        cv2.putText(frame, f"{lbl_a} {counter.count_down}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DOWN, 2)
        y += 25
        cv2.putText(frame, f"{lbl_b} {counter.count_up}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_UP, 2)
        y += 25
        cv2.putText(frame, f"TOTAL          : {counter.total}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
        y += 28
        c_cnt = person_log.color_counts()
        c_str = "  ".join(f"{k}:{v}" for k, v in c_cnt.most_common(5))
        cv2.putText(frame, f"Color : {c_str or '-'}",
                    (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1)

        if has_filter:
            y += 25
            f_match = len(person_log.filter(config.FILTER_COLOR))
            cv2.putText(frame, f"Filter [{config.FILTER_COLOR}]: {f_match}명",
                        (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    def _pass_filter(self, attributes: dict) -> bool:
        if config.FILTER_COLOR and attributes.get('color') != config.FILTER_COLOR:
            return False
        return True
