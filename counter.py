# counter.py
import config


class PeopleCounter:
    def __init__(self, frame_width: int, frame_height: int):
        self.W = frame_width
        self.H = frame_height

        mode = getattr(config, 'LINE_MODE', config.LINE_AXIS)

        if mode == "diagonal":
            sx, sy = config.LINE_START
            ex, ey = config.LINE_END
            self.p1   = (int(sx * frame_width), int(sy * frame_height))
            self.p2   = (int(ex * frame_width), int(ey * frame_height))
            self.mode = "diagonal"
        elif mode == "vertical":
            self.line_pos = int(frame_width * config.LINE_POSITION)
            self.mode     = "vertical"
        else:
            self.line_pos = int(frame_height * config.LINE_POSITION)
            self.mode     = "horizontal"

        self.count_dir       = getattr(config, 'COUNT_DIRECTION', 'both')
        self.prev_positions: dict = {}
        self.counted_ids:    set  = set()
        self.count_down = 0
        self.count_up   = 0

    def _side(self, x, y) -> float:
        """대각선 기준 점의 위치 판단 (외적 부호)"""
        x1, y1 = self.p1
        x2, y2 = self.p2
        return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)

    def update(self, reid_id, bbox: list, attributes: dict):
        if reid_id is None:
            return None
        if not self._pass_filter(attributes):
            return None

        x1, y1, x2, y2 = bbox
        cx      = (x1 + x2) // 2
        crossed = None

        if self.mode == "diagonal":
            curr_side = self._side(cx, y2)
            if reid_id in self.prev_positions:
                prev_side = self.prev_positions[reid_id]
                if reid_id not in self.counted_ids:
                    if prev_side > 0 and curr_side <= 0:
                        if self.count_dir in ("both", "down"):
                            self.count_down += 1
                            self.counted_ids.add(reid_id)
                            crossed = 'down'
                    elif prev_side < 0 and curr_side >= 0:
                        if self.count_dir in ("both", "up"):
                            self.count_up += 1
                            self.counted_ids.add(reid_id)
                            crossed = 'up'
            else:
                self.prev_positions[reid_id] = curr_side
                return None
            self.prev_positions[reid_id] = curr_side

        elif self.mode == "vertical":
            c = cx
            if reid_id in self.prev_positions:
                prev_c = self.prev_positions[reid_id]
                if reid_id not in self.counted_ids:
                    if prev_c < self.line_pos <= c:
                        if self.count_dir in ("both", "down"):
                            self.count_down += 1
                            self.counted_ids.add(reid_id)
                            crossed = 'down'
                    elif prev_c > self.line_pos >= c:
                        if self.count_dir in ("both", "up"):
                            self.count_up += 1
                            self.counted_ids.add(reid_id)
                            crossed = 'up'
            else:
                self.prev_positions[reid_id] = c
                return None
            self.prev_positions[reid_id] = c

        else:  # horizontal
            c = y2
            if reid_id in self.prev_positions:
                prev_c = self.prev_positions[reid_id]
                if reid_id not in self.counted_ids:
                    if prev_c < self.line_pos <= c:
                        if self.count_dir in ("both", "down"):
                            self.count_down += 1
                            self.counted_ids.add(reid_id)
                            crossed = 'down'
                    elif prev_c > self.line_pos >= c:
                        if self.count_dir in ("both", "up"):
                            self.count_up += 1
                            self.counted_ids.add(reid_id)
                            crossed = 'up'
            else:
                self.prev_positions[reid_id] = c
                return None
            self.prev_positions[reid_id] = c

        return crossed

    def check_exit(self, reid_id: int, last_bbox: list, attributes: dict) -> bool:
        """
        트래킹 소실 시 마지막 위치가 퇴장 영역이면 카운팅
        라인 크로싱으로 이미 카운팅된 인원은 제외
        """
        if not getattr(config, 'EXIT_ZONE_ENABLED', False):
            return False
        if reid_id in self.counted_ids:
            return False
        if not self._pass_filter(attributes):
            return False

        x1, y1, x2, y2 = last_bbox
        cx = (x1 + x2) // 2
        cy = y2  # 발 위치

        in_exit_zone = (cx > self.W * config.EXIT_ZONE_X and
                        cy > self.H * config.EXIT_ZONE_Y)

        if in_exit_zone:
            self.count_down += 1
            self.counted_ids.add(reid_id)
            return True
        return False

    def _pass_filter(self, attributes: dict) -> bool:
        if attributes is None:
            return True
        if config.FILTER_COLOR is not None:
            if attributes.get('color') != config.FILTER_COLOR:
                return False
        return True

    @property
    def total(self) -> int:
        return self.count_down + self.count_up
