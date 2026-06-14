# tracker.py
from ultralytics import YOLO
import config

class PersonTracker:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL)

    def update(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            classes=[0],
            conf=config.CONF_THRESHOLD,
            iou=config.IOU_THRESHOLD,
            tracker="bytetrack.yaml",
            imgsz=960,
            device=0,
            verbose=False
        )

        detections = []
        result = results[0]
        if result.boxes is None or result.boxes.id is None:
            return detections

        for box, track_id in zip(result.boxes, result.boxes.id):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            detections.append({
                'track_id': int(track_id),
                'bbox': [x1, y1, x2, y2],
                'conf': conf
            })

        return detections
