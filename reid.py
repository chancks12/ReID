# reid.py
import cv2
import numpy as np
import torch
import torchreid
import config


class _FeatureExtractor:
    """OSNet x0.25 - 사람 재식별 전용 경량 모델"""

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.extractor = torchreid.utils.FeatureExtractor(
            model_name='osnet_x0_25',
            model_path='',
            device=str(self.device)
        )
        print(f"[ReID] OSNet x0.25 on {self.device}")

    def __call__(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or (x2-x1) < 10 or (y2-y1) < 20:
            return None
        rgb  = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        feat = self.extractor([rgb])
        feat = feat[0].cpu().numpy()
        norm = np.linalg.norm(feat)
        return feat / norm if norm > 0 else None


class ReIDManager:
    def __init__(self):
        self.extractor    = _FeatureExtractor()
        self.gallery:     dict = {}
        self.next_reid_id = 0
        self._sim_log     = []   # 유사도 로그 (디버그용)

    def refresh_ttl(self, reid_id: int):
        if reid_id in self.gallery:
            self.gallery[reid_id]['ttl'] = config.REID_GALLERY_TTL

    def match_or_register(self, frame, bbox, attributes):
        feat = self.extractor(frame, bbox)
        if feat is None:
            return None

        best_id, best_sim = self._find_best(feat)

        # 유사도 로그 (처음 100개만)
        if len(self._sim_log) < 100:
            self._sim_log.append(best_sim)

        if best_sim >= config.REID_THRESHOLD:
            alpha   = 0.3
            updated = alpha * feat + (1 - alpha) * self.gallery[best_id]['feature']
            norm    = np.linalg.norm(updated)
            self.gallery[best_id]['feature'] = updated / norm if norm > 0 else feat
            self.gallery[best_id]['ttl']     = config.REID_GALLERY_TTL
            return best_id

        new_id = self.next_reid_id
        self.next_reid_id += 1
        self.gallery[new_id] = {
            'feature'   : feat,
            'ttl'       : config.REID_GALLERY_TTL,
            'attributes': attributes,
        }
        return new_id

    def _find_best(self, feat):
        if not self.gallery:
            return None, 0.0
        ids     = list(self.gallery.keys())
        stacked = np.stack([self.gallery[k]['feature'] for k in ids])
        sims    = stacked @ feat
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        return ids[best_idx], best_sim

    def print_sim_stats(self):
        if not self._sim_log:
            return
        arr = np.array(self._sim_log)
        print(f"[ReID 유사도 통계]")
        print(f"  min: {arr.min():.3f}  max: {arr.max():.3f}  "
              f"mean: {arr.mean():.3f}  median: {np.median(arr):.3f}")

    def tick(self) -> list:
        expired = [k for k, v in self.gallery.items() if v['ttl'] <= 0]
        for k in expired:
            del self.gallery[k]
        for k in self.gallery:
            self.gallery[k]['ttl'] -= 1
        return expired
