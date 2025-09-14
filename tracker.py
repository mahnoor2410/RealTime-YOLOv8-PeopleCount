# tracker.py
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np

class TrackerWrapper:
    def __init__(self, max_age=30, n_init=3):
        # initialize DeepSort
        self.tracker = DeepSort(max_age=max_age, n_init=n_init)

    def update(self, detections, frame):
        """
        detections: list of dicts {'xyxy':(x1,y1,x2,y2), 'conf':float}
        frame: current frame (BGR) - DeepSort needs frame for embedding if using appearance features
        Returns: list of tracks: [{'track_id': id, 'bbox':(x1,y1,x2,y2), 'conf':float}]
        """
        # convert detections to DeepSort format: (tlwh, confidence, class)
        ds_dets = []
        for d in detections:
            x1, y1, x2, y2 = d['xyxy']
            w = x2 - x1
            h = y2 - y1
            tlwh = (x1, y1, w, h)
            ds_dets.append((tlwh, d['conf'], "person"))

        tracks = self.tracker.update_tracks(ds_dets, frame=frame)
        out = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            tlwh = t.to_tlwh()
            x1, y1, w, h = [int(v) for v in tlwh]
            x2, y2 = x1 + w, y1 + h
            out.append({'track_id': tid, 'bbox': (x1, y1, x2, y2), 'conf': t.det_conf})
        return out
