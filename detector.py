# detector.py
from ultralytics import YOLO
import numpy as np
import cv2
from config import YOLO_MODEL, CONFIDENCE_THRESHOLD

class YOLODetector:
    def __init__(self, model_path=YOLO_MODEL, conf_thresh=CONFIDENCE_THRESHOLD, device=None):
        # device: None -> auto. You can pass "cpu" or "cuda"
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh

    def detect(self, frame):
        """
        Input: BGR frame (numpy array)
        Output: List of detections: [{'xyxy':(x1,y1,x2,y2), 'conf':float, 'cls':int}]
        Only returns class==0 (person) detections above confidence threshold
        """
        # ultralytics expects RGB
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(img, verbose=False)[0]

        detections = []
        if results.boxes is None:
            return detections

        boxes = results.boxes
        for box in boxes:
            cls = int(box.cls.cpu().numpy()) if hasattr(box, "cls") else int(box.cls)
            conf = float(box.conf.cpu().numpy()) if hasattr(box, "conf") else float(box.conf)
            if conf < self.conf_thresh:
                continue
            # COCO class 0 == person
            if cls != 0:
                continue
            xyxy = box.xyxy.cpu().numpy().astype(int).tolist()[0] if hasattr(box, "xyxy") else box.xyxy.tolist()
            x1, y1, x2, y2 = xyxy
            detections.append({'xyxy': (x1, y1, x2, y2), 'conf': conf, 'cls': cls})
        return detections
