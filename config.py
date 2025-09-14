# config.py

# Video source: 0 for default webcam, or "path/to/video.mp4"
# VIDEO_SOURCE = 0
VIDEO_SOURCE = "entrance.mp4"


# YOLO model choice: 'yolov8n.pt' (nano) or 'yolov8s.pt' etc.
YOLO_MODEL = "yolov8n.pt"

# Confidence threshold for detections (0-1)
CONFIDENCE_THRESHOLD = 0.35

# IOU threshold (overlap when associating to ROI)
IOU_THRESHOLD = 0.3

# Tracker params
MAX_AGE = 30
N_INIT = 3

# If you want to save logs (csv)
SAVE_LOGS = True
LOG_CSV = "entry_log.csv"

# ROI file (created by roi_selector.py)
ROI_FILE = "roi_polygon.npy"

# The direction considered "entry".
# Set to "down" or "up" or "left"/"right" based on your line orientation
ENTRY_DIRECTION = "up"

# Minimum box area to consider (filter tiny false positives)
MIN_BOX_AREA = 400
