# utils.py
import numpy as np
from shapely.geometry import Point, Polygon
import csv
from datetime import datetime
from config import SAVE_LOGS, LOG_CSV

def bbox_centroid(x1, y1, x2, y2):
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return cx, cy

def load_roi(path="roi_polygon.npy"):
    try:
        polygon = np.load(path)
        return polygon.tolist()
    except Exception as e:
        print("ROI load failed:", e)
        return None

def point_in_poly(point, poly_pts):
    """
    point: (x,y)
    poly_pts: list of (x,y)
    """
    poly = Polygon(poly_pts)
    return poly.contains(Point(point))

def log_entry(track_id, event_type, log_csv=LOG_CSV):
    if not SAVE_LOGS:
        return
    header = ["timestamp", "track_id", "event"]
    row = [datetime.now().isoformat(timespec='seconds'), track_id, event_type]
    try:
        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            # write header if file empty
            f.seek(0)
            if f.tell() == 0:
                writer.writerow(header)
            writer.writerow(row)
    except Exception as e:
        print("Failed to write log:", e)
