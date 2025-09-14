# main.py
import cv2
import numpy as np
from config import VIDEO_SOURCE, ROI_FILE, ENTRY_DIRECTION, MIN_BOX_AREA
from detector import YOLODetector
from tracker import TrackerWrapper
from utils import bbox_centroid, load_roi, point_in_poly, log_entry
import time

def draw_polygon(frame, poly_pts, color=(0, 255, 255), thickness=2):
    if len(poly_pts) >= 2:
        pts = np.array(poly_pts, np.int32).reshape((-1,1,2))
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thickness)

def main():
    print("Starting People Entry Counter")
    # load ROI polygon (list of (x,y))
    roi = load_roi(ROI_FILE)
    if roi is None:
        print("ROI file not found. Please run roi_selector.py and save ROI first.")
        return

    cap = cv2.VideoCapture(int(VIDEO_SOURCE) if str(VIDEO_SOURCE).isdigit() else VIDEO_SOURCE)
    if not cap.isOpened():
        print("Cannot open video source:", VIDEO_SOURCE)
        return

    detector = YOLODetector()
    tracker = TrackerWrapper()

    # Tracking state
    track_hist = {}  # track_id -> {'centroids': [(x,y), ...], 'counted': False}
    entered = 0
    exited = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream or cannot fetch frame.")
            break

        orig = frame.copy()
        detections = detector.detect(frame)

        # filter small boxes
        detections = [d for d in detections if (d['xyxy'][2]-d['xyxy'][0])*(d['xyxy'][3]-d['xyxy'][1]) > MIN_BOX_AREA]

        tracks = tracker.update(detections, frame)

        # draw ROI
        draw_polygon(frame, roi, color=(0,255,255), thickness=2)
        cv2.putText(frame, "ROI (restricted/entry area)", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,0), 2)

        for t in tracks:
            tid = t['track_id']
            x1,y1,x2,y2 = t['bbox']
            cx, cy = bbox_centroid(x1,y1,x2,y2)

            # update history
            history = track_hist.get(tid, {'centroids': [], 'counted': False})
            history['centroids'].append((cx,cy))
            if len(history['centroids']) > 30:
                history['centroids'] = history['centroids'][-30:]
            track_hist[tid] = history

            # draw box & id
            color = (0,255,0)
            cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2)
            cv2.putText(frame, f"ID:{tid}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.circle(frame, (cx,cy), 3, (0,0,255), -1)

            # determine if the centroid is inside ROI
            inside = point_in_poly((cx,cy), roi)

            # We implement a simple crossing logic:
            # If previously outside and now inside -> count entry (based on ENTRY_DIRECTION)
            # If previously inside and now outside -> count exit
            if not history['counted']:
                prev_pts = history['centroids'][:-1]
                if len(prev_pts) >= 1:
                    prev_inside = point_in_poly(prev_pts[-1], roi)
                    curr_inside = inside
                    # transition outside->inside => entry
                    if not prev_inside and curr_inside:
                        entered += 1
                        history['counted'] = True
                        log_entry(tid, "entered")
                        print(f"ID {tid} entered. Total entered: {entered}")
                    # transition inside->outside => exit
                    elif prev_inside and not curr_inside:
                        exited += 1
                        history['counted'] = True
                        log_entry(tid, "exited")
                        print(f"ID {tid} exited. Total exited: {exited}")

            # show status near track
            state_text = "Inside" if inside else "Outside"
            cv2.putText(frame, state_text, (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

        # show counts
        inside_now = entered - exited
        cv2.rectangle(frame, (5,60), (240,120), (0,0,0), -1)
        cv2.putText(frame, f"Entered: {entered}", (10,80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.putText(frame, f"Exited: {exited}", (10,100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        cv2.putText(frame, f"Inside: {inside_now}", (130,100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        cv2.imshow("Entry Counter", frame)
        key = cv2.waitKey(1) & 0xFF
        # press q to quit
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Finished. Summary:")
    print(f"Entered: {entered}, Exited: {exited}, Inside: {entered - exited}")

if __name__ == "__main__":
    main()
