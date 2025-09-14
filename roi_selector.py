# roi_selector.py
import cv2
import numpy as np
import argparse

# Argument parser
parser = argparse.ArgumentParser()
parser.add_argument("--source", default=0, help="Video source (0 for webcam or path to video)")
parser.add_argument("--out", default="roi_polygon.npy", help="Output filename to save polygon")
args = parser.parse_args()

# Globals
pts = []       # store ROI points
drawing = False
img = None
clone = None

# Mouse click event
def click_event(event, x, y, flags, param):
    global pts, img, clone
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y))
        # draw point
        cv2.circle(img, (x, y), 4, (0, 255, 0), -1)
        if len(pts) > 1:
            cv2.line(img, pts[-2], pts[-1], (0, 255, 0), 2)

def main():
    global img, clone, pts
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        print("Cannot open source", args.source)
        return

    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame for ROI selection.")
        return

    img = frame.copy()
    clone = img.copy()

    cv2.namedWindow("Select ROI - click points (s=save, r=reset, q=quit)")
    cv2.setMouseCallback("Select ROI - click points (s=save, r=reset, q=quit)", click_event)

    while True:
        cv2.imshow("Select ROI - click points (s=save, r=reset, q=quit)", img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            if len(pts) >= 2:
                poly = np.array(pts, dtype=np.int32)
                np.save(args.out, poly)
                print(f"✅ Saved ROI polygon to {args.out}")
                break
            else:
                print("⚠️ Please select at least 2 points to form a polygon/line")

        elif key == ord("r"):
            pts.clear()  # clear instead of reassign
            img = clone.copy()
            print("🔄 Reset points")

        elif key == ord("q"):
            print("❌ Quit without saving.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
