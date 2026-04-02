"""
attendance.py
-------------
Real-time classroom attendance system using face recognition.
Run this after registering student faces with register.py

Usage:
    python attendance.py

Controls:
    Q - Quit and save attendance log
"""

import cv2
import face_recognition
import pickle
import csv
import os
from datetime import datetime

# ── Config ──────────────────────────────────────────────────────────────────
ENCODINGS_FILE = "encodings.pkl"
LOG_DIR = "attendance_logs"
TOLERANCE = 0.5          # Face match threshold (lower = stricter)
FRAME_SKIP = 3           # Process every Nth frame for speed
BOX_COLOR = (0, 200, 0)  # Green bounding box
TEXT_COLOR = (255, 255, 255)
UNKNOWN_COLOR = (0, 0, 200)
# ────────────────────────────────────────────────────────────────────────────


def load_encodings(path: str) -> tuple[list, list]:
    """Load pre-computed face encodings from pickle file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Encodings file '{path}' not found. Run register.py first."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    print(f"[INFO] Loaded {len(data['names'])} known face(s).")
    return data["encodings"], data["names"]


def get_log_path() -> str:
    """Return today's CSV log path, creating the directory if needed."""
    os.makedirs(LOG_DIR, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(LOG_DIR, f"{date_str}.csv")


def init_log(log_path: str) -> None:
    """Write CSV header if file doesn't exist yet."""
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Time", "Status"])


def mark_attendance(name: str, log_path: str, marked: set) -> None:
    """Append a student to the attendance log (once per session)."""
    if name in marked:
        return
    time_str = datetime.now().strftime("%H:%M:%S")
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, time_str, "Present"])
    marked.add(name)
    print(f"[ATTENDANCE] {name} marked present at {time_str}")


def recognize_faces(frame, known_encodings, known_names):
    """Detect and identify faces in a single frame."""
    # Resize for speed, convert BGR→RGB for face_recognition
    small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, locations)

    results = []
    for enc, loc in zip(encodings, locations):
        distances = face_recognition.face_distance(known_encodings, enc)
        name = "Unknown"
        if len(distances) > 0:
            best_idx = distances.argmin()
            if distances[best_idx] < TOLERANCE:
                name = known_names[best_idx].replace("_", " ")

        # Scale locations back to original frame size
        top, right, bottom, left = [v * 4 for v in loc]
        results.append((name, top, right, bottom, left))

    return results


def draw_boxes(frame, results):
    """Draw bounding boxes and name labels on the frame."""
    for name, top, right, bottom, left in results:
        color = BOX_COLOR if name != "Unknown" else UNKNOWN_COLOR
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)
        cv2.putText(
            frame, name,
            (left + 6, bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_COLOR, 2
        )
    return frame


def main():
    known_encodings, known_names = load_encodings(ENCODINGS_FILE)
    log_path = get_log_path()
    init_log(log_path)
    marked = set()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Attendance system running. Press Q to quit.")
    frame_count = 0
    last_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_SKIP == 0:
            last_results = recognize_faces(frame, known_encodings, known_names)
            for name, *_ in last_results:
                if name != "Unknown":
                    mark_attendance(name, log_path, marked)

        display = draw_boxes(frame.copy(), last_results)

        # HUD overlay
        cv2.putText(display, f"Present: {len(marked)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 255, 200), 2)
        cv2.putText(display, datetime.now().strftime("%H:%M:%S"), (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Classroom Attendance — Press Q to quit", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Attendance log saved to: {log_path}")
    print(f"[DONE] Students marked present: {', '.join(sorted(marked)) or 'None'}")


if __name__ == "__main__":
    main()
