"""
register.py
-----------
Enroll student faces from images stored in the known_faces/ directory.
Each subfolder = one student. Folder name = student name.

Structure:
    known_faces/
        Uruj_Khan/
            photo1.jpg
            photo2.jpg
        Ashhar_Desnavi/
            photo.jpg

Run:
    python register.py

Output:
    encodings.pkl  — saved face encodings used by attendance.py
"""

import os
import pickle
import face_recognition
from PIL import Image
import numpy as np

KNOWN_FACES_DIR = "known_faces"
ENCODINGS_OUTPUT = "encodings.pkl"


def encode_faces(faces_dir: str) -> tuple[list, list]:
    """Walk known_faces/ and encode every image found."""
    all_encodings = []
    all_names = []
    skipped = 0

    if not os.path.exists(faces_dir):
        os.makedirs(faces_dir)
        print(f"[INFO] Created '{faces_dir}/' — add student subfolders here.")
        return [], []

    students = sorted(os.listdir(faces_dir))
    for student_name in students:
        student_dir = os.path.join(faces_dir, student_name)
        if not os.path.isdir(student_dir):
            continue

        print(f"[INFO] Encoding: {student_name}")
        image_files = [
            f for f in os.listdir(student_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]

        for img_file in image_files:
            img_path = os.path.join(student_dir, img_file)
            try:
                image = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image)
                if not encodings:
                    print(f"  [WARN] No face found in {img_file} — skipping")
                    skipped += 1
                    continue
                # Use first detected face
                all_encodings.append(encodings[0])
                all_names.append(student_name)
                print(f"  ✓ {img_file}")
            except Exception as e:
                print(f"  [ERROR] {img_file}: {e}")
                skipped += 1

    return all_encodings, all_names


def main():
    print(f"[INFO] Scanning '{KNOWN_FACES_DIR}/' for student images...")
    encodings, names = encode_faces(KNOWN_FACES_DIR)

    if not encodings:
        print("[WARN] No face encodings found. Add student photos and try again.")
        return

    data = {"encodings": encodings, "names": names}
    with open(ENCODINGS_OUTPUT, "wb") as f:
        pickle.dump(data, f)

    unique = len(set(names))
    print(f"\n[DONE] Registered {unique} student(s) with {len(encodings)} face image(s).")
    print(f"[DONE] Encodings saved to '{ENCODINGS_OUTPUT}'")
    print("\nRun 'python attendance.py' to start the attendance system.")


if __name__ == "__main__":
    main()
