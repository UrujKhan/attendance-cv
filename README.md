# 📸 Classroom Attendance via Face Recognition

A real-time computer vision system that automatically detects and marks student attendance using a webcam feed. Built with OpenCV, face_recognition, and Python.

---

## 🚀 Features

- Real-time face detection and recognition via webcam
- Automatic attendance logging to CSV with timestamps
- Visual bounding boxes and name labels on video feed
- One-time student enrollment (register faces once, recognize forever)
- Works entirely offline — no cloud API needed

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| Face Detection | OpenCV (Haar Cascade / HOG) |
| Face Recognition | `face_recognition` (dlib) |
| Data Logging | Python `csv`, `datetime` |
| UI / Webcam | OpenCV `VideoCapture` |

---

## 📁 Project Structure

```
attendance-cv/
├── register.py          # Enroll student faces from images
├── attendance.py        # Main real-time attendance system
├── utils.py             # Helper functions
├── known_faces/         # Folder: one subfolder per student with their photos
│   ├── Uruj_Khan/
│   │   └── uruj1.jpg
│   └── Ashhar_Desnavi/
│       └── ashhar1.jpg
├── attendance_logs/     # Auto-created: daily CSV attendance logs
└── requirements.txt
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- A webcam

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/attendance-cv.git
cd attendance-cv
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** `dlib` (required by `face_recognition`) may need CMake. On Ubuntu: `sudo apt install cmake`. On Windows, use a pre-built wheel.

### 3. Register student faces

Create subfolders inside `known_faces/` named after each student. Add 1–3 clear face photos per student.

```
known_faces/
├── Uruj_Khan/
│   └── photo.jpg
└── Ashhar_Desnavi/
    └── photo.jpg
```

Then run:
```bash
python register.py
```

This encodes all faces and saves them to `encodings.pkl`.

### 4. Run the attendance system
```bash
python attendance.py
```

- A webcam window opens
- Recognized students are marked present in real-time
- Press **Q** to quit

---

## 📊 Output

Attendance is saved daily in `attendance_logs/YYYY-MM-DD.csv`:

```
Name,Time,Status
Uruj Khan,09:02:14,Present
Ashhar Desnavi,09:03:47,Present
```

---

## 🧠 How It Works

1. **Enrollment** — `register.py` loads face images, computes 128-dimensional face embeddings using `face_recognition`, and saves them as a pickle file.
2. **Detection** — `attendance.py` captures webcam frames and uses HOG-based face detection to locate faces.
3. **Recognition** — Each detected face is compared against known encodings using Euclidean distance. The closest match below a threshold is identified.
4. **Logging** — On first recognition per session, the student's name and timestamp are written to the day's CSV file.

---

## 📌 Configuration

In `attendance.py`, you can adjust:

```python
TOLERANCE = 0.5        # Lower = stricter matching
FRAME_SKIP = 3         # Process every Nth frame (performance)
LOG_DIR = "attendance_logs"
```

---

## 📚 Requirements

```
face_recognition
opencv-python
numpy
Pillow
```

---

## 👤 Author

**Mohd Uruj Khan** — 23BAI10669  
B.Tech AI & ML, VIT Bhopal University  
Computer Vision Course Project, 2026
