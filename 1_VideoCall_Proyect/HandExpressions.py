import cv2
import mediapipe as mp
import numpy as np
import os

# =========================================================
# LANDMARK INDICES
# =========================================================
THUMB  = [4, 3, 2]
INDEX  = [8, 7, 6]
MIDDLE = [12, 11, 10]
RING   = [16, 15, 14]
PINKY  = [20, 19, 18]

PALM = [0, 1, 2, 5, 9, 13, 17]

# =========================================================
# GEOMETRIC FUNCTIONS
# =========================================================
# =========================================================
# GEOMETRIC FUNCTIONS
# =========================================================
def distance(a, b):
    """Calculates Euclidean distance between two 3D landmarks."""
    return np.linalg.norm(
        np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    )

def palm_center(landmarks):
    """
    Calculates the centroid (mean point) of the palm.
    Uses indices defined in PALM list.
    """
    pts = [landmarks[i] for i in PALM]
    c = np.mean([[p.x, p.y, p.z] for p in pts], axis=0)

    class P: pass
    p = P()
    p.x, p.y, p.z = c
    return p

# =========================================================
# GESTURE DETECTORS
# =========================================================
# =========================================================
# GESTURE DETECTORS
# =========================================================
def detect_thumbs_up(landmarks, max_angle_deg=30):
    """
    Detects "Thumbs Up" gesture.
    Criteria:
    - Thumb extended and pointing up.
    - Thumb not crossed downwards.
    - Angle of thumb against vertical axis is within threshold.
    """

    palm_idx = [0, 1, 5, 9, 13, 17]
    palm_pts = np.array([[landmarks[i].x, landmarks[i].y] for i in palm_idx])
    pc = palm_pts.mean(axis=0)

    def dist(i):
        p = landmarks[i]
        return np.linalg.norm(np.array([p.x, p.y]) - pc)

    # Thumb extended
    thumb_ext = (dist(4) > dist(3) > dist(2)) and dist(4) > 0.10
    if not thumb_ext:
        return False

    # Thumb above palm
    palm_y_min = np.min(palm_pts[:, 1])
    if landmarks[4].y >= palm_y_min:
        return False

    # Thumb not crossed downwards
    if landmarks[3].y > landmarks[9].y:
        return False

    # Thumb angle
    x2, y2 = landmarks[2].x, landmarks[2].y
    x4, y4 = landmarks[4].x, landmarks[4].y

    dx = x4 - x2
    dy = y2 - y4  # positive if pointing up

    if dy <= 0:
        return False

    angle = np.degrees(np.arctan(abs(dx) / dy))
    if angle > max_angle_deg:
        return False

    return True

def detect_victory(landmarks):
    """
    Detects "Victory" (Peace) gesture.
    Criteria:
    - Index and Middle fingers extended.
    - Ring and Pinky fingers folded.
    """
    pc = palm_center(landmarks)

    def extended(idx):
        return distance(landmarks[idx], pc) > 0.12

    def folded(idx):
        return distance(landmarks[idx], pc) < 0.10

    return (
        extended(8) and extended(12) and
        folded(16) and folded(20)
    )

def hand_expression(landmarks):
    """
    High-level gesture classifier.
    Returns: "Thumbs Up", "Victory", or "Detected" (generic).
    """
    if detect_thumbs_up(landmarks):
        return "Thumbs Up"
    elif detect_victory(landmarks):
        return "Victory"
    else:
        return "Detected"

# =========================================================
# STATUS PANEL
# =========================================================
def draw_status_panel(frame, items, x_ratio=0.65, width_ratio=0.34,
                      bg_alpha=0.45, line_h=22):
    """
    items: list of (label, value, color[BGR])
    """
    h, w = frame.shape[:2]

    x0 = int(w * x_ratio)
    panel_w = int(w * width_ratio)
    panel_h = line_h * (len(items) + 1)
    y0 = 10

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x0, y0),
        (x0 + panel_w, y0 + panel_h),
        (0, 0, 0),
        -1
    )

    cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0, frame)

    y = y0 + line_h
    for label, value, color in items:
        cv2.putText(
            frame,
            f"{label}: {value}",
            (x0 + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA
        )
        y += line_h

# =========================================================
# MAIN
# =========================================================
def main_test():

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    _model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "hand_landmarker.task")
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2
    )

    detector = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    timestamp = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        timestamp += 33
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect_for_video(mp_image, timestamp)

        gesture_texts = []

        if result.hand_landmarks:
            h, w, _ = frame.shape

            for lm in result.hand_landmarks:
                expr = hand_expression(lm)
                gesture_texts.append(expr)

                for p in lm:
                    cx, cy = int(p.x * w), int(p.y * h)
                    cv2.circle(frame, (cx, cy), 2, (120, 200, 120), -1)

        # ===== PANEL =====
        items = []
        n = len(gesture_texts)

        items.append(("Hands", str(n), (200, 200, 200)))

        if n >= 1:
            items.append(("Hand 1", gesture_texts[0], (0, 255, 0)))
        if n >= 2:
            items.append(("Hand 2", gesture_texts[1], (0, 255, 0)))
        if n == 0:
            items.append(("Status", "No hands", (0, 200, 255)))

        draw_status_panel(frame, items)

        cv2.imshow("Hand Gestures", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================================================
if __name__ == "__main__":
    main_test()
