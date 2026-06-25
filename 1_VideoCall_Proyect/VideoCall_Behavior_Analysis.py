import cv2
import mediapipe as mp
import numpy as np
import time
import os
import sys
import mss
import HandExpressions as he
import FaceExpressions as fe
from PersonTracking import PersonTracker
from gallery_builder import gallery_setup_menu


# ==============================================================
# EMA BBOX STATE
# ==============================================================

def to_px(point, w, h):
    return int(point.x * w), int(point.y * h)

# ==============================================================
# PARAMETERS AND CONSTANTS
# ==============================================================

# === FACE LANDMARK INDICES ===
FACE_EDGES = [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 
              251, 284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162, 127, 234, 
              93, 132, 58, 172, 136, 150, 149, 176, 148, 152]

LEFT_EYE_SUPERIOR = [33, 246, 161, 160, 159, 158, 157, 173, 133]
LEFT_EYE_INFERIOR = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LEFT_EYE_IDX = list(dict.fromkeys(LEFT_EYE_INFERIOR + LEFT_EYE_SUPERIOR))

RIGHT_EYE_SUPERIOR = [362, 398, 384, 385, 386, 387, 388, 466, 263]
RIGHT_EYE_INFERIOR = [362, 382, 381, 380, 374, 373, 390, 249, 263]
RIGHT_EYE_IDX = list(dict.fromkeys(RIGHT_EYE_SUPERIOR + RIGHT_EYE_INFERIOR))

LEFT_IRIS_IDX = [468]
RIGHT_IRIS_IDX = [473]

MOUTH_INNER_IDX_SUPERIOR = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
MOUTH_INNER_IDX_INFERIOR = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324]

# === HAND LANDMARK INDICES ===
THUMB_FINGER = [4, 3, 2]
INDEX_FINGER = [8, 7, 6]
MIDDLE_FINGER  = [12, 11, 10]
RING_FINGER = [16, 15, 14]
PINKY_FINGER = [20, 19, 18]
PALM_HAND = [0, 1, 2, 5, 9, 13, 17]

TOTAL_HAND_POINTS = list(dict.fromkeys(THUMB_FINGER + INDEX_FINGER + MIDDLE_FINGER + RING_FINGER + PINKY_FINGER + PALM_HAND))


# ==============================================================
# COLORS
# ==============================================================
BLUE = (255, 0, 0)
CYAN = (0, 200, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)


# ==============================================================
# FACE LANDMARKER MODEL CONFIGURATION
# ==============================================================
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "face_landmarker.task")
options_face = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
)
detector_face = FaceLandmarker.create_from_options(options_face)


# ==============================================================
# HAND LANDMARKER MODEL CONFIGURATION
# ==============================================================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

hand_landmarker_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "hand_landmarker.task")

options_hand = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=hand_landmarker_model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)
detector_hand = HandLandmarker.create_from_options(options_hand)

# ==============================================================
# SCREEN CAPTURE SOURCE
# ==============================================================
class ScreenCapture:
    """
    Wraps mss screen capture with the same .read() / .release() interface
    as cv2.VideoCapture, so the main loop works identically for all 3 modes.
    """
    def __init__(self, monitor_index=1):
        self._sct = mss.mss()
        monitors = self._sct.monitors   # index 0 = all screens combined, 1+ = individual
        if monitor_index >= len(monitors):
            monitor_index = 1
        self._monitor = monitors[monitor_index]
        print(f">> Screen capture on monitor {monitor_index}: "
              f"{self._monitor['width']}x{self._monitor['height']}")

    def read(self):
        """Grab one frame from the screen. Returns (True, bgr_frame)."""
        try:
            shot = self._sct.grab(self._monitor)          # BGRA numpy array
            frame = np.array(shot, dtype=np.uint8)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)  # drop alpha channel
            return True, frame
        except Exception as e:
            print(f"[ScreenCapture] Error: {e}")
            return False, None

    def release(self):
        self._sct.close()

    def isOpened(self):
        return True


def select_input_source():
    """
    Prompts the user to select the input source.
    Returns an object with .read() and .release() compatible with cv2.VideoCapture.
    """
    print("\n" + "="*40)
    print(" SELECT INPUT MODE ")
    print("="*40)
    print("1. Real-time Camera")
    print("2. Video File")
    print("3. Screen Capture")

    while True:
        choice = input("\nEnter choice (1, 2 or 3): ").strip()
        if choice == '1':
            print(">> Starting Camera...")
            return cv2.VideoCapture(0)
        elif choice == '2':
            default_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_files", "meet_base_Trim.mp4")
            path = input(f"Enter video path [default: {default_path}]: ").strip()
            if not path:
                path = default_path
            
            if not os.path.exists(path):
                print(f"[!] File not found: {path}")
                continue
                
            print(f">> Opening video: {path}")
            return cv2.VideoCapture(path)
        elif choice == '3':
            # Show available monitors
            with mss.mss() as sct:
                print("\nAvailable monitors:")
                for i, m in enumerate(sct.monitors):
                    tag = "(all screens)" if i == 0 else f"Monitor {i}"
                    print(f"  {i}. {tag} — {m['width']}x{m['height']}")
            mon = input("Select monitor index [default: 1]: ").strip()
            mon_idx = int(mon) if mon.isdigit() else 1
            return ScreenCapture(monitor_index=mon_idx)
        else:
            print("[!] Invalid choice. Please enter 1, 2 or 3.")


# video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_files", "meet_base_Trim.mp4")
cap = select_input_source()
prev_time = 0

print("Press ESC to exit...")

# --- Initialize PersonTracker ---
tracker = PersonTracker()

gallery_setup_menu(tracker, cap)

prev_time = 0

# Monotonic timestamp counters for MediaPipe VIDEO mode.
# Each detector needs its own strictly-increasing counter.
_face_ts = 0
_hand_ts = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # ---------------------------------------------------------
    # 2. FACE DETECTION & TRACKING (via Module)
    # ---------------------------------------------------------
    detections = tracker.process_frame(frame, debug=False)
    
    detection_list_full = []
    
    # ---------------------------------------------------------
    # 3. EXPRESSION ANALYSIS
    # ---------------------------------------------------------
    for (crop, pid, name) in detections:
        # Mediapipe Face
        h_v, w_v = crop.shape[:2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        mp_image_face = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
        
        # Detect landmarks
        _face_ts += 1
        result_face = detector_face.detect_for_video(mp_image_face, _face_ts)
        
        # Init vars
        left_state = "Indeterminate"
        right_state = "Indeterminate"
        mouth_state = "Indeterminate"
        focused = False
        state = "Normal"
        yawn = False
        
        lm = None
        if result_face.face_landmarks:
            lm = result_face.face_landmarks[0]
            
            # Expressions
            _, _, left_state, right_state = fe.detect_eyes(lm, w_v, h_v)
            _, mouth_state = fe.detect_mouth(lm, w_v, h_v)
            state = fe.detect_smile_grimace_status(lm, w_v, h_v)
            yawn = fe.detect_yawn_status(lm, w_v, h_v)
            focused, _, _, _ = fe.detect_focus(lm, w_v, h_v)
            
            # --- Base Drawing ---
            SUBTLE_WHITE = (180, 180, 180) # Dimmer white
            fe.color_points(crop, lm, range(len(lm)), w_v, h_v, SUBTLE_WHITE, 1)
            fe.draw_polylines(crop, lm, fe.LEFT_EYE_SUPERIOR, w_v, h_v, fe.CYAN)
            fe.draw_polylines(crop, lm, fe.LEFT_EYE_INFERIOR, w_v, h_v, fe.CYAN)
            fe.draw_polylines(crop, lm, fe.RIGHT_EYE_SUPERIOR, w_v, h_v, fe.CYAN)
            fe.draw_polylines(crop, lm, fe.RIGHT_EYE_INFERIOR, w_v, h_v, fe.CYAN)
            fe.draw_iris(crop, lm, w_v, h_v, fe.RED)
            fe.draw_polylines(crop, lm, fe.MOUTH_INNER_IDX_SUPERIOR, w_v, h_v, fe.CYAN)
            fe.draw_polylines(crop, lm, fe.MOUTH_INNER_IDX_INFERIOR, w_v, h_v, fe.CYAN)
            fe.draw_polylines(crop, lm, fe.FACE_EDGES, w_v, h_v, fe.CYAN, thickness=1)

    
        # -----------------------------------------------------
        # HAND ANALYSIS (per crop)
        # -----------------------------------------------------
        hand_gesture_text = "None"
        mp_image_hand = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
        _hand_ts += 1
        result_hand = detector_hand.detect_for_video(mp_image_hand, _hand_ts)
        
        gesture_texts = []
        if result_hand.hand_landmarks:
            for lm_hand in result_hand.hand_landmarks:
                expr = he.hand_expression(lm_hand)
                gesture_texts.append(expr)
                
                # Draw landmarks
                h_v, w_v = crop.shape[:2]
                MATTE_GREEN = (120, 200, 120) 
                for p in lm_hand:
                    cx = int(p.x * w_v)
                    cy = int(p.y * h_v)
                    cv2.circle(crop, (cx, cy), 2, MATTE_GREEN, -1)

        # Merge gestures
        if len(gesture_texts) == 1:
            hand_gesture_text = f"1 hand: {gesture_texts[0]}"
        elif len(gesture_texts) == 2:
            g1, g2 = gesture_texts
            if g1 == g2:
                hand_gesture_text = f"2 hands: {g1}"
            else:
                hand_gesture_text = f"{g1} + {g2}"
        elif len(gesture_texts) > 2:
            hand_gesture_text = f"{len(gesture_texts)} hands"
            
        detection_list_full.append((crop, pid, name, left_state, right_state, mouth_state, focused, state, yawn, hand_gesture_text))
        
    # ---------------------------------------------------------
    # 4. MOSAIC
    # ---------------------------------------------------------
    final_mosaic = tracker.create_mosaic(detection_list_full, max_people=9, cols=3)
    if final_mosaic is not None:
        cv2.imshow("Identity Mosaic", final_mosaic)

    # --- FPS ---
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(frame, f"{fps:.1f} FPS", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    cv2.imshow("Full Frame", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
