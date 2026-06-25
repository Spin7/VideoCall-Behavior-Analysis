import cv2
import mediapipe as mp
import numpy as np
import time
import os
try:
    from config import (
        EYE_DIST_CLOSE, EYE_DIST_OPEN, ALPHA_EYE,
        MOUTH_DIST_OPEN, ALPHA_MOUTH,
        K_MAG_THRESH, W_INNER, W_OUTER, W_SUPERIOR, W_INFERIOR,
        HYST_ON, HYST_OFF, ALPHA_CURV, ALPHA_MOUTH_OPEN, OPEN_MOUTH_MASK_THRESH,
        YAWN_THRESH, YAWN_MIN_FRAMES,
        DX_THRESH, DY_THRESH, VERGENCE_THRESH, ALPHA_GAZE,
    )
except ImportError:
    # --- Standalone defaults (used when config.py is not available) ---
    EYE_DIST_CLOSE        = 0.14
    EYE_DIST_OPEN         = 0.14
    ALPHA_EYE             = 0.45
    MOUTH_DIST_OPEN       = 0.05
    ALPHA_MOUTH           = 0.45
    K_MAG_THRESH          = 0.08
    W_INNER               = 0.9
    W_OUTER               = 0.1
    W_SUPERIOR            = 0.5
    W_INFERIOR            = 0.5
    HYST_ON               = 1.05
    HYST_OFF              = 0.95
    ALPHA_CURV            = 0.45
    ALPHA_MOUTH_OPEN      = 0.45
    OPEN_MOUTH_MASK_THRESH = 0.012
    YAWN_THRESH           = 0.25
    YAWN_MIN_FRAMES       = 10
    DX_THRESH             = 0.16
    DY_THRESH             = 0.16
    VERGENCE_THRESH       = 0.03
    ALPHA_GAZE            = 0.50

# ---------------------------
# Indexes (face mesh 478)
# ---------------------------
LEFT_EYE_SUPERIOR = [33, 246, 161, 160, 159, 158, 157, 173, 133]
LEFT_EYE_INFERIOR = [33, 7, 163, 144, 145, 153, 154, 155, 133]
RIGHT_EYE_SUPERIOR = [362, 398, 384, 385, 386, 387, 388, 466, 263]
RIGHT_EYE_INFERIOR = [362, 382, 381, 380, 374, 373, 390, 249, 263]

MOUTH_OUTER_IDX_INFERIOR = [61,146,91,181,84,17,314,405,321,375,291]
MOUTH_INNER_IDX_INFERIOR = [78,95,88,178,87,14,317,402,318,324]
MOUTH_OUTER_IDX_SUPERIOR = [61,185,40,39,37,0,267,269,270,409,291]
MOUTH_INNER_IDX_SUPERIOR = [78,191,80,81,82,13,312,311,310,415,308]

MOUTH_LEFT_IDX = 61
MOUTH_RIGHT_IDX = 291


LEFT_EYE_SUPERIOR = [33, 246, 161, 160, 159, 158, 157, 173, 133]
LEFT_EYE_INFERIOR = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LEFT_EYE_IDX = list(dict.fromkeys(LEFT_EYE_INFERIOR + LEFT_EYE_SUPERIOR))

RIGHT_EYE_SUPERIOR  = [362, 398, 384, 385, 386, 387, 388, 466, 263]
RIGHT_EYE_INFERIOR  = [362, 382, 381, 380, 374, 373, 390, 249, 263]
RIGHT_EYE_IDX = list(dict.fromkeys(RIGHT_EYE_SUPERIOR + RIGHT_EYE_INFERIOR))

LEFT_IRIS_IDX = [468]
RIGHT_IRIS_IDX = [473]

FACE_EDGES = [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 
              251, 284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162, 127, 234, 
              93, 132, 58, 172, 136, 150, 149, 176, 148, 152]

# index fingertip of the nose (for symmetry / vergence)
NOSE_IDX = 19

# ---------------------------
# Thresholds / parameters
# ---------------------------
# --- All tunable parameters are now in config.py ---
sign_for_smile = -1.0   # sign convention (not a threshold, kept here)

# Colors
BLUE = (255, 0, 0)
CYAN = (0, 200, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)

COLOR_NEUTRAL = (0,200,200)   
COLOR_SMILE = (0,255,0)         # green
COLOR_GRIMACE = (0,0,255)       # red
COLOR_INNER = (0,200,255)
COLOR_OUTER = (255,200,0)
COLOR_LANDMARK = (200,200,200)
COLOR_EYE_POLY  = (180, 180, 180)
COLOR_FACE_EDGE = (120, 120, 120)

# ---------------------------
# Utilities
# ---------------------------
def to_px_check(lm, idx, w, h):
    """
    Returns pixel coordinates (x, y) for a given landmark index.
    Checks bounds and returns None if index is invalid.
    
    Args:
        lm: List of landmarks.
        idx: Index of the landmark to retrieve.
        w: Image width.
        h: Image height.
    """
    if idx < len(lm):
        return np.array([lm[idx].x * w, lm[idx].y * h], dtype=float)
    return None

def to_px_lm(lm_pt, w, h):
    """
    Converts a single landmark or point to pixel coordinates (int tuple).
    Handles both MediaPipe NormalizedLandmark objects and indexable arrays.
    
    Args:
        lm_pt: Landmark object (with .x, .y) or tuple/array (x, y).
        w: Image width.
        h: Image height.
    """
    if hasattr(lm_pt, 'x'):
        return int(lm_pt.x * w), int(lm_pt.y * h)
    return int(lm_pt[0] * w), int(lm_pt[1] * h)

def to_sq_norm(lm, idx, ar):
    """
    Returns (x, y) where x is 0..1, and y is scaled by Aspect Ratio (h/w)
    to preserve true shape geometry relative to width. Useful for calculating
    geometric properties like curvature independent of image stretching.
    """
    if idx < len(lm):
        return np.array([lm[idx].x, lm[idx].y * ar], dtype=float)
    return None

def euclid_dist(a, b):
    """Calculates Euclidean distance between two points."""
    return float(np.linalg.norm(np.array(a) - np.array(b)))

def poly_min_dist_px(polyA, polyB):
    """
    Calculates the average minimum distance between two sets of points (polylines).
    Used for estimating mouth/eye opening.
    """
    if len(polyA) == 0 or len(polyB) == 0:
        return float('inf')
    A = np.array(polyA)
    B = np.array(polyB)
    # Compute distance matrix
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    minAtoB = D.min(axis=1)
    minBtoA = D.min(axis=0)
    return float((minAtoB.mean() + minBtoA.mean()) / 2.0)

def polyline_curvatures_sq(pts_sq):
    """
    Calculates curvature for a sequence of points in square-normalized space.
    Returns an array of curvature values using the circumcircle radius formula approximation
    (related to cross product of segments).
    """
    pts = np.array(pts_sq, dtype=float)
    n = len(pts)
    if n < 3:
        return np.array([])
    k = []
    for i in range(1, n-1):
        p0 = pts[i-1]; p1 = pts[i]; p2 = pts[i+1]
        v1 = p1 - p0; v2 = p2 - p1
        l1 = np.linalg.norm(v1); l2 = np.linalg.norm(v2)
        if l1 < 1e-8 or l2 < 1e-8:
            k.append(0.0); continue
        cross = v1[0]*v2[1] - v1[1]*v2[0]
        # Curvature with signed area
        k.append(cross / (l1 * l2))
    return np.array(k)

def curvature_stats_sq(lm, indices, ar):
    """
    Computes mean and magnitude of curvature for a specific landmark curve.
    Uses Aspect-Ratio corrected coordinates.
    """
    pts = [to_sq_norm(lm, i, ar) for i in indices]
    pts = [p for p in pts if p is not None]
    if len(pts) < 3:
        return 0.0, 0.0
    pts_sorted = sorted(pts, key=lambda p: float(p[0]))
    k_arr = polyline_curvatures_sq(pts_sorted)
    if k_arr.size == 0:
        return 0.0, 0.0
    return float(np.mean(k_arr)), float(np.mean(np.abs(k_arr)))

def ema(prev, curr, alpha):
    """Exponential Moving Average smoothing."""
    return alpha * curr + (1 - alpha) * prev if prev is not None else curr

def mean_xy_px(lm, indices, w, h):
    """Calculates the mean (centroid) pixel coordinate of a set of landmarks."""
    pts = [to_px_check(lm, i, w, h) for i in indices]
    pts = [p for p in pts if p is not None]
    return np.mean(pts, axis=0) if len(pts) else np.array([0.0, 0.0])


def draw_status_panel(frame, items, x_ratio=0.65, width_ratio=1,
                      bg_alpha=0.45, line_h=22):
    """
    Draws a semi-transparent status panel on the frame.
    
    Args:
        frame: Target image.
        items: List of (label, value, color) to display.
    """
    h, w = frame.shape[:2]
    x0 = int(w * x_ratio)
    panel_w = int(w * width_ratio)
    panel_h = line_h * (len(items) + 1)

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x0, 10),
        (x0 + panel_w, 10 + panel_h),
        (0, 0, 0),
        -1
    )

    cv2.addWeighted(overlay, bg_alpha, frame, 1 - bg_alpha, 0, frame)

    y = 10 + line_h
    for label, value, color in items:
        if y + 10 > h: break 
        cv2.putText(
            frame,
            f"{label:<12}: {value}",
            (x0 + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA
        )
        y += line_h

# ---------------------------
# Drawing Functions
# ---------------------------
def draw_polylines(frame, lm, indices, w, h, color, thickness=2):
    pts = [to_px_check(lm, i, w, h) for i in indices]
    pts = [p for p in pts if p is not None]
    if len(pts) >= 2:
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, color, thickness)

def color_points(frame, lm, indices, w, h, color, radius=1):
    for i in indices:
        p = to_px_check(lm, i, w, h)
        if p is not None:
            cv2.circle(frame, (int(p[0]), int(p[1])), radius, color, -1)

def draw_iris(frame, lm, w, h, color):
    for idx in [468, 473]:
        p = to_px_check(lm, idx, w, h)
        if p is not None:
            cv2.circle(frame, (int(p[0]), int(p[1])), 3, color, -1)

# ---------------------------
# FUNCTIONS THAT RECEIVE lm, w, h
# ---------------------------
def detect_eyes(lm, w, h):
    # Using Pixel Logic for robustness against AR
    def measure_eye_ratio(indices_sup, indices_inf, i_ext1, i_ext2):
        upper = [to_px_check(lm, i, w, h) for i in indices_sup]
        lower = [to_px_check(lm, i, w, h) for i in indices_inf]
        upper = [p for p in upper if p is not None]
        lower = [p for p in lower if p is not None]
        
        p_ext1 = to_px_check(lm, i_ext1, w, h)
        p_ext2 = to_px_check(lm, i_ext2, w, h)
        
        if p_ext1 is not None and p_ext2 is not None:
             width_px = euclid_dist(p_ext1, p_ext2)
        else:
             width_px = w * 0.06 # Fallback based on image width
             
        if width_px < 1e-6: width_px = 1.0
        
        min_dist_px = poly_min_dist_px(upper, lower)
        ratio = min_dist_px / width_px
        return ratio

    left_ratio = measure_eye_ratio(LEFT_EYE_SUPERIOR, LEFT_EYE_INFERIOR, 33, 133)
    right_ratio = measure_eye_ratio(RIGHT_EYE_SUPERIOR, RIGHT_EYE_INFERIOR, 362, 263)

    left_state = "Open" if left_ratio > EYE_DIST_OPEN else ("Close" if left_ratio < EYE_DIST_CLOSE else "Indeterminate")
    right_state = "Open" if right_ratio > EYE_DIST_OPEN else ("Close" if right_ratio < EYE_DIST_CLOSE else "Indeterminate")

    return left_ratio, right_ratio, left_state, right_state

def detect_mouth(lm, w, h):
    upper = [to_px_check(lm, i, w, h) for i in MOUTH_INNER_IDX_SUPERIOR]
    lower = [to_px_check(lm, i, w, h) for i in MOUTH_INNER_IDX_INFERIOR]
    upper = [p for p in upper if p is not None]
    lower = [p for p in lower if p is not None]
    
    p_left = to_px_check(lm, MOUTH_LEFT_IDX, w, h)
    p_right = to_px_check(lm, MOUTH_RIGHT_IDX, w, h)
    
    dist_px = poly_min_dist_px(upper, lower)
    
    if p_left is not None and p_right is not None:
        width_px = euclid_dist(p_left, p_right)
    else:
        width_px = w * 0.2
        
    if width_px < 1e-6: width_px = 1.0
    
    ratio = dist_px / width_px
    
    mouth_state = "Open" if ratio > MOUTH_DIST_OPEN else ("Close" if ratio < MOUTH_DIST_OPEN else "Indeterminate")
    return ratio, mouth_state

def detect_smile_grimace(lm, w, h):
    """
    Uses Square-Normalized coordinates (x, y*ar) for curvature to be 
    invariant to Image Aspect Ratio.
    """
    ar = float(h) / float(w) if w > 0 else 1.0
    
    inner_inf_mean, inner_inf_mag = curvature_stats_sq(lm, MOUTH_INNER_IDX_INFERIOR, ar)
    inner_sup_mean, inner_sup_mag = curvature_stats_sq(lm, MOUTH_INNER_IDX_SUPERIOR, ar)
    outer_inf_mean, outer_inf_mag = curvature_stats_sq(lm, MOUTH_OUTER_IDX_INFERIOR, ar)
    outer_sup_mean, outer_sup_mag = curvature_stats_sq(lm, MOUTH_OUTER_IDX_SUPERIOR, ar)

    k_mean_raw = (W_INNER * (W_INFERIOR * inner_inf_mean + W_SUPERIOR * inner_sup_mean) +
                  W_OUTER * (W_INFERIOR * outer_inf_mean + W_SUPERIOR * outer_sup_mean))
    k_mag_raw =  (W_INNER * (W_INFERIOR * inner_inf_mag  + W_SUPERIOR * inner_sup_mag)  +
                  W_OUTER * (W_INFERIOR * outer_inf_mag  + W_SUPERIOR * outer_sup_mag))

    # Re-use mouth detect ratio for consistency
    mouth_open_norm, _ = detect_mouth(lm, w, h)

    return k_mean_raw, k_mag_raw, mouth_open_norm

# ==============================================================
# STATE VARIABLES (encapsulated for module usage)
# ==============================================================
_prev_k_mean = None
_prev_k_mag = None
_prev_mouth_open = None
_state = "NEUTRAL"

def detect_smile_grimace_status(lm, w, h):
    """
    Stateful version of smile/grimace detection.
    Returns: "NEUTRAL", "SMILE", or "GRIMACE"
    """
    global _prev_k_mean, _prev_k_mag, _prev_mouth_open, _state
    
    # 1. Raw metrics
    k_mean_raw, k_mag_raw, mouth_open_raw = detect_smile_grimace(lm, w, h)

    # 2. EMA Smoothing
    k_mean_s = ema(_prev_k_mean, k_mean_raw, ALPHA_CURV)
    k_mag_s = ema(_prev_k_mag, k_mag_raw, ALPHA_CURV)
    mouth_open_norm_s = ema(_prev_mouth_open, mouth_open_raw, ALPHA_MOUTH_OPEN)

    _prev_k_mean = k_mean_s
    _prev_k_mag = k_mag_s
    _prev_mouth_open = mouth_open_norm_s

    # 3. Decision Logic
    k_effective = sign_for_smile * k_mean_s
    on_thresh = K_MAG_THRESH * HYST_ON
    off_thresh = K_MAG_THRESH * HYST_OFF

    new_state = _state
    
    if mouth_open_norm_s > OPEN_MOUTH_MASK_THRESH:
        if k_mag_s > 3 * K_MAG_THRESH and k_effective > 0:
            new_state = "SMILE"
        else:
            new_state = "NEUTRAL"
    else:
        if _state == "NEUTRAL":
            if k_mag_s > on_thresh:
                new_state = "SMILE" if k_effective > 0 else "GRIMACE"
            else:
                new_state = "NEUTRAL"
        elif _state == "SMILE":
            if k_mag_s < off_thresh or k_effective <= 0:
                new_state = "NEUTRAL"
            else:
                new_state = "SMILE"
        elif _state == "GRIMACE":
            if k_mag_s < off_thresh or k_effective >= 0:
                new_state = "NEUTRAL"
            else:
                new_state = "GRIMACE"
            
    _state = new_state
    return _state

def detect_yawn_status(lm, w, h):
    """
    Wraps detect_yawn but ensures internal logic is consistent if needed.
    Currently re-calculates mouth opening since detect_yawn expects 'mouth_open_norm_s'.
    Efficiency: re-uses value from internal state if synchronized, 
    but for safety we re-compute small overhead or use the one from smile logic.
    For simplicity here, we assume sequential calls.
    """
    # Note: detect_yawn relies on global `yawn_counter` and an argument `mouth_open_norm_s`
    # We need to make sure we pass the SMOOTHED mouth opening.
    # Since we computed it in `detect_smile_grimace_status`, we can use `_prev_mouth_open`.
    
    if _prev_mouth_open is None:
        return False
        
    return detect_yawn(_prev_mouth_open)

# ---------------------------
# Function to detect yawns
# ---------------------------
yawn_THRESH     = YAWN_THRESH
yawn_MIN_FRAMES = YAWN_MIN_FRAMES

yawn_counter = 0  # internal frame counter

def detect_yawn(mouth_open_norm_s):
    """
    Returns True if a yawn is detected based on sustained mouth opening.
    Uses threshold and consecutive frame count.
    """
    global yawn_counter
    if mouth_open_norm_s > yawn_THRESH:
        yawn_counter += 1
    else:
        yawn_counter = 0

    if yawn_counter >= yawn_MIN_FRAMES:
        return True
    return False


# ---------------------------
# Function to evaluate eye focus
# ---------------------------
# ALPHA_EYE is overridden here with the gaze-specific smoothing factor
ALPHA_EYE = ALPHA_GAZE


def detect_focus(lm, w, h, prev_left=None, prev_right=None):
    """
    lm: list of landmarks
    w, h: dimensions
    """
    focused = False
    left_centered = right_centered = False
    
    def get_pt(idx): 
        if idx < len(lm): return np.array([lm[idx].x, lm[idx].y])
        return np.array([0.5, 0.5])

    left_eye_center = np.mean([get_pt(i) for i in LEFT_EYE_IDX], axis=0)
    right_eye_center = np.mean([get_pt(i) for i in RIGHT_EYE_IDX], axis=0)
    
    l_iris = get_pt(LEFT_IRIS_IDX[0])
    r_iris = get_pt(RIGHT_IRIS_IDX[0])
    
    # Measure eye width/height in Normalized space
    def dist_norm(i1, i2): return np.linalg.norm(get_pt(i1)-get_pt(i2))
    
    left_w = dist_norm(33, 133) or 0.06
    right_w = dist_norm(362, 263) or left_w
    
    # Height approximation
    left_ys = [lm[i].y for i in LEFT_EYE_IDX if i<len(lm)]
    left_h = (max(left_ys)-min(left_ys)) if left_ys else left_w*0.4
    
    right_ys = [lm[i].y for i in RIGHT_EYE_IDX if i<len(lm)]
    right_h = (max(right_ys)-min(right_ys)) if right_ys else right_w*0.4
    
    # Robustness
    left_h = max(left_h, left_w*0.2)
    right_h = max(right_h, right_w*0.2)
    
    dx_l = (l_iris[0]-left_eye_center[0])/left_w
    dy_l = (l_iris[1]-left_eye_center[1])/left_h
    dx_r = (r_iris[0]-right_eye_center[0])/right_w
    dy_r = (r_iris[1]-right_eye_center[1])/right_h

    # EMA
    if prev_left is None:
        left_s = np.array([dx_l, dy_l])
        right_s = np.array([dx_r, dy_r])
    else:
        left_s = np.array([ema(prev_left[0], dx_l, ALPHA_EYE), ema(prev_left[1], dy_l, ALPHA_EYE)])
        right_s = np.array([ema(prev_right[0], dx_r, ALPHA_EYE), ema(prev_right[1], dy_r, ALPHA_EYE)])

    left_centered = abs(left_s[0]) < DX_THRESH and abs(left_s[1]) < DY_THRESH
    right_centered = abs(right_s[0]) < DX_THRESH and abs(right_s[1]) < DY_THRESH

    nose = get_pt(NOSE_IDX)
    mid_iris_x = (l_iris[0]+r_iris[0])/2
    vergence_err = abs(mid_iris_x - nose[0])
    vergence_ok = vergence_err < VERGENCE_THRESH

    focused = left_centered and right_centered and vergence_ok
    return focused, left_s, right_s, vergence_err

# ---------------------------
# MAIN 
# ---------------------------
def main(model_path="face_landmarker.task", cam_index=0):
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_faces=1,
    )
    detector = FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(cam_index)

    prev_k_mean = None
    prev_k_mag = None
    prev_mouth_open = None
    state = "NEUTRAL"
    prev_time = 0.0

    print("Press ESC to exit...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = int(time.time() * 1000)

        result = detector.detect_for_video(mp_image, timestamp)

        if result.face_landmarks:
            lm = result.face_landmarks[0]

            left_d, right_d, left_state, right_state = detect_eyes(lm, w, h)
            mouth_dist_norm, mouth_state = detect_mouth(lm, w, h)
            k_mean_raw, k_mag_raw, mouth_open_raw = detect_smile_grimace(lm, w, h)

            k_mean_s = ema(prev_k_mean, k_mean_raw, ALPHA_CURV)
            k_mag_s = ema(prev_k_mag, k_mag_raw, ALPHA_CURV)
            mouth_open_norm_s = ema(prev_mouth_open, mouth_open_raw, ALPHA_MOUTH_OPEN)

            prev_k_mean = k_mean_s
            prev_k_mag = k_mag_s
            prev_mouth_open = mouth_open_norm_s

            k_effective = sign_for_smile * k_mean_s
            on_thresh = K_MAG_THRESH * HYST_ON
            off_thresh = K_MAG_THRESH * HYST_OFF

            if mouth_open_norm_s > OPEN_MOUTH_MASK_THRESH:
                if k_mag_s > 3 * K_MAG_THRESH and k_effective > 0:
                    new_state = "SMILE"
                else:
                    new_state = "NEUTRAL"
            else:
                if state == "NEUTRAL":
                    if k_mag_s > on_thresh:
                        new_state = "SMILE" if k_effective > 0 else "GRIMACE"
                    else:
                        new_state = "NEUTRAL"
                elif state == "SMILE":
                    if k_mag_s < off_thresh or k_effective <= 0:
                        new_state = "NEUTRAL"
                    else:
                        new_state = "SMILE"
                elif state == "GRIMACE":
                    if k_mag_s < off_thresh or k_effective >= 0:
                        new_state = "NEUTRAL"
                    else:
                        new_state = "GRIMACE"

            state = new_state
            yawn = detect_yawn(mouth_open_norm_s)
            
            focused, left_s, right_s, vergence_err = detect_focus(lm, w, h)

            # Draw arrows
            l_eye_px = to_px_lm(mean_xy_px(lm, LEFT_EYE_IDX, 1, 1), w, h) 
            r_eye_px = to_px_lm(mean_xy_px(lm, RIGHT_EYE_IDX, 1, 1), w, h)

            cv2.arrowedLine(frame, l_eye_px, (l_eye_px[0]+int(left_s[0]*100), l_eye_px[1]+int(left_s[1]*100)), (0,200,200), 2, tipLength=0.3)
            cv2.arrowedLine(frame, r_eye_px, (r_eye_px[0]+int(right_s[0]*100), r_eye_px[1]+int(right_s[1]*100)), (0,200,200), 2, tipLength=0.3)

            for p in lm:
                cv2.circle(frame, to_px_lm(p, w, h), 1, COLOR_LANDMARK, -1)

            def px_list(indices):
                return [to_px_lm(lm[i], w, h) for i in indices if i < len(lm)]

            # Polylines ...
            inner_inf_px = px_list(MOUTH_INNER_IDX_INFERIOR)
            inner_sup_px = px_list(MOUTH_INNER_IDX_SUPERIOR)
            outer_inf_px = px_list(MOUTH_OUTER_IDX_INFERIOR)
            outer_sup_px = px_list(MOUTH_OUTER_IDX_SUPERIOR)

            color_main = (
                COLOR_SMILE if state == "SMILE"
                else COLOR_GRIMACE if state == "GRIMACE"
                else COLOR_NEUTRAL
            )

            for poly, col in [
                (outer_sup_px, COLOR_OUTER),
                (outer_inf_px, COLOR_OUTER),
                (inner_sup_px, COLOR_INNER),
                (inner_inf_px, COLOR_INNER),
            ]:
                if len(poly) >= 2:
                    cv2.polylines(frame, [np.array(poly, np.int32)], False, col, 2)

            if MOUTH_LEFT_IDX < len(lm):
                cv2.circle(frame, to_px_lm(lm[MOUTH_LEFT_IDX], w, h), 4, color_main, -1)
            if MOUTH_RIGHT_IDX < len(lm):
                cv2.circle(frame, to_px_lm(lm[MOUTH_RIGHT_IDX], w, h), 4, color_main, -1)

            # Eyes
            def sort_circular(pts):
                pts = np.array(pts, dtype=float)
                if pts.shape[0] == 0: return pts.astype(np.int32)
                center = pts.mean(axis=0)
                angles = np.arctan2(pts[:,1] - center[1], pts[:,0] - center[0])
                order = np.argsort(angles)
                return pts[order].astype(np.int32)

            left_eye_px  = px_list(LEFT_EYE_IDX)
            right_eye_px = px_list(RIGHT_EYE_IDX)

            if len(left_eye_px) >= 3:
                cv2.polylines(frame, [sort_circular(left_eye_px)], True, COLOR_EYE_POLY, 2)

            if len(right_eye_px) >= 3:
                cv2.polylines(frame, [sort_circular(right_eye_px)], True, COLOR_EYE_POLY, 2)

            # Face Edge
            face_edge_px = px_list(FACE_EDGES)
            if len(face_edge_px) >= 3:
                cv2.polylines(frame, [np.array(face_edge_px, np.int32)], False, COLOR_FACE_EDGE, 3)
            
            # SIDE PANEL
            state_color = {"SMILE": (0, 220, 0), "GRIMACE": (0, 0, 220), "NEUTRAL": (180, 180, 180)}[state]
            focus_color = (0, 220, 0) if focused else (0, 0, 220)

            panel_items = [
                ("state", state, state_color),
                ("Focus", "OK" if focused else "NO", focus_color),
                ("Vergence", f"{vergence_err:.3f}", (150, 150, 150)),
                ("Left Eye", left_state, (150, 150, 150)),
                ("Right Eye", right_state, (150, 150, 150)),
                ("Mouth", mouth_state, (150, 150, 150)),
                ("Curv", f"{k_mean_s:+.4f}", (130, 130, 130)),
                ("Curv |k|", f"{k_mag_s:.4f}", (130, 130, 130)),
            ]

            draw_status_panel(frame, panel_items)
            
            if yawn: cv2.putText(frame, "yawn", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,0,200), 2)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
        prev_time = curr_time
        cv2.putText(frame, f"{fps:.1f} FPS", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
        cv2.imshow("Face Analysis", frame)
        if cv2.waitKey(1) & 0xFF == 27: break

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

if __name__ == "__main__":
    _model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "face_landmarker.task")
    main(_model_path, 0)
