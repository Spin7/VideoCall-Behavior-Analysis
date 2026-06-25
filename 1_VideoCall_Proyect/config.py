# ==============================================================
# config.py — Centralized tunable parameters
# VideoCall Behavior Analysis Project
# ==============================================================
# Edit this file to tune the system without touching module code.
# All values are imported by PersonTracking.py, FaceExpressions.py,
# and VideoCall_Behavior_Analysis.py.
# ==============================================================


# --------------------------------------------------------------
# SECTION 1 — FACE DETECTION  (YOLO ONNX)
# PersonTracking.py
# --------------------------------------------------------------

# Minimum confidence score to accept a YOLO face detection.
# Higher → fewer but more certain detections.  Range: 0.0–1.0
YOLO_CONF = 0.6

# IoU threshold for Non-Maximum Suppression.
# Lower → fewer overlapping boxes kept.  Range: 0.0–1.0
YOLO_NMS_IOU = 0.45

# Input resolution for the ONNX model (must match the export size, do not change).
YOLO_IMGSZ = 256


# --------------------------------------------------------------
# SECTION 2 — PERSON TRACKING / IDENTITY MATCHING
# PersonTracking.py
# --------------------------------------------------------------

# Combined similarity threshold (centroid cosine + top-K individual cosines, blended).
# With the multi-region LBPH descriptor, 0.72 is a good starting point.
# Raise to reduce false matches; lower to match more liberally.  Range: 0.0–1.0
COSINE_THRESH = 0.72

# Number of top individual embeddings to average when scoring a match candidate.
# Higher → more robust to outlier embeddings, but slightly slower.
EMBED_TOP_K_MATCH = 3

# SVD residual threshold for the fallback matcher.
# Residual = how much of the embedding lies outside the person's subspace.
# Lower → stricter (1 - residual must be high).  Range: 0.0–1.0
RESIDUAL_THRESH = 0.20

# Maximum embeddings stored per person before pruning the oldest ones.
MAX_EMBS_PER_PERSON = 50

# Fraction of variance explained when choosing the number of SVD components (k).
# Higher → richer subspace, slower matching.  Range: 0.0–1.0
SVD_ENERGY = 0.90

# Hard cap on the number of SVD components per person.
MAX_K = 5

# EMA smoothing factor for bounding-box position (0 = frozen, 1 = no smoothing).
BBOX_ALPHA = 0.10


# --------------------------------------------------------------
# SECTION 3 — EYE DETECTION
# FaceExpressions.py
# --------------------------------------------------------------

# Ratio threshold (min-distance between eyelids / eye width) to classify
# an eye as Open or Closed.  Increase if eyes are detected as closed too often.
EYE_DIST_CLOSE = 0.14   # below this → Closed
EYE_DIST_OPEN  = 0.14   # above this → Open

# EMA smoothing factor applied to eye distance measurements.
# Higher → faster response but more jitter.  Range: 0.0–1.0
ALPHA_EYE = 0.45


# --------------------------------------------------------------
# SECTION 4 — MOUTH / SMILE / GRIMACE DETECTION
# FaceExpressions.py
# --------------------------------------------------------------

# Mouth openness ratio threshold (inner vertical / mouth width).
# Above this → mouth is considered Open.
MOUTH_DIST_OPEN = 0.05

# EMA smoothing factor for mouth distance.
ALPHA_MOUTH = 0.45

# Curvature magnitude threshold to trigger a Smile/Grimace state transition.
# Lower → more sensitive (detects subtle expressions).
K_MAG_THRESH = 0.08

# Weights: inner vs outer lip contours, superior vs inferior arc.
W_INNER     = 0.9
W_OUTER     = 0.1
W_SUPERIOR  = 0.5
W_INFERIOR  = 0.5

# Hysteresis multipliers to avoid flickering between states.
# ON_thresh  = K_MAG_THRESH * HYST_ON   (entering a state)
# OFF_thresh = K_MAG_THRESH * HYST_OFF  (leaving a state)
HYST_ON  = 1.05
HYST_OFF = 0.95

# EMA smoothing for curvature and mouth-open metrics.
ALPHA_CURV       = 0.45
ALPHA_MOUTH_OPEN = 0.45

# Mouth openness threshold below which the open-mouth curvature logic is skipped.
# (Prevents mis-classifying a slightly open mouth as a smile.)
OPEN_MOUTH_MASK_THRESH = 0.012


# --------------------------------------------------------------
# SECTION 5 — YAWN DETECTION
# FaceExpressions.py
# --------------------------------------------------------------

# Smoothed mouth-open ratio that must be exceeded to start counting frames.
YAWN_THRESH = 0.25

# Number of consecutive frames mouth must be open above YAWN_THRESH
# before a yawn is confirmed.  Increase to reduce false positives.
YAWN_MIN_FRAMES = 10


# --------------------------------------------------------------
# SECTION 6 — FOCUS / GAZE DETECTION
# FaceExpressions.py
# --------------------------------------------------------------

# Maximum normalised iris displacement (horizontal) to consider an eye "centred".
DX_THRESH = 0.16

# Maximum normalised iris displacement (vertical) to consider an eye "centred".
DY_THRESH = 0.16

# Maximum normalised distance between iris midpoint and nose tip.
# Used to detect divergent gaze / looking sideways.
VERGENCE_THRESH = 0.03

# EMA smoothing factor for iris position.
ALPHA_GAZE = 0.50


# --------------------------------------------------------------
# SECTION 7 — EMBEDDING DESCRIPTOR
# PersonTracking.py → compute_embedding
# --------------------------------------------------------------

# Face crop is resized to this square size before feature extraction.
# Larger = more detail but slower.  Must be divisible by EMBED_GRID_ROWS/COLS.
EMBED_FACE_SIZE = 96

# Spatial grid for multi-region LBP.
# The face is divided into ROWS × COLS cells; LBP is computed per cell.
# More cells → more spatial resolution, richer descriptor.
EMBED_GRID_ROWS = 6
EMBED_GRID_COLS = 6

# Number of histogram bins per LBP cell.
# 32 gives a compact but expressive representation.
EMBED_LBP_BINS = 32

# Weights for combining LBP texture and HSV color in the final descriptor.
# LBP is more person-specific; HSV adds skin/hair tone as secondary cue.
# Must sum to 1.0.
EMBED_LBP_WEIGHT   = 0.80
EMBED_COLOR_WEIGHT = 0.20
