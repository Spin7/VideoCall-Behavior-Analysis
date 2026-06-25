import cv2
import numpy as np
import pickle
import os
import onnxruntime as ort

from gallery_builder import GalleryBuilder
from config import (
    YOLO_CONF, YOLO_NMS_IOU, YOLO_IMGSZ,
    COSINE_THRESH, RESIDUAL_THRESH,
    MAX_EMBS_PER_PERSON, SVD_ENERGY, MAX_K,
    BBOX_ALPHA,
    EMBED_FACE_SIZE, EMBED_GRID_ROWS, EMBED_GRID_COLS,
    EMBED_LBP_BINS, EMBED_LBP_WEIGHT, EMBED_COLOR_WEIGHT,
    EMBED_TOP_K_MATCH,
)

# ==============================================================
# CONSTANTS & PARAMETERS
# ==============================================================
_HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(_HERE, "utils", "caritas.onnx")
GALLERY_PATH = os.path.join(_HERE, "utils", "face_gallery2.pkl")
# --- All tunable parameters are now in config.py ---
IMGSZ = YOLO_IMGSZ          # alias used internally
CONF  = YOLO_CONF
NMS_IOU_THRESH = YOLO_NMS_IOU
USE_FACENET = False

# ==============================================================
# ONNX INFERENCE HELPERS  (pre/post-processing)
# ==============================================================
def _letterbox(image, new_size=256, color=(114, 114, 114)):
    """Resize with padding to maintain aspect ratio."""
    h, w = image.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(w * scale), int(h * scale)
    img_resized = cv2.resize(image, (nw, nh))
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    top  = (new_size - nh) // 2
    left = (new_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img_resized
    return canvas, scale, left, top


def _preprocess(frame, size=256):
    """BGR frame -> ONNX float32 tensor + letterbox params."""
    img, scale, pad_x, pad_y = _letterbox(frame, size)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[None, ...]   # (1, 3, H, W)
    return img, scale, pad_x, pad_y


def _nms(boxes, scores, iou_threshold=0.45):
    """Vectorised NMS."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[np.where(iou <= iou_threshold)[0] + 1]
    return keep


def _decode_output(output, frame_h, frame_w, scale, pad_x, pad_y,
                   conf_thresh=0.45, iou_thresh=0.45, imgsz=256):
    """Decode raw YOLO ONNX output to (boxes_xyxy, scores) in original pixel space."""
    out = np.squeeze(output[0])
    if out.ndim == 2 and out.shape[0] != out.shape[1] and out.shape[0] < out.shape[1]:
        out = out.T                       # (N,6) or (N,5)

    cx, cy = out[:, 0], out[:, 1]
    bw, bh = out[:, 2], out[:, 3]
    scores = out[:, 4]

    # Auto-detect coordinate scale
    if np.max(bw) <= 2.0:
        cx = cx * imgsz; cy = cy * imgsz
        bw = bw * imgsz; bh = bh * imgsz

    # cx/cy/bw/bh -> xyxy in letterboxed space
    x1 = cx - bw / 2 - pad_x
    y1 = cy - bh / 2 - pad_y
    x2 = cx + bw / 2 - pad_x
    y2 = cy + bh / 2 - pad_y

    # Back to original image pixels
    x1 /= scale; x2 /= scale
    y1 /= scale; y2 /= scale

    boxes = np.stack([x1, y1, x2, y2], axis=1)
    boxes[:, 0] = np.clip(boxes[:, 0], 0, frame_w)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, frame_h)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, frame_w)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, frame_h)

    mask = scores > conf_thresh
    boxes, scores = boxes[mask], scores[mask]
    if len(boxes) == 0:
        return boxes, scores

    keep = _nms(boxes, scores, iou_thresh)
    boxes, scores = boxes[keep], scores[keep]
    order = scores.argsort()[::-1]
    return boxes[order].astype(int), scores[order]


# ==============================================================
# PERSON TRACKER
# ==============================================================
class PersonTracker:
    def __init__(self, model_path=YOLO_MODEL_PATH, gallery_path=GALLERY_PATH):
        self.gallery_path = gallery_path
        # Load ONNX model — CPU only, no torch required
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        self.face_gallery = {}
        self.name_list = []
        self.bbox_state = {}  # person_id -> smoothed bbox
        
        self.load_gallery()

    def load_gallery(self):
        try:
            if os.path.exists(self.gallery_path):
                with open(self.gallery_path, "rb") as f:
                    self.face_gallery = pickle.load(f)
                self.name_list = sorted(list(self.face_gallery.keys()))
                print(f"✓ Gallery loaded ({len(self.name_list)} people).")
            else:
                print("No gallery found, starting fresh.")
                self.face_gallery, self.name_list = {}, []
        except Exception as e:
            print(f"[Error loading gallery]: {e}")
            self.face_gallery, self.name_list = {}, []

    def save_gallery(self):
        with open(self.gallery_path, 'wb') as f:
            pickle.dump(self.face_gallery, f)
        print(f"Gallery saved to {self.gallery_path}.")

    # ---------------------------------------------------------
    # EMBEDDING LOGIC
    # ---------------------------------------------------------
    def compute_embedding(self, crop_bgr):
        """
        Multi-region LBPH + HSV face descriptor.

        The face is divided into a spatial grid (EMBED_GRID_ROWS × EMBED_GRID_COLS).
        For each cell an LBP histogram is computed, preserving WHERE on the face
        each texture pattern appears (eyes, nose, mouth regions matter separately).
        CLAHE is applied first for illumination normalisation.
        LBP texture (80%) + HSV color (20%) are then fused.

        Descriptor dimension: GRID_ROWS × GRID_COLS × LBP_BINS + 24 (HSV)
        = 6×6×32 + 24 = 1176 dims (with defaults).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        try:
            face = cv2.resize(crop_bgr, (EMBED_FACE_SIZE, EMBED_FACE_SIZE))

            # --- Illumination normalisation (CLAHE on grayscale) ---
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            gray = clahe.apply(gray)

            # --- Multi-region LBP: compute per cell ---
            cell_h = EMBED_FACE_SIZE // EMBED_GRID_ROWS
            cell_w = EMBED_FACE_SIZE // EMBED_GRID_COLS
            lbp_parts = []
            for r in range(EMBED_GRID_ROWS):
                for c in range(EMBED_GRID_COLS):
                    cell = gray[r * cell_h:(r + 1) * cell_h,
                                c * cell_w:(c + 1) * cell_w]
                    if cell.shape[0] < 3 or cell.shape[1] < 3:
                        lbp_parts.append(np.zeros(EMBED_LBP_BINS, dtype=np.float32))
                        continue
                    # Vectorised 8-neighbour LBP
                    ctr = cell[1:-1, 1:-1].astype(np.int32)
                    nbs = [
                        cell[0:-2, 0:-2], cell[0:-2, 1:-1], cell[0:-2, 2:],
                        cell[1:-1, 2:],   cell[2:,   2:],   cell[2:,   1:-1],
                        cell[2:,   0:-2], cell[1:-1, 0:-2]
                    ]
                    code = np.zeros_like(ctr, dtype=np.uint8)
                    for bit, nb in enumerate(nbs):
                        code |= ((nb >= ctr).astype(np.uint8) << bit)
                    hist, _ = np.histogram(code, bins=EMBED_LBP_BINS, range=(0, 256))
                    # Normalise cell histogram independently
                    n = np.linalg.norm(hist) + 1e-12
                    lbp_parts.append(hist.astype(np.float32) / n)

            lbp_desc = np.concatenate(lbp_parts)   # (ROWS*COLS*BINS,)

            # --- HSV color histogram: 16H + 8S = 24 bins ---
            hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [8],  [0, 256]).flatten()
            color_desc = np.concatenate([h_hist, s_hist]).astype(np.float32)

            # --- Normalise then weight-blend ---
            lbp_norm   = lbp_desc   / (np.linalg.norm(lbp_desc)   + 1e-12)
            color_norm = color_desc / (np.linalg.norm(color_desc) + 1e-12)
            desc = np.concatenate([EMBED_LBP_WEIGHT   * lbp_norm,
                                   EMBED_COLOR_WEIGHT * color_norm])
            return desc / (np.linalg.norm(desc) + 1e-12)

        except Exception as e:
            print("Error computing embedding:", e)
            return None

    def add_embedding(self, name, emb):
        emb = np.array(emb).astype(np.float32)
        if name not in self.face_gallery:
            self.face_gallery[name] = {'embs': []}
            if name not in self.name_list:
                self.name_list.append(name)
                self.name_list.sort()
        
        self.face_gallery[name]['embs'].append(emb)
        if len(self.face_gallery[name]['embs']) > MAX_EMBS_PER_PERSON:
            self.face_gallery[name]['embs'] = self.face_gallery[name]['embs'][-MAX_EMBS_PER_PERSON:]
        
        self.recompute_stats(name)
        self.save_gallery()

    def recompute_stats(self, name):
        embs = np.stack(self.face_gallery[name]['embs'], axis=0)
        centroid = np.mean(embs, axis=0)
        X = embs - centroid[None, :]
        try:
            U_s, S_s, Vt_s = np.linalg.svd(X, full_matrices=False)
        except:
            Vt_s = np.eye(X.shape[1])[None, :]
            S_s = np.array([1.0])
            
        var_explained = (S_s ** 2)
        total = np.sum(var_explained) + 1e-12
        cum = np.cumsum(var_explained) / total
        k = int(np.searchsorted(cum, SVD_ENERGY, side='right') + 1)
        k = min(k, Vt_s.shape[0], MAX_K)
        
        self.face_gallery[name]['centroid'] = centroid
        self.face_gallery[name]['basis'] = Vt_s[:k, :].T
        self.face_gallery[name]['k'] = k

    def match_embedding(self, emb):
        """
        Two-stage matcher:
          Stage 1 — Combined cosine score (centroid + top-K individual embeddings).
                    If best score >= COSINE_THRESH → accept immediately.
          Stage 2 — SVD residual fallback for borderline cases.
        The top-K individual cosines handle intra-person variation better than
        the centroid alone (which blurs distinct expression/lighting states).
        """
        if emb is None or not self.face_gallery:
            return None, None

        emb_norm = emb / (np.linalg.norm(emb) + 1e-12)
        best_name  = None
        best_score = -1.0

        # --- Stage 1: combined cosine ---
        for name, info in self.face_gallery.items():
            if 'centroid' not in info:
                continue
            embs = info.get('embs', [])
            if not embs:
                continue

            # Cosine vs centroid
            centroid     = info['centroid']
            cos_centroid = float(np.dot(emb_norm,
                                        centroid / (np.linalg.norm(centroid) + 1e-12)))

            # Top-K individual cosines
            sims = sorted(
                [float(np.dot(emb_norm, e / (np.linalg.norm(e) + 1e-12))) for e in embs],
                reverse=True
            )
            k        = min(EMBED_TOP_K_MATCH, len(sims))
            cos_topk = float(np.mean(sims[:k]))

            # Blended score: centroid gives stability, top-K captures best known state
            score = 0.5 * cos_centroid + 0.5 * cos_topk

            if score > best_score:
                best_score = score
                best_name  = name

        if best_score >= COSINE_THRESH:
            return best_name, {'score': best_score}

        # --- Stage 2: SVD residual fallback ---
        best_svd_score = -1.0
        best_svd_name  = None

        for name, info in self.face_gallery.items():
            if 'centroid' not in info or 'basis' not in info:
                continue
            centroid = info['centroid']
            basis    = info['basis']

            x  = emb - centroid
            nx = np.linalg.norm(x)
            if nx < 1e-12:
                continue

            proj  = basis @ (basis.T @ x)
            resid = x - proj
            ratio = float(np.linalg.norm(resid) / (nx + 1e-12))
            score = 1.0 - ratio

            if score > best_svd_score:
                best_svd_score = score
                best_svd_name  = name

        if best_svd_name and (1.0 - best_svd_score) <= RESIDUAL_THRESH:
            return best_svd_name, {'score': best_svd_score}

        return None, None

    # ---------------------------------------------------------
    # DETECTION & CROP LOGIC
    # ---------------------------------------------------------
    def detect_faces(self, frame):
        """Runs ONNX face detection. frame is BGR uint8."""
        try:
            h, w = frame.shape[:2]
            inp, scale, pad_x, pad_y = _preprocess(frame, IMGSZ)
            output = self.session.run(None, {self.input_name: inp})
            boxes, _ = _decode_output(
                output, h, w, scale, pad_x, pad_y,
                conf_thresh=CONF, iou_thresh=NMS_IOU_THRESH, imgsz=IMGSZ
            )
            return [tuple(b) for b in boxes]
        except Exception as e:
            print(f"ONNX Detection Error: {e}")
            return []

    def expand_bbox(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        H, W = frame.shape[:2]
        
        # 1. Smart Expand (Edges/Color)
        nx1, ny1, nx2, ny2 = expand_to_call_window_v3(
            frame, x1, y1, x2, y2,
            try_edge=True,
            canny_thresh1=50,
            canny_thresh2=150,
            min_area_ratio=0.02,
            max_expand=10000,
            tol_color=100,
            required_ratio=0.7
        )

        # 2. Safety limits (Clamping)
        nx1 = max(0, nx1)
        ny1 = max(0, ny1)
        nx2 = min(W-1, nx2)
        ny2 = min(H-1, ny2)

        # 3. Fallback: if rect is too small (e.g. failed detection), fallback to simple expand
        if (nx2 - nx1) < 20 or (ny2 - ny1) < 20:
            # simple fallback: expand 1.5x
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            w, h = (x2 - x1), (y2 - y1)
            new_w, new_h = int(w * 1.5), int(h * 1.5)
            nx1 = max(0, cx - new_w // 2)
            nx2 = min(W - 1, cx + new_w // 2)
            ny1 = max(0, cy - new_h // 2)
            ny2 = min(H - 1, cy + new_h // 2)

        return nx1, ny1, nx2, ny2

    def smooth_bbox(self, person_id, bbox, alpha=BBOX_ALPHA):
        """
        Applies EMA to the bounding box per person.
        """
        b = np.array(bbox, dtype=np.float32)

        if person_id not in self.bbox_state:
            self.bbox_state[person_id] = b
            return bbox  # first frame: no smoothing

        prev = self.bbox_state[person_id]
        
        # Handle case where state format might be different (from previous fancy version)
        if isinstance(prev, dict): 
            # Reset state if it was the complex dict format
            self.bbox_state[person_id] = b
            return bbox

        smoothed = alpha * b + (1.0 - alpha) * prev
        self.bbox_state[person_id] = smoothed

        return tuple(smoothed.astype(int))

    def process_frame(self, frame, debug=False):
        boxes = self.detect_faces(frame)
        detections = []  # (display_crop, pid, name)

        for (x1, y1, x2, y2) in boxes:
            # --- Identity matching: always on the face crop (YOLO bbox) ---
            # Using the raw face ensures the descriptor captures facial features,
            # not background/clothing which dominate the expanded tile.
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            emb = self.compute_embedding(face_crop)
            match_name, _ = self.match_embedding(emb)

            pid = -1
            name = "Unknown"

            if match_name:
                name = match_name
                if name not in self.name_list:
                    self.name_list.append(name)
                    self.name_list.sort()
                pid = self.name_list.index(name) + 1

            # --- Display: use the expanded tile bbox ---
            nx1, ny1, nx2, ny2 = self.expand_bbox(frame, (x1, y1, x2, y2))
            nx1, ny1, nx2, ny2 = self.smooth_bbox(pid, (nx1, ny1, nx2, ny2))

            if nx2 <= nx1 or ny2 <= ny1:
                continue

            final_crop = frame[ny1:ny2, nx1:nx2].copy()
            if final_crop.size == 0:
                continue

            detections.append((final_crop, pid, name))

            if debug:
                cv2.rectangle(frame, (nx1, ny1), (nx2, ny2), (0, 255, 0), 2)

        return detections

    def initialize_targets(self, frame):
        """
        Detects faces in the frame and asks user to label them via console input.
        Delegates to :class:`utils.gallery_builder.GalleryBuilder`.
        """
        GalleryBuilder(self).initialize_targets(frame)

    # ----------------------------------------------------------
    # MODE A: Load gallery from a folder of images
    # ----------------------------------------------------------
    def load_gallery_from_folder(self, folder_path):
        """
        Registers people from a folder of images.
        Delegates to :class:`utils.gallery_builder.GalleryBuilder`.

        Accepted layouts::

            <folder>/PersonName/img1.jpg   (subfolder per person)
            <folder>/Lucas.jpg             (flat — filename = person name)
        """
        GalleryBuilder(self).load_gallery_from_folder(folder_path)

    # ----------------------------------------------------------
    # MODE B: Multi-frame live enrollment
    # ----------------------------------------------------------
    def enroll_live_multiframe(self, cap, n_frames=30):
        """
        Interactive live enrollment from any video source.
        Controls: R=record, N=name, Q=done.
        Delegates to :class:`utils.gallery_builder.GalleryBuilder`.
        """
        GalleryBuilder(self).enroll_live_multiframe(cap, n_frames=n_frames)

    def create_mosaic(self, detections, max_people=9, cols=3, tile_size=(400, 440), bg_color=(25, 25, 25), text_panel_height=240):

        w_tile, h_tile = tile_size
        rows = (max_people + cols - 1) // cols
        mosaic = np.full((rows * h_tile, cols * w_tile, 3), bg_color, dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        color_text = (255, 255, 255)
        color_panel = (45, 45, 45)
        
        for (crop, pid, name, left_st, right_st, mouth_st, focused, state, yawn, hand_gest) in detections:
            if pid <= 0 or pid > max_people: continue
            idx = pid - 1
            r, c = divmod(idx, cols)
            
            y1, y2 = r * h_tile, (r + 1) * h_tile
            x1, x2 = c * w_tile, (c + 1) * w_tile
            
            # Define image and panel zone
            face_h = h_tile - text_panel_height
            crop_resized = cv2.resize(crop, (w_tile, face_h))

            # Copy face
            mosaic[y1:y1 + face_h, x1:x2] = crop_resized

            # Draw lower panel
            y_panel = y1 + face_h
            mosaic[y_panel:y2, x1:x2] = color_panel

            # Info text
            text_y = y_panel + 22
            cv2.putText(mosaic, f"ID {pid}: {name}", (x1 + 8, text_y), font, scale, color_text, 1)
            cv2.putText(mosaic, f"Left Eye: {left_st}", (x1 + 8, text_y + 20), font, scale, color_text, 1)
            cv2.putText(mosaic, f"Right Eye: {right_st}", (x1 + 8, text_y + 40), font, scale, color_text, 1)
            cv2.putText(mosaic, f"Mouth: {mouth_st}", (x1 + 8, text_y + 60), font, scale, color_text, 1)
            cv2.putText(mosaic, f"Focused: {focused}", (x1 + 8, text_y + 80), font, scale, color_text, 1)
            cv2.putText(mosaic, f"State: {state}", (x1 + 8, text_y + 100), font, scale, color_text, 1)
            cv2.putText(mosaic, f"Yawn: {yawn}", (x1 + 8, text_y + 120), font, scale, color_text, 1)

            cv2.putText(mosaic, f"Hands: {hand_gest}", (x1 + 160, text_y + 20), font, scale, color_text, 1)
            
        return mosaic

# ==============================================================
# UTILS (Moved from main)
# ==============================================================
def detect_tile_by_edges(frame, face_bbox, canny_thresh1=50, canny_thresh2=150, min_area_ratio=0.02):
    """
    Detects a rectangular tile (like a video call window) surrounding the face using edge detection (Canny).
    """
    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 1. Blur + Canny
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_thresh1, canny_thresh2)
    
    # 2. Morphological closing to connect lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.dilate(edges, kernel, iterations=1)
    # edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # 3. Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    fx1, fy1, fx2, fy2 = face_bbox
    fcx = (fx1 + fx2) // 2
    fcy = (fy1 + fy2) // 2
    face_area = (fx2 - fx1) * (fy2 - fy1)
    
    min_area = min_area_ratio * (W * H)
    
    best_rect = None
    best_score = -1.0
    
    for cnt in contours:
        # Approximate to polygon
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        
        x, y, w, h = cv2.boundingRect(approx)
        area = w * h
        
        if area < min_area:
            continue
        
        # --- BBOX FILTER (1): overlap with face ---
        ix1 = max(x, fx1)
        iy1 = max(y, fy1)
        ix2 = min(x + w, fx2)
        iy2 = min(y + h, fy2)
        
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter_area = iw * ih
        
        iou_face = inter_area / face_area
        # Face must be substantially inside this tile
        if iou_face < 0.15: 
            continue
            
        # --- BBOX FILTER (2): face center inside ---
        if not (x <= fcx <= x + w and y <= fcy <= y + h):
            continue
            
        # scoring
        score = area / (W * H)
        if len(approx) == 4:
            score += 0.5
            
        if score > best_score:
            best_score = score
            best_rect = (x, y, x + w, y + h)
            
    return best_rect

def expand_by_sustained_change(frame, x1, y1, x2, y2,
                               max_expand=600,
                               tol_color=30,
                               required_ratio=0.7,
                               step=1):
    """
    Expands from the original bbox until a sustained change is found (not just a pixel).
    required_ratio = fraction of pixels in the line that must differ from the background.
    """
    H, W = frame.shape[:2]

    # sample background bands further from face to estimate local background color
    def sample_background_bands():
        bands = []
        # above outside face (furthest)
        a_y1 = max(0, y1 - 40)
        a_y2 = max(0, y1 - 10)
        if a_y2 > a_y1:
            bands.append(frame[a_y1:a_y2, x1:x2].reshape(-1,3))
        # below outside face
        b_y1 = min(H, y2 + 10)
        b_y2 = min(H, y2 + 40)
        if b_y2 > b_y1:
            bands.append(frame[b_y1:b_y2, x1:x2].reshape(-1,3))
        # left
        l_x1 = max(0, x1 - 40)
        l_x2 = max(0, x1 - 10)
        if l_x2 > l_x1:
            bands.append(frame[y1:y2, l_x1:l_x2].reshape(-1,3))
        # right
        r_x1 = min(W, x2 + 10)
        r_x2 = min(W, x2 + 40)
        if r_x2 > r_x1:
            bands.append(frame[y1:y2, r_x1:r_x2].reshape(-1,3))

        if len(bands) == 0:
            return np.median(frame[y1:y2, x1:x2].reshape(-1,3), axis=0)
        else:
            return np.median(np.concatenate(bands), axis=0)

    base_color = sample_background_bands()

    # helpers to check a line (vertical or horizontal) for sustained change
    def line_has_sustained_change_vertical(xx, y_start, y_end):
        col = frame[y_start:y_end, xx].reshape(-1,3)
        if col.size == 0:
            return False
        diffs = np.linalg.norm(col - base_color, axis=1)
        return (np.sum(diffs > tol_color) / len(diffs)) >= required_ratio

    def line_has_sustained_change_horizontal(yy, x_start, x_end):
        row = frame[yy, x_start:x_end].reshape(-1,3)
        if row.size == 0:
            return False
        diffs = np.linalg.norm(row - base_color, axis=1)
        return (np.sum(diffs > tol_color) / len(diffs)) >= required_ratio

    # expand LEFT
    L = x1
    for xx in range(x1, max(0, x1 - max_expand), -step):
        # check vertical segment around face center
        seg_half = max(10, (y2 - y1) // 2)
        y_s = max(0, (y1 + y2)//2 - seg_half)
        y_e = min(H-1, (y1 + y2)//2 + seg_half)
        if line_has_sustained_change_vertical(max(0, xx), y_s, y_e):
            L = xx
            break
        L = xx

    # expand RIGHT
    R = x2
    for xx in range(x2, min(W-1, x2 + max_expand), step):
        seg_half = max(10, (y2 - y1)//2)
        y_s = max(0, (y1 + y2)//2 - seg_half)
        y_e = min(H-1, (y1 + y2)//2 + seg_half)
        if line_has_sustained_change_vertical(min(W-1, xx), y_s, y_e):
            R = xx
            break
        R = xx

    # expand UP
    U = y1
    for yy in range(y1, max(0, y1 - max_expand), -step):
        seg_half = max(10, (x2 - x1)//2)
        x_s = max(0, (x1 + x2)//2 - seg_half)
        x_e = min(W-1, (x1 + x2)//2 + seg_half)
        if line_has_sustained_change_horizontal(max(0, yy), x_s, x_e):
            U = yy
            break
        U = yy

    # expand DOWN
    D = y2
    for yy in range(y2, min(H-1, y2 + max_expand), step):
        seg_half = max(10, (x2 - x1)//2)
        x_s = max(0, (x1 + x2)//2 - seg_half)
        x_e = min(W-1, (x1 + x2)//2 + seg_half)
        if line_has_sustained_change_horizontal(min(H-1, yy), x_s, x_e):
            D = yy
            break
        D = yy

    # ensure limits
    L = max(0, L)
    U = max(0, U)
    R = min(W - 1, R)
    D = min(H - 1, D)

    return L, U, R, D

def expand_to_call_window_v3(frame, x1, y1, x2, y2,
                             try_edge=True,
                             canny_thresh1=50, canny_thresh2=150,
                             min_area_ratio=0.02,
                             # fallback params
                             max_expand=600,
                             tol_color=30,
                             required_ratio=0.7):
    """
    Returns (L, U, R, D) corresponding to the detected tile.
    1) tries to detect tile by contours (more robust)
    2) if fails, uses expansion by sustained change
    """
    H, W = frame.shape[:2]

    if try_edge:
        rect = detect_tile_by_edges(frame, (x1, y1, x2, y2),
                                    canny_thresh1=canny_thresh1,
                                    canny_thresh2=canny_thresh2,
                                    min_area_ratio=min_area_ratio)
        if rect is not None:
            # expand 1-2 px to avoid cutting fine edges
            rx1, ry1, rx2, ry2 = rect
            rx1 = max(0, rx1 - 2)
            ry1 = max(0, ry1 - 2)
            rx2 = min(W-1, rx2 + 2)
            ry2 = min(H-1, ry2 + 2)
            return rx1, ry1, rx2, ry2

    # fallback
    return expand_by_sustained_change(frame, x1, y1, x2, y2,
                                      max_expand=max_expand,
                                      tol_color=tol_color,
                                      required_ratio=required_ratio)

