"""
gallery_builder.py — Face Gallery Generation Utilities
=======================================================
VideoCall Behavior Analysis Project

This module centralises all Face Gallery creation and enrollment logic.
It is imported by PersonTracking.py (and optionally called directly).

Three gallery modes are supported:
    A. load_gallery_from_folder  — registers people from image folders.
    B. enroll_live_multiframe    — interactive live enrollment from video source.
    C. initialize_targets        — quick single-frame labeling (legacy).

The GalleryBuilder class wraps these operations and works in tandem
with a PersonTracker instance, delegating embedding computation and
storage back to the tracker.
"""

import cv2
import os


# ==============================================================
# GALLERY BUILDER
# ==============================================================

class GalleryBuilder:
    """
    Provides Face Gallery generation utilities for a PersonTracker instance.

    Parameters
    ----------
    tracker : PersonTracker
        An already-constructed PersonTracker. GalleryBuilder uses its
        ``compute_embedding``, ``add_embedding``, ``detect_faces``,
        ``expand_bbox``, and ``save_gallery`` methods so that embedding
        logic stays in a single place.
    """

    def __init__(self, tracker):
        self.tracker = tracker

    # ----------------------------------------------------------
    # MODE A: Load gallery from a folder of images
    # ----------------------------------------------------------
    def load_gallery_from_folder(self, folder_path):
        """
        Registers people from a folder with the following structure::

            <folder>/
                PersonName/
                    img1.jpg
                    img2.png
                    ...

        Also accepts flat folders where image filenames are the person names::

            <folder>/
                Lucas.jpg
                Maria.png

        For each image, ONNX detects faces, extracts embeddings, and
        accumulates them per person — building a robust SVD basis.

        Parameters
        ----------
        folder_path : str
            Path to the root gallery folder.
        """
        folder_path = os.path.abspath(folder_path)
        if not os.path.isdir(folder_path):
            print(f"[!] Folder not found: {folder_path}")
            return

        IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        registered = {}   # name -> count

        entries = os.listdir(folder_path)
        for entry in sorted(entries):
            entry_path = os.path.join(folder_path, entry)

            # --- Subfolder mode: each subfolder = one person ---
            if os.path.isdir(entry_path):
                name = entry
                images = [f for f in os.listdir(entry_path)
                          if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
                for img_file in sorted(images):
                    img_path = os.path.join(entry_path, img_file)
                    self._register_from_image(img_path, name, registered)

            # --- Flat mode: filename (without ext) = person name ---
            elif os.path.splitext(entry)[1].lower() in IMAGE_EXTS:
                name = os.path.splitext(entry)[0]
                self._register_from_image(entry_path, name, registered)

        if registered:
            self.tracker.save_gallery()
            print("\n✓ Gallery loaded from folder:")
            for name, count in registered.items():
                print(f"   {name}: {count} embedding(s)")
        else:
            print("[!] No faces were registered from the folder.")

    def _register_from_image(self, img_path, name, registered):
        """
        Helper: detect face in one image and add its embedding.

        Parameters
        ----------
        img_path : str
            Absolute path to the image file.
        name : str
            Person name to associate with detected faces.
        registered : dict
            Mutable dict ``{name: count}`` updated in-place.
        """
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [!] Could not read: {img_path}")
            return
        boxes = self.tracker.detect_faces(img)
        if not boxes:
            print(f"  [!] No face detected in: {os.path.basename(img_path)}")
            return
        # Use only the first (highest-confidence) detection
        x1, y1, x2, y2 = boxes[0]
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return
        emb = self.tracker.compute_embedding(crop)
        if emb is not None:
            self.tracker.add_embedding(name, emb)
            registered[name] = registered.get(name, 0) + 1
            print(f"  + {name} ← {os.path.basename(img_path)}")

    # ----------------------------------------------------------
    # MODE B: Multi-frame live enrollment
    # ----------------------------------------------------------
    def enroll_live_multiframe(self, cap, n_frames=30):
        """
        Interactive live enrollment from any video source (camera, file, screen).

        Shows a live preview window. Controls:

        * **R** — start recording N frames for the current name
        * **N** — type a new person name in the console
        * **Q** — finish enrollment and return

        Parameters
        ----------
        cap : object
            Video source with a ``.read()`` method compatible with
            ``cv2.VideoCapture`` (camera, file, or ScreenCapture).
        n_frames : int
            Number of consecutive frames to capture per recording session.
            Each detected face crop in those frames contributes one embedding.
        """
        print("\n" + "=" * 50)
        print(" LIVE MULTI-FRAME ENROLLMENT")
        print("=" * 50)
        print(f"  R  → record {n_frames} frames for current person")
        print("  N  → set new person name")
        print("  Q  → finish and start session")
        print("=" * 50)

        current_name = None
        recording = False
        rec_counter = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            display = frame.copy()
            h_f, w_f = display.shape[:2]

            # Live detection overlay
            boxes = self.tracker.detect_faces(frame)
            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 220, 0), 2)

            # Status overlay
            if current_name:
                cv2.putText(display, f"Person: {current_name}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
            else:
                cv2.putText(display, "Press N to set person name", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 255), 2)

            if recording:
                cv2.putText(display, f"RECORDING {rec_counter}/{n_frames}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
                # Capture embeddings this frame (face crop, consistent with process_frame)
                for (x1, y1, x2, y2) in boxes:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    emb = self.tracker.compute_embedding(crop)
                    if emb is not None:
                        self.tracker.add_embedding(current_name, emb)
                rec_counter += 1
                if rec_counter >= n_frames:
                    recording = False
                    rec_counter = 0
                    print(f"  ✓ Recorded {n_frames} frames for '{current_name}'.")
            else:
                cv2.putText(display, "R=Record  N=Name  Q=Done", (10, h_f - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            cv2.imshow("Live Enrollment", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q') or key == 27:
                break
            elif key == ord('n') or key == ord('N'):
                cv2.destroyWindow("Live Enrollment")
                new_name = input("Enter person name: ").strip()
                if new_name:
                    current_name = new_name
                    print(f"  → Name set to '{current_name}'. Press R to record.")
                cv2.imshow("Live Enrollment", display)
            elif key == ord('r') or key == ord('R'):
                if current_name:
                    recording = True
                    rec_counter = 0
                    print(f"  ► Recording {n_frames} frames for '{current_name}'...")
                else:
                    print("  [!] Set a name first (press N).")

        cv2.destroyWindow("Live Enrollment")
        self.tracker.save_gallery()
        print("\n✓ Enrollment complete. Gallery saved.")
        total = sum(len(v.get('embs', [])) for v in self.tracker.face_gallery.values())
        print(f"  Gallery: {len(self.tracker.name_list)} person(s), {total} total embedding(s).")

    # ----------------------------------------------------------
    # MODE C: Quick single-frame labeling
    # ----------------------------------------------------------
    def initialize_targets(self, frame):
        """
        Detects faces in a single frame and asks the user to label them
        via console input (legacy / quick-start method).

        Parameters
        ----------
        frame : np.ndarray
            BGR image from which faces will be detected and labeled.
        """
        H, W = frame.shape[:2]

        # 1. Detect
        raw_boxes = self.tracker.detect_faces(frame)
        if not raw_boxes:
            print("No faces detected in frame.")
            return

        annotated = frame.copy()
        faces_info = []

        # 2. Process Boxes
        for box in raw_boxes:
            try:
                x1, y1, x2, y2 = box
            except Exception:
                continue

            # Face crop (YOLO bbox) → embedding;  expanded bbox → display
            face_crop = frame[y1:y2, x1:x2].copy()
            if face_crop.size == 0:
                continue
            emb = self.tracker.compute_embedding(face_crop)

            nx1, ny1, nx2, ny2 = self.tracker.expand_bbox(frame, (x1, y1, x2, y2))
            nx1 = max(0, nx1)
            ny1 = max(0, ny1)
            nx2 = min(W - 1, nx2)
            ny2 = min(H - 1, ny2)

            if (nx2 - nx1) < 20 or (ny2 - ny1) < 20:
                continue

            display_crop = frame[ny1:ny2, nx1:nx2].copy()

            if emb is not None:
                faces_info.append(((nx1, ny1, nx2, ny2), display_crop, emb))

            cv2.rectangle(annotated, (nx1, ny1), (nx2, ny2), (0, 255, 255), 2)
            cv2.putText(annotated, f"{len(faces_info)}", (nx1 + 10, ny1 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # 3. User Interaction
        cv2.imshow("Detected faces", annotated)
        cv2.waitKey(500)

        print(f"\nDetected {len(faces_info)} faces.")
        print("Assign name to each or leave empty to skip.\n")

        for i, (xyxy, crop, emb) in enumerate(faces_info):
            cv2.imshow(f"Face {i + 1}", crop)
            cv2.waitKey(100)

            name = input(f"Name for face {i + 1}: ").strip()

            if name:
                self.tracker.add_embedding(name, emb)
                print(f" -> Saved '{name}'.")

            cv2.destroyWindow(f"Face {i + 1}")

        self.tracker.save_gallery()
        cv2.destroyWindow("Detected faces")


# ==============================================================
# INTERACTIVE MENU
# ==============================================================

def gallery_setup_menu(tracker, cap):
    """
    Presents an interactive CLI menu so the user can choose how to populate
    the face gallery before the main analysis loop starts.

    Parameters
    ----------
    tracker : PersonTracker
        The active PersonTracker instance.
    cap : object
        Active video source with a ``.read()`` interface.

    Notes
    -----
    The function does **not** modify ``cap`` — all modes share the same
    capture object.
    """
    builder = GalleryBuilder(tracker)

    print("\n" + "=" * 50)
    print(" GALLERY SETUP")
    print("=" * 50)
    if tracker.name_list:
        print(f"  Current gallery: {len(tracker.name_list)} person(s) → {tracker.name_list}")
    else:
        print("  Gallery is empty.")
    print()
    print("  A. Load from image folder")
    print("     (subfolders named after each person, or flat images named PersonName.jpg)")
    print("  B. Live multi-frame enrollment  (R=record, N=name, Q=done)")
    print("  C. Quick single-frame  (label faces in first frame)")
    print("  S. Skip  (use gallery as-is)")
    print()

    # Default gallery folder is next to this file (1_VideoCall_Proyect/Face Gallery/)
    default_gallery_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Face Gallery"
    )

    while True:
        choice = input("Choose [A/B/C/S]: ").strip().upper()

        if choice == 'A':
            folder = input(f"  Folder path [default: {default_gallery_dir}]: ").strip()
            if not folder:
                folder = default_gallery_dir
            builder.load_gallery_from_folder(folder)
            break

        elif choice == 'B':
            builder.enroll_live_multiframe(cap, n_frames=30)
            break

        elif choice == 'C':
            ret, frame_targets = cap.read()
            if not ret:
                print("[!] Could not read frame for enrollment.")
            else:
                builder.initialize_targets(frame_targets)
            break

        elif choice == 'S':
            print("  >> Skipping gallery setup.")
            break

        else:
            print("  [!] Invalid choice.")
