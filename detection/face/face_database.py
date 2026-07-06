import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)

_DB_CACHE_FILE = "face_db.pkl"


class FaceDatabase:
    """
    Auto-managed face database.
    - Saves encodings + names to a pickle cache alongside the faces folder.
    - Supports add/remove operations from the UI without manual file management.
    """

    def __init__(self, faces_dir):
        self.faces_dir = Path(faces_dir)
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path = self.faces_dir / _DB_CACHE_FILE
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []

    # ── Persistence ──────────────────────────────────────────

    def _save_cache(self):
        with open(self._cache_path, "wb") as f:
            pickle.dump({"names": self.known_names, "encodings": self.known_encodings}, f)
        log.info(f"Face DB cache saved ({len(self.known_names)} entries).")

    def _load_cache(self) -> bool:
        if not self._cache_path.exists():
            return False
        try:
            with open(self._cache_path, "rb") as f:
                data = pickle.load(f)
            self.known_names = data["names"]
            self.known_encodings = data["encodings"]
            log.info(f"Face DB loaded from cache: {len(self.known_names)} faces.")
            return True
        except Exception as e:
            log.warning(f"Cache corrupt, rebuilding: {e}")
            return False

    # ── Load ─────────────────────────────────────────────────

    def load(self) -> int:
        """Load from cache if available, otherwise rebuild from image files."""
        if self._load_cache():
            return len(self.known_names)
        return self._rebuild_from_images()

    def _rebuild_from_images(self) -> int:
        import face_recognition
        self.known_encodings.clear()
        self.known_names.clear()
        supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        loaded = 0
        for img_path in sorted(self.faces_dir.iterdir()):
            if img_path.suffix.lower() not in supported:
                continue
            try:
                image = face_recognition.load_image_file(str(img_path))
                encs = face_recognition.face_encodings(image)
                if encs:
                    self.known_encodings.append(encs[0])
                    self.known_names.append(img_path.stem.replace("_", " ").title())
                    loaded += 1
                else:
                    log.warning(f"No face detected in: {img_path.name}")
            except Exception as e:
                log.error(f"Error processing {img_path.name}: {e}")

        # Only persist cache if we actually loaded something
        if loaded > 0:
            self._save_cache()
        log.info(f"Rebuilt DB from images: {loaded} faces.")
        return loaded

    # ── Add ──────────────────────────────────────────────────

    def add_face_from_bytes(self, name: str, image_bytes: bytes, filename: str) -> Tuple[bool, str]:
        """Encode a face from raw image bytes and add it to the DB."""
        import face_recognition
        import cv2
        arr = np.frombuffer(image_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return False, "Could not decode image."
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb)
        if not encs:
            return False, "No face detected in the uploaded image. Use a clear frontal photo."
        if len(encs) > 1:
            return False, f"{len(encs)} faces detected — please upload a photo with exactly one face."

        safe_name = name.strip().lower().replace(" ", "_")
        ext = Path(filename).suffix or ".jpg"
        dest = self.faces_dir / f"{safe_name}{ext}"
        with open(dest, "wb") as f:
            f.write(image_bytes)

        display_name = name.strip().title()
        self.known_encodings.append(encs[0])
        self.known_names.append(display_name)
        self._save_cache()
        log.info(f"Added face: {display_name}")
        return True, f"✅ '{display_name}' added successfully."

    # ── Remove ───────────────────────────────────────────────

    def remove_face(self, name: str) -> Tuple[bool, str]:
        """Remove a person from DB by display name."""
        display_name = name.strip().title()
        if display_name not in self.known_names:
            return False, f"'{display_name}' not found in database."
        idx = self.known_names.index(display_name)
        self.known_names.pop(idx)
        self.known_encodings.pop(idx)

        safe_name = display_name.lower().replace(" ", "_")
        for f in self.faces_dir.iterdir():
            if f.stem.lower() == safe_name:
                f.unlink(missing_ok=True)
                log.info(f"Deleted face image: {f.name}")

        self._save_cache()
        log.info(f"Removed face: {display_name}")
        return True, f"🗑️ '{display_name}' removed from database."

    # ── Query ─────────────────────────────────────────────────

    def is_empty(self) -> bool:
        return len(self.known_encodings) == 0

    def list_names(self) -> List[str]:
        return list(self.known_names)

    def find_match(
        self, encoding: np.ndarray, tolerance: float = 0.5, unknown_label: str = "Unknown"
    ) -> Tuple[str, float]:
        """Returns (name, distance). Distance 0=identical, 1=totally different."""
        import face_recognition
        if self.is_empty():
            return unknown_label, 1.0
        distances = face_recognition.face_distance(self.known_encodings, encoding)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])
        if best_dist <= tolerance:
            return self.known_names[best_idx], best_dist
        return unknown_label, best_dist

    def stats(self) -> dict:
        return {
            "total": len(self.known_names),
            "names": self.known_names,
            "cache_exists": self._cache_path.exists(),
        }
