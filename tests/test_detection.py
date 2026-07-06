import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest


def dummy_bgr(h=480, w=640):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


class TestPlateDetector:
    def test_detect_returns_list(self):
        from detection.plate.plate_detector import PlateDetector
        detector = PlateDetector()
        result = detector.detect(dummy_bgr())
        assert isinstance(result, list)

    def test_annotate_same_shape(self):
        from detection.plate.plate_detector import PlateDetector
        detector = PlateDetector()
        img = dummy_bgr()
        plates = detector.detect(img)
        annotated = detector.annotate(img, plates)
        assert annotated.shape == img.shape


class TestFaceDatabase:
    def test_empty_db_is_empty(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        assert db.is_empty()

    def test_find_match_returns_unknown_when_empty(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        dummy_enc = np.zeros(128)
        name, dist = db.find_match(dummy_enc, unknown_label="Unknown")
        assert name == "Unknown"
        assert dist == 1.0


    def test_add_face_invalid_image(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        success, msg = db.add_face_from_bytes("Test Person", b"not_an_image", "test.jpg")
        assert success is False
        assert "decode" in msg.lower() or "no face" in msg.lower() or "could not" in msg.lower()

    def test_remove_nonexistent_face(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        ok, msg = db.remove_face("Ghost Person")
        assert ok is False


class TestAPIImports:
    """Smoke test — verify all API modules import without error."""

    def test_import_api_main(self):
        from api.main import app
        assert app is not None

    def test_import_yolo_routes(self):
        from api.routes.yolo_routes import router
        assert router is not None

    def test_import_face_routes(self):
        from api.routes.face_routes import router
        assert router is not None

    def test_import_ocr_routes(self):
        from api.routes.ocr_routes import router
        assert router is not None
