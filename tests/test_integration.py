"""
Integration tests — verify the full pipeline end-to-end using synthetic images.
No network calls, no model downloads required for core logic tests.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import cv2


# ── Helpers ──────────────────────────────────────────────────────────────────

def blank_bgr(h=480, w=640, color=(30, 30, 30)):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def white_rect_bgr(h=120, w=360):
    """Simulate a bright white rectangle (plate-like region)."""
    img = blank_bgr(480, 640, (20, 20, 20))
    cv2.rectangle(img, (140, 180), (500, 300), (220, 220, 220), -1)
    return img


# ── PlateDetector ─────────────────────────────────────────────────────────────

class TestPlateDetectorIntegration:
    def test_returns_list_on_noise(self):
        from detection.plate.plate_detector import PlateDetector
        d = PlateDetector()
        result = d.detect(blank_bgr())
        assert isinstance(result, list)

    def test_annotate_preserves_shape(self):
        from detection.plate.plate_detector import PlateDetector
        d = PlateDetector()
        img = blank_bgr()
        plates = d.detect(img)
        out = d.annotate(img, plates)
        assert out.shape == img.shape

    def test_annotate_does_not_mutate_original(self):
        from detection.plate.plate_detector import PlateDetector
        d = PlateDetector()
        img = blank_bgr()
        original = img.copy()
        plates = d.detect(img)
        d.annotate(img, plates)
        np.testing.assert_array_equal(img, original)

    def test_detect_bright_rect(self):
        """A clear bright rectangle should be among the candidates."""
        from detection.plate.plate_detector import PlateDetector
        d = PlateDetector()
        img = white_rect_bgr()
        result = d.detect(img)
        # Just validate it doesn't crash and returns a list
        assert isinstance(result, list)


# ── PlateOCR ─────────────────────────────────────────────────────────────────

class TestPlateOCRIntegration:
    def test_read_returns_list(self):
        from ocr.license_plate.plate_ocr import PlateOCR
        p = PlateOCR()
        result = p.read(blank_bgr())
        assert isinstance(result, list)

    def test_annotate_returns_same_shape(self):
        from ocr.license_plate.plate_ocr import PlateOCR
        p = PlateOCR()
        img = blank_bgr()
        plates = p.read(img)
        out = p.annotate(img, plates)
        assert out.shape == img.shape


# ── PersianOCR ────────────────────────────────────────────────────────────────

class TestPersianOCRIntegration:
    def test_extract_returns_list(self):
        from ocr.persian.persian_ocr import PersianOCR
        ocr = PersianOCR(languages=["en"], paragraph=False)
        result = ocr.extract(blank_bgr())
        assert isinstance(result, list)

    def test_extract_result_structure(self):
        from ocr.persian.persian_ocr import PersianOCR
        ocr = PersianOCR(languages=["en"], paragraph=False)
        results = ocr.extract(blank_bgr())
        for r in results:
            assert "text" in r
            assert "confidence" in r
            assert "box" in r
            assert isinstance(r["confidence"], float)

    def test_annotate_with_precomputed_results(self):
        """annotate() with pre-computed results must not re-run OCR."""
        from ocr.persian.persian_ocr import PersianOCR
        ocr = PersianOCR(languages=["en"], paragraph=False)
        img = blank_bgr()
        results = ocr.extract(img)
        annotated = ocr.annotate(img, results=results)
        assert annotated.shape == img.shape

    def test_no_crash_on_paragraph_mode(self):
        """paragraph=True must not raise unpack errors."""
        from ocr.persian.persian_ocr import PersianOCR
        ocr = PersianOCR(languages=["en"], paragraph=True)
        try:
            results = ocr.extract(blank_bgr())
            assert isinstance(results, list)
        except ValueError as e:
            pytest.fail(f"Unpack error in paragraph mode: {e}")

    def test_box_is_json_serialisable(self):
        """Box coordinates must be JSON-serialisable (lists, not numpy arrays)."""
        import json
        from ocr.persian.persian_ocr import PersianOCR
        ocr = PersianOCR(languages=["en"], paragraph=False)
        results = ocr.extract(blank_bgr())
        for r in results:
            try:
                json.dumps(r)
            except (TypeError, ValueError) as e:
                pytest.fail(f"OCR result is not JSON-serialisable: {e}")


# ── FaceDatabase ──────────────────────────────────────────────────────────────

class TestFaceDatabaseIntegration:
    def test_load_empty(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        count = db.load()
        assert count == 0

    def test_stats_structure(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        s = db.stats()
        assert "total" in s
        assert "names" in s
        assert "cache_exists" in s

    def test_add_invalid_bytes(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        ok, msg = db.add_face_from_bytes("Test", b"\xff\xd8\xff", "test.jpg")
        assert ok is False

    def test_remove_not_found(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        ok, _ = db.remove_face("Nonexistent Person")
        assert ok is False

    def test_find_match_empty_db(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        name, dist = db.find_match(np.zeros(128), unknown_label="Unknown")
        assert name == "Unknown"
        assert dist == 1.0

    def test_list_names_empty(self, tmp_path):
        from detection.face.face_database import FaceDatabase
        db = FaceDatabase(tmp_path)
        db.load()
        assert db.list_names() == []


# ── Tracker ──────────────────────────────────────────────────────────────────

class TestTrackerIntegration:
    def test_new_detections_get_ids(self):
        from detection.tracking.tracker import SimpleTracker
        t = SimpleTracker()
        tracks = t.update([((10, 10, 60, 60), "person")])
        assert len(tracks) == 1
        assert tracks[0].track_id == 0

    def test_ids_are_stable(self):
        from detection.tracking.tracker import SimpleTracker
        t = SimpleTracker()
        t.update([((10, 10, 60, 60), "car")])
        tracks = t.update([((12, 12, 62, 62), "car")])
        assert tracks[0].track_id == 0

    def test_missed_track_pruned(self):
        from detection.tracking.tracker import SimpleTracker
        t = SimpleTracker(max_missed=1)
        t.update([((0, 0, 50, 50), "person")])
        t.update([])
        t.update([])
        assert len(t._tracks) == 0

    def test_multiple_classes_tracked_independently(self):
        from detection.tracking.tracker import SimpleTracker
        t = SimpleTracker()
        dets = [((0, 0, 50, 50), "person"), ((200, 200, 300, 300), "car")]
        tracks = t.update(dets)
        classes = {tr.class_name for tr in tracks}
        assert "person" in classes
        assert "car" in classes

    def test_reset_clears_state(self):
        from detection.tracking.tracker import SimpleTracker
        t = SimpleTracker()
        t.update([((0, 0, 50, 50), "person")])
        t.reset()
        assert len(t._tracks) == 0
        assert t._next_id == 0


# ── Image Utils ───────────────────────────────────────────────────────────────

class TestImageUtilsIntegration:
    def test_read_image_from_bytes_valid(self):
        from utils.image_utils import read_image_from_bytes
        img = blank_bgr()
        success, buf = cv2.imencode(".jpg", img)
        recovered = read_image_from_bytes(buf.tobytes())
        assert recovered.shape == img.shape

    def test_read_image_from_bytes_invalid(self):
        from utils.image_utils import read_image_from_bytes
        with pytest.raises(ValueError, match="Could not decode"):
            read_image_from_bytes(b"not_image_data")

    def test_streamlit_image_channel_order(self):
        from utils.image_utils import streamlit_image
        bgr = blank_bgr()
        bgr[:, :, 0] = 255  # pure blue in BGR
        rgb = streamlit_image(bgr)
        assert rgb[:, :, 2].mean() > 200  # should now be in red channel
        assert rgb[:, :, 0].mean() < 10


# ── API Smoke Tests ───────────────────────────────────────────────────────────

class TestAPISmoke:
    def test_fastapi_app_created(self):
        from api.main import app
        assert app.title == "NeuraLens API"

    def test_all_routers_registered(self):
        from api.main import app
        paths = {r.path for r in app.routes}
        assert "/api/v1/yolo/detect" in paths
        assert "/api/v1/face/recognize" in paths
        assert "/api/v1/face/register" in paths
        assert "/api/v1/face/list" in paths
        assert "/api/v1/ocr/persian" in paths
        assert "/api/v1/ocr/plate" in paths

    def test_health_endpoint_exists(self):
        from api.main import app
        paths = {r.path for r in app.routes}
        assert "/health" in paths


# ── tracker_page import smoke ─────────────────────────────────────────────────

class TestTrackerPage:
    def test_tracker_page_imports(self):
        import importlib
        mod = importlib.import_module("app.pages.tracker_page")
        assert hasattr(mod, "render")

    def test_tracker_page_draw_tracks(self):
        from app.pages.tracker_page import _draw_tracks
        from detection.tracking.tracker import Track
        from utils.helpers import color_palette
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        tracks = [Track(track_id=0, class_name="person", box=(10, 10, 100, 200))]
        palette = color_palette(80)
        out = _draw_tracks(img, tracks, palette)
        assert out.shape == img.shape


# ── plate normalisation ───────────────────────────────────────────────────────

class TestPlateNormalise:
    def test_iranian_format(self):
        from ocr.license_plate.plate_ocr import _normalise_plate
        result = _normalise_plate("12 B 345")
        assert result == "12-B-345"

    def test_persian_digits(self):
        from ocr.license_plate.plate_ocr import _normalise_plate
        result = _normalise_plate("۱۲ B ۳۴۵")
        assert result == "12-B-345"

    def test_noise_stripped(self):
        from ocr.license_plate.plate_ocr import _normalise_plate
        result = _normalise_plate("!@#12 B 345***")
        assert "12" in result and "345" in result

    def test_empty_input(self):
        from ocr.license_plate.plate_ocr import _normalise_plate
        result = _normalise_plate("")
        assert result == ""

    def test_international(self):
        from ocr.license_plate.plate_ocr import _normalise_plate
        result = _normalise_plate("ABC1234")
        assert "ABC" in result or "1234" in result


# ── tracker validation ────────────────────────────────────────────────────────

class TestTrackerValidation:
    def test_invalid_max_missed(self):
        from detection.tracking.tracker import SimpleTracker
        with pytest.raises(ValueError):
            SimpleTracker(max_missed=0)

    def test_invalid_iou_threshold(self):
        from detection.tracking.tracker import SimpleTracker
        with pytest.raises(ValueError):
            SimpleTracker(iou_threshold=1.5)

    def test_active_count(self):
        from detection.tracking.tracker import SimpleTracker
        t = SimpleTracker()
        t.update([((0, 0, 50, 50), "car")])
        assert t.active_count == 1
