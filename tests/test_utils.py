import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest


def make_dummy_image(h=480, w=640):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


class TestImageUtils:
    def test_cv2_to_pil_roundtrip(self):
        from utils.image_utils import cv2_to_pil, pil_to_cv2
        img = make_dummy_image()
        pil = cv2_to_pil(img)
        back = pil_to_cv2(pil)
        assert back.shape == img.shape

    def test_resize_with_aspect(self):
        from utils.image_utils import resize_with_aspect
        img = make_dummy_image(1080, 1920)
        resized = resize_with_aspect(img, max_width=1280, max_height=720)
        assert resized.shape[1] <= 1280
        assert resized.shape[0] <= 720

    def test_cv2_base64_roundtrip(self):
        from utils.image_utils import cv2_to_base64, base64_to_cv2
        img = make_dummy_image()
        b64 = cv2_to_base64(img)
        recovered = base64_to_cv2(b64)
        assert recovered.shape == img.shape


class TestHelpers:
    def test_clamp(self):
        from utils.helpers import clamp
        assert clamp(1.5, 0.0, 1.0) == 1.0
        assert clamp(-0.5, 0.0, 1.0) == 0.0
        assert clamp(0.5, 0.0, 1.0) == 0.5

    def test_format_confidence(self):
        from utils.helpers import format_confidence
        assert format_confidence(0.853) == "85.3%"

    def test_safe_divide(self):
        from utils.helpers import safe_divide
        assert safe_divide(10, 2) == 5.0
        assert safe_divide(10, 0) == 0.0

    def test_color_palette(self):
        from utils.helpers import color_palette
        palette = color_palette(10)
        assert len(palette) == 10
        for color in palette:
            assert len(color) == 3


class TestTracker:
    def test_tracker_assigns_ids(self):
        from detection.tracking.tracker import SimpleTracker
        tracker = SimpleTracker()
        dets = [((0, 0, 50, 50), "person"), ((100, 100, 200, 200), "car")]
        tracks = tracker.update(dets)
        assert len(tracks) == 2
        ids = {t.track_id for t in tracks}
        assert len(ids) == 2

    def test_tracker_consistency(self):
        from detection.tracking.tracker import SimpleTracker
        tracker = SimpleTracker()
        dets1 = [((0, 0, 50, 50), "person")]
        tracks1 = tracker.update(dets1)
        dets2 = [((2, 2, 52, 52), "person")]
        tracks2 = tracker.update(dets2)
        assert tracks1[0].track_id == tracks2[0].track_id

    def test_tracker_removes_missed(self):
        from detection.tracking.tracker import SimpleTracker
        tracker = SimpleTracker(max_missed=2)
        tracker.update([((0, 0, 50, 50), "person")])
        for _ in range(3):
            tracker.update([])
        assert len(tracker._tracks) == 0
