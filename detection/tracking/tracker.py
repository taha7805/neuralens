"""
tracker.py — IoU-based centroid object tracker
==============================================
Assigns consistent integer IDs to detected objects across frames.
Uses Intersection-over-Union (IoU) matching — no external dependencies.

Design notes:
  - Each SimpleTracker instance is stateful; create one per stream/session.
  - Thread-unsafe by design (each VideoProcessorBase instance owns its own tracker).
  - O(D×T) per frame where D = detections, T = active tracks.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from utils.logger import get_logger

log = get_logger(__name__)

Box = Tuple[int, int, int, int]   # x1, y1, x2, y2


@dataclass
class Track:
    track_id: int
    class_name: str
    box: Box
    age: int = 0       # frames since creation
    missed: int = 0    # consecutive frames without a matching detection


class SimpleTracker:
    """
    Lightweight IoU-based centroid tracker.

    Args:
        max_missed:     Remove a track after this many consecutive missed frames.
        iou_threshold:  Minimum IoU to match a detection to an existing track.
    """

    def __init__(self, max_missed: int = 10, iou_threshold: float = 0.30) -> None:
        if max_missed < 1:
            raise ValueError("max_missed must be >= 1")
        if not (0 < iou_threshold < 1):
            raise ValueError("iou_threshold must be in (0, 1)")

        self.max_missed = max_missed
        self.iou_threshold = iou_threshold
        self._next_id: int = 0
        self._tracks: Dict[int, Track] = {}

    # ── Public API ────────────────────────────────────────────

    def update(self, detections: List[Tuple[Box, str]]) -> List[Track]:
        """
        Match detections to existing tracks and return all active tracks.

        Args:
            detections: List of ((x1,y1,x2,y2), class_name) tuples.

        Returns:
            List of all currently active Track objects (matched + unmatched).
        """
        matched_ids: set = set()

        for box, cls_name in detections:
            best_id, best_iou = None, self.iou_threshold

            for tid, track in self._tracks.items():
                if track.class_name != cls_name:
                    continue
                iou = self._iou(track.box, box)
                if iou > best_iou:
                    best_iou, best_id = iou, tid

            if best_id is not None:
                t = self._tracks[best_id]
                t.box = box
                t.age += 1
                t.missed = 0
                matched_ids.add(best_id)
            else:
                new_id = self._next_id
                self._next_id += 1
                self._tracks[new_id] = Track(
                    track_id=new_id, class_name=cls_name, box=box
                )
                matched_ids.add(new_id)

        # Prune stale tracks
        stale = [
            tid for tid, t in self._tracks.items()
            if tid not in matched_ids
        ]
        for tid in stale:
            self._tracks[tid].missed += 1
            if self._tracks[tid].missed > self.max_missed:
                del self._tracks[tid]
                log.debug(f"Track {tid} pruned (missed > {self.max_missed})")

        return list(self._tracks.values())

    def reset(self) -> None:
        """Clear all tracks and reset ID counter."""
        self._tracks.clear()
        self._next_id = 0

    @property
    def active_count(self) -> int:
        return len(self._tracks)

    # ── Internal ──────────────────────────────────────────────

    @staticmethod
    def _iou(a: Box, b: Box) -> float:
        """Compute Intersection-over-Union of two axis-aligned boxes."""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter
        return inter / max(union, 1e-6)
