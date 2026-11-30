from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil, isfinite
from typing import Any, Generator

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.track import TRACKER_MAP

TRACKER_TIMEBASE_SECONDS = 0.1

_capture_monotonic_timestamp: ContextVar[float | None] = ContextVar(
    "capture_monotonic_timestamp",
    default=None,
)


@contextmanager
def use_capture_monotonic_timestamp(timestamp: float) -> Generator[None, None, None]:
    if not isfinite(timestamp):
        raise ValueError("Capture timestamp must be finite.")
    token = _capture_monotonic_timestamp.set(timestamp)
    try:
        yield
    finally:
        _capture_monotonic_timestamp.reset(token)


class TimestampedByteTracker(BYTETracker):
    """Apply ByteTrack predictions and lost-track expiry on captured time."""

    def __init__(self, args: Any) -> None:
        super().__init__(args)
        max_track_age_seconds = float(
            getattr(args, "track_buffer_seconds", self.max_frames_lost * TRACKER_TIMEBASE_SECONDS)
        )
        if not isfinite(max_track_age_seconds) or max_track_age_seconds <= 0:
            raise ValueError("track_buffer_seconds must be finite and positive.")
        self.max_track_age_seconds = max_track_age_seconds
        self.max_frames_lost = max(1, ceil(max_track_age_seconds / TRACKER_TIMEBASE_SECONDS))
        self._capture_time_origin: float | None = None
        self._current_capture_timestamp: float | None = None
        self._last_seen_timestamp: dict[int, float] = {}
        self._prediction_steps = 1

    def update(
        self,
        results: Any,
        img: np.ndarray | None = None,
        feats: np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        timestamp = _capture_monotonic_timestamp.get()
        if timestamp is None:
            raise RuntimeError("Timestamped ByteTrack requires a capture timestamp.")

        if self._capture_time_origin is None:
            self._capture_time_origin = timestamp
        elapsed_seconds = max(0.0, timestamp - self._capture_time_origin)
        target_frame_id = max(
            self.frame_id + 1,
            1 + round(elapsed_seconds / TRACKER_TIMEBASE_SECONDS),
        )
        elapsed_frames = target_frame_id - self.frame_id
        self._prediction_steps = min(elapsed_frames, self.max_frames_lost + 1)
        self._current_capture_timestamp = timestamp
        self._expire_tracks_before(timestamp)
        self.frame_id = target_frame_id - 1
        tracked = super().update(results, img, feats, **kwargs)
        for track in self.tracked_stracks:
            if track.frame_id == self.frame_id:
                self._last_seen_timestamp[track.track_id] = timestamp
        return tracked

    def multi_predict(self, tracks: list[Any]) -> None:
        if not tracks:
            return
        for _ in range(self._prediction_steps):
            super().multi_predict(tracks)

    def _remove_stale_lost(self, removed: list[Any]) -> None:
        if self._current_capture_timestamp is None:
            raise RuntimeError("Timestamped ByteTrack has no current capture timestamp.")
        stale_ids = {
            track.track_id
            for track in self.lost_stracks
            if self._is_expired(track.track_id, self._current_capture_timestamp)
        }
        if not stale_ids:
            return

        for track in self.lost_stracks:
            if track.track_id in stale_ids:
                track.mark_removed()
                removed.append(track)
        self.lost_stracks = [
            track for track in self.lost_stracks if track.track_id not in stale_ids
        ]
        for track_id in stale_ids:
            self._last_seen_timestamp.pop(track_id, None)

    def reset(self) -> None:
        super().reset()
        self._capture_time_origin = None
        self._current_capture_timestamp = None
        self._last_seen_timestamp.clear()
        self._prediction_steps = 1

    def _expire_tracks_before(self, timestamp: float) -> None:
        stale_tracks = [
            track
            for track in (*self.tracked_stracks, *self.lost_stracks)
            if self._is_expired(track.track_id, timestamp)
        ]
        if not stale_tracks:
            return

        stale_ids = {track.track_id for track in stale_tracks}
        for track in stale_tracks:
            track.mark_removed()
        self.tracked_stracks = [
            track for track in self.tracked_stracks if track.track_id not in stale_ids
        ]
        self.lost_stracks = [
            track for track in self.lost_stracks if track.track_id not in stale_ids
        ]
        self.removed_stracks.extend(stale_tracks)
        for track_id in stale_ids:
            self._last_seen_timestamp.pop(track_id, None)

    def _is_expired(self, track_id: int, timestamp: float) -> bool:
        last_seen = self._last_seen_timestamp.get(track_id)
        return last_seen is None or timestamp - last_seen > self.max_track_age_seconds


def register_timestamped_bytetrack() -> None:
    TRACKER_MAP["timestamped_bytetrack"] = TimestampedByteTracker
