from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DetectionRecord:
    frame_index: int
    timestamp_seconds: float
    track_id: int
    raw_track_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    bottom_center_x: float
    bottom_center_y: float
    box_area: float
    frame_area: float
    bottom_score: float
    area_score: float
    proximity_score: float
    is_valid: bool = True
    invalid_reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TrackSummary:
    track_id: int
    raw_track_ids: str
    class_name: str
    frames_seen: int
    valid_frames: int
    first_frame: int
    last_frame: int
    closest_frame: int
    closest_timestamp_seconds: float
    closest_score: float
    closest_confidence: float
    closest_bottom_center_x: float
    closest_bottom_center_y: float
    closest_area_score: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
