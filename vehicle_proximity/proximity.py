from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from vehicle_proximity.schema import DetectionRecord, TrackSummary


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def compute_proximity_score(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_width: int,
    frame_height: int,
    bottom_weight: float = 0.75,
    area_weight: float = 0.25,
) -> tuple[float, float, float, float, float]:
    """Return proximity score and supporting measurements.

    The assignment definition treats objects closer to the bottom of the image
    as visually closer to the camera, with box area used as supporting evidence.
    """
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    frame_area = float(max(1, frame_width * frame_height))
    box_area = width * height
    bottom_center_x = (x1 + x2) / 2.0
    bottom_center_y = y2
    bottom_score = clamp(bottom_center_y / max(1, frame_height))
    area_score = clamp(box_area / frame_area)
    weight_total = max(0.000001, bottom_weight + area_weight)
    proximity_score = (
        (bottom_weight / weight_total) * bottom_score
        + (area_weight / weight_total) * area_score
    )
    return proximity_score, bottom_score, area_score, bottom_center_x, bottom_center_y


def make_detection_record(
    frame_index: int,
    timestamp_seconds: float,
    track_id: int,
    class_name: str,
    confidence: float,
    bbox_xyxy: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    confidence_threshold: float = 0.35,
    min_area_ratio: float = 0.001,
    bottom_weight: float = 0.75,
    area_weight: float = 0.25,
) -> DetectionRecord:
    x1, y1, x2, y2 = bbox_xyxy
    score, bottom_score, area_score, bottom_center_x, bottom_center_y = (
        compute_proximity_score(
            x1,
            y1,
            x2,
            y2,
            frame_width,
            frame_height,
            bottom_weight=bottom_weight,
            area_weight=area_weight,
        )
    )
    box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    frame_area = float(max(1, frame_width * frame_height))

    invalid_reasons: list[str] = []
    if confidence < confidence_threshold:
        invalid_reasons.append("low confidence")
    if area_score < min_area_ratio:
        invalid_reasons.append("box too small")

    return DetectionRecord(
        frame_index=frame_index,
        timestamp_seconds=timestamp_seconds,
        track_id=track_id,
        raw_track_id=track_id,
        class_name=class_name,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        bottom_center_x=bottom_center_x,
        bottom_center_y=bottom_center_y,
        box_area=box_area,
        frame_area=frame_area,
        bottom_score=bottom_score,
        area_score=area_score,
        proximity_score=score,
        is_valid=not invalid_reasons,
        invalid_reason=", ".join(invalid_reasons),
    )


def summarize_tracks(records: Iterable[DetectionRecord]) -> list[TrackSummary]:
    by_track: dict[int, list[DetectionRecord]] = defaultdict(list)
    for record in records:
        by_track[record.track_id].append(record)

    summaries: list[TrackSummary] = []
    for track_id, track_records in sorted(by_track.items()):
        ordered = sorted(track_records, key=lambda item: item.frame_index)
        valid = [item for item in ordered if item.is_valid]
        if not valid:
            continue
        closest = max(valid, key=lambda item: item.proximity_score)
        summaries.append(
            TrackSummary(
                track_id=track_id,
                raw_track_ids=_raw_track_ids(ordered),
                class_name=closest.class_name,
                frames_seen=len(ordered),
                valid_frames=len(valid),
                first_frame=ordered[0].frame_index,
                last_frame=ordered[-1].frame_index,
                closest_frame=closest.frame_index,
                closest_timestamp_seconds=closest.timestamp_seconds,
                closest_score=closest.proximity_score,
                closest_confidence=closest.confidence,
                closest_bottom_center_x=closest.bottom_center_x,
                closest_bottom_center_y=closest.bottom_center_y,
                closest_area_score=closest.area_score,
            )
        )
    return summaries


def _raw_track_ids(records: list[DetectionRecord]) -> str:
    raw_ids = sorted({record.raw_track_id for record in records})
    return ", ".join(str(raw_id) for raw_id in raw_ids)
