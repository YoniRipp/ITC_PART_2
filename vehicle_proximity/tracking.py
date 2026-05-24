from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from math import hypot, log
from typing import Iterable

from vehicle_proximity.schema import DetectionRecord


@dataclass(frozen=True)
class TrackStitchingSettings:
    min_valid_frames: int = 8
    max_gap_frames: int = 60
    max_distance_ratio: float = 0.18
    max_area_change_ratio: float = 3.5


@dataclass(frozen=True)
class _Fragment:
    raw_track_id: int
    class_name: str
    records: list[DetectionRecord]
    valid_records: list[DetectionRecord]
    first_frame: int
    last_frame: int
    first_center: tuple[float, float]
    last_center: tuple[float, float]
    velocity: tuple[float, float]
    first_area: float
    last_area: float
    frame_diagonal: float


def stitch_track_fragments(
    records: Iterable[DetectionRecord],
    settings: TrackStitchingSettings | None = None,
) -> list[DetectionRecord]:
    """Merge broken raw tracker IDs into stable logical car IDs.

    YOLO's tracker can create a new raw ID when a car is missed for a few frames.
    This post-process keeps only meaningful fragments and reconnects plausible
    same-car fragments into a single display ID.
    """
    settings = settings or TrackStitchingSettings()
    fragments = _build_fragments(records, settings.min_valid_frames)
    if not fragments:
        return []

    logical_by_raw_id: dict[int, int] = {}
    last_fragment_by_logical_id: dict[int, _Fragment] = {}
    next_logical_id = 1

    for fragment in sorted(fragments, key=lambda item: (item.first_frame, item.raw_track_id)):
        logical_id = _best_logical_match(
            fragment,
            last_fragment_by_logical_id,
            settings,
        )
        if logical_id is None:
            logical_id = next_logical_id
            next_logical_id += 1
        logical_by_raw_id[fragment.raw_track_id] = logical_id
        last_fragment_by_logical_id[logical_id] = fragment

    stitched: list[DetectionRecord] = []
    for fragment in fragments:
        logical_id = logical_by_raw_id[fragment.raw_track_id]
        for record in fragment.records:
            stitched.append(
                replace(
                    record,
                    track_id=logical_id,
                    raw_track_id=fragment.raw_track_id,
                )
            )

    return sorted(stitched, key=lambda item: (item.frame_index, item.track_id, item.raw_track_id))


def _build_fragments(
    records: Iterable[DetectionRecord],
    min_valid_frames: int,
) -> list[_Fragment]:
    records_by_raw_id: dict[int, list[DetectionRecord]] = defaultdict(list)
    for record in records:
        records_by_raw_id[record.raw_track_id].append(record)

    fragments: list[_Fragment] = []
    for raw_track_id, track_records in records_by_raw_id.items():
        ordered = sorted(track_records, key=lambda item: item.frame_index)
        valid = [record for record in ordered if record.is_valid]
        if len(valid) < min_valid_frames:
            continue

        first = valid[0]
        last = valid[-1]
        frame_gap = max(1, last.frame_index - first.frame_index)
        velocity = (
            (last.bottom_center_x - first.bottom_center_x) / frame_gap,
            (last.bottom_center_y - first.bottom_center_y) / frame_gap,
        )
        class_name = Counter(record.class_name for record in valid).most_common(1)[0][0]
        frame_diagonal = (2.0 * first.frame_area) ** 0.5
        fragments.append(
            _Fragment(
                raw_track_id=raw_track_id,
                class_name=class_name,
                records=ordered,
                valid_records=valid,
                first_frame=first.frame_index,
                last_frame=last.frame_index,
                first_center=(first.bottom_center_x, first.bottom_center_y),
                last_center=(last.bottom_center_x, last.bottom_center_y),
                velocity=velocity,
                first_area=max(1.0, first.box_area),
                last_area=max(1.0, last.box_area),
                frame_diagonal=max(1.0, frame_diagonal),
            )
        )
    return fragments


def _best_logical_match(
    fragment: _Fragment,
    last_fragment_by_logical_id: dict[int, _Fragment],
    settings: TrackStitchingSettings,
) -> int | None:
    best_logical_id: int | None = None
    best_cost = float("inf")

    for logical_id, previous in last_fragment_by_logical_id.items():
        if previous.class_name != fragment.class_name:
            continue

        gap = fragment.first_frame - previous.last_frame
        if gap <= 0 or gap > settings.max_gap_frames:
            continue

        predicted_x = previous.last_center[0] + previous.velocity[0] * gap
        predicted_y = previous.last_center[1] + previous.velocity[1] * gap
        distance = hypot(
            fragment.first_center[0] - predicted_x,
            fragment.first_center[1] - predicted_y,
        )
        distance_ratio = distance / previous.frame_diagonal
        if distance_ratio > settings.max_distance_ratio:
            continue

        area_ratio = max(previous.last_area, fragment.first_area) / max(
            1.0,
            min(previous.last_area, fragment.first_area),
        )
        if area_ratio > settings.max_area_change_ratio:
            continue

        cost = distance_ratio + 0.15 * (gap / settings.max_gap_frames) + 0.08 * abs(log(area_ratio))
        if cost < best_cost:
            best_cost = cost
            best_logical_id = logical_id

    return best_logical_id
