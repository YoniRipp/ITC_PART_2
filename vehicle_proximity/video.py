from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

import cv2

from vehicle_proximity.proximity import make_detection_record, summarize_tracks
from vehicle_proximity.schema import DetectionRecord, TrackSummary
from vehicle_proximity.tracking import TrackStitchingSettings, stitch_track_fragments


ProgressCallback = Callable[[str, float], None]


@dataclass(frozen=True)
class ProcessingSettings:
    model_name: str = "yolo11n.pt"
    tracker: str = "botsort.yaml"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5
    bottom_weight: float = 0.75
    area_weight: float = 0.25
    min_area_ratio: float = 0.001
    vehicle_classes: tuple[str, ...] = ("car",)
    min_track_valid_frames: int = 8
    stitch_gap_frames: int = 60
    stitch_distance_ratio: float = 0.18
    stitch_area_change_ratio: float = 3.5


@dataclass(frozen=True)
class ProcessingResult:
    output_video_path: Path
    closest_images_dir: Path
    closest_images_zip_path: Path
    records: list[DetectionRecord]
    summaries: list[TrackSummary]
    raw_track_count: int
    fps: float
    frame_count: int
    frame_width: int
    frame_height: int


def process_video(
    input_video_path: Path,
    output_dir: Path,
    settings: ProcessingSettings,
    progress_callback: ProgressCallback | None = None,
) -> ProcessingResult:
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    output_video_path = output_dir / f"{input_video_path.stem}_annotated.mp4"

    model = YOLO(settings.model_name)
    class_ids = _vehicle_class_ids(model.names, settings.vehicle_classes)

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    records: list[DetectionRecord] = []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        timestamp_seconds = frame_index / fps
        results = model.track(
            frame,
            persist=True,
            conf=settings.confidence_threshold,
            iou=settings.iou_threshold,
            classes=class_ids or None,
            tracker=settings.tracker,
            verbose=False,
        )
        records.extend(
            _records_from_results(
                results,
                model.names,
                frame_index,
                timestamp_seconds,
                frame_width,
                frame_height,
                settings,
            )
        )

        frame_index += 1
        if progress_callback and frame_count:
            progress_callback("Detecting and tracking vehicles", frame_index / frame_count * 0.65)

    cap.release()

    raw_track_count = len({record.raw_track_id for record in records if record.is_valid})
    if progress_callback:
        progress_callback("Cleaning and stitching fragmented car IDs", 0.66)
    records = stitch_track_fragments(
        records,
        TrackStitchingSettings(
            min_valid_frames=settings.min_track_valid_frames,
            max_gap_frames=settings.stitch_gap_frames,
            max_distance_ratio=settings.stitch_distance_ratio,
            max_area_change_ratio=settings.stitch_area_change_ratio,
        ),
    )
    summaries = summarize_tracks(records)
    _render_annotated_video(
        input_video_path,
        output_video_path,
        records,
        summaries,
        fps,
        frame_width,
        frame_height,
        progress_callback=progress_callback,
    )
    closest_images_dir, closest_images_zip_path = export_closest_frame_images(
        input_video_path=input_video_path,
        output_dir=output_dir,
        records=records,
        summaries=summaries,
    )

    if progress_callback:
        progress_callback("Finished", 1.0)

    return ProcessingResult(
        output_video_path=output_video_path,
        closest_images_dir=closest_images_dir,
        closest_images_zip_path=closest_images_zip_path,
        records=records,
        summaries=summaries,
        raw_track_count=raw_track_count,
        fps=fps,
        frame_count=frame_count,
        frame_width=frame_width,
        frame_height=frame_height,
    )


def records_to_prediction_rows(records: Iterable[DetectionRecord]) -> list[dict[str, object]]:
    return [
        {
            "frame": record.frame_index,
            "class": record.class_name,
            "track_id": record.track_id,
            "raw_track_id": record.raw_track_id,
            "confidence": record.confidence,
            "x1": record.x1,
            "y1": record.y1,
            "x2": record.x2,
            "y2": record.y2,
            "proximity_score": record.proximity_score,
        }
        for record in records
        if record.is_valid
    ]


def _records_from_results(
    results: object,
    model_names: Mapping[int, str] | Sequence[str],
    frame_index: int,
    timestamp_seconds: float,
    frame_width: int,
    frame_height: int,
    settings: ProcessingSettings,
) -> list[DetectionRecord]:
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0 or boxes.id is None:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    track_ids = boxes.id.cpu().numpy().astype(int)

    records: list[DetectionRecord] = []
    for bbox, confidence, class_id, track_id in zip(xyxy, confidences, classes, track_ids):
        class_name = _class_name(model_names, int(class_id))
        records.append(
            make_detection_record(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                track_id=int(track_id),
                class_name=class_name,
                confidence=float(confidence),
                bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                frame_width=frame_width,
                frame_height=frame_height,
                confidence_threshold=settings.confidence_threshold,
                min_area_ratio=settings.min_area_ratio,
                bottom_weight=settings.bottom_weight,
                area_weight=settings.area_weight,
            )
        )
    return records


def _render_annotated_video(
    input_video_path: Path,
    output_video_path: Path,
    records: list[DetectionRecord],
    summaries: list[TrackSummary],
    fps: float,
    frame_width: int,
    frame_height: int,
    progress_callback: ProgressCallback | None = None,
) -> None:
    records_by_frame: dict[int, list[DetectionRecord]] = defaultdict(list)
    for record in records:
        records_by_frame[record.frame_index].append(record)

    closest_by_track = {summary.track_id: summary.closest_frame for summary in summaries}
    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video: {input_video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (frame_width, frame_height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated = _draw_frame(
            frame,
            records_by_frame.get(frame_index, []),
            closest_by_track,
        )
        writer.write(annotated)
        frame_index += 1
        if progress_callback and frame_count:
            progress_callback("Rendering annotated video", 0.65 + frame_index / frame_count * 0.35)

    cap.release()
    writer.release()


def _draw_frame(
    frame: object,
    records: list[DetectionRecord],
    closest_by_track: dict[int, int],
) -> object:
    annotated = frame.copy()
    _draw_legend(annotated)
    for record in records:
        is_track_closest = closest_by_track.get(record.track_id) == record.frame_index

        color = (0, 0, 255)
        thickness = 2
        status = "TRACKED"
        if is_track_closest:
            color = (0, 180, 0)
            thickness = 4
            status = "CLOSEST"

        x1, y1, x2, y2 = [int(round(value)) for value in (record.x1, record.y1, record.x2, record.y2)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        cv2.circle(
            annotated,
            (int(round(record.bottom_center_x)), int(round(record.bottom_center_y))),
            5,
            color,
            -1,
        )

        label = (
            f"Car ID {record.track_id} | {status} | t={record.timestamp_seconds:.2f}s "
            f"| f={record.frame_index} | px={record.bottom_center_x:.0f}, "
            f"py={record.bottom_center_y:.0f}"
        )
        _draw_label(annotated, label, x1, max(0, y1 - 8), color)

    return annotated


def export_closest_frame_images(
    input_video_path: Path,
    output_dir: Path,
    records: list[DetectionRecord],
    summaries: list[TrackSummary],
) -> tuple[Path, Path]:
    closest_images_dir = output_dir / "closest_moments"
    closest_images_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "closest_moments.zip"

    records_by_frame: dict[int, list[DetectionRecord]] = defaultdict(list)
    for record in records:
        records_by_frame[record.frame_index].append(record)

    target_by_track_frame = {
        (record.track_id, record.frame_index): record
        for record in records
        if record.is_valid
    }
    summaries_by_frame: dict[int, list[TrackSummary]] = defaultdict(list)
    for summary in summaries:
        summaries_by_frame[summary.closest_frame].append(summary)

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video for closest-frame export: {input_video_path}")

    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for summary in summaries_by_frame.get(frame_index, []):
            target_record = target_by_track_frame.get((summary.track_id, summary.closest_frame))
            if target_record is None:
                continue
            image = _draw_closest_frame_image(
                frame,
                records_by_frame.get(frame_index, []),
                target_record,
            )
            image_path = closest_images_dir / (
                f"car_id_{summary.track_id}_closest_frame_{summary.closest_frame}.png"
            )
            cv2.imwrite(str(image_path), image)

        frame_index += 1

    cap.release()

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zip_file:
        for image_path in sorted(closest_images_dir.glob("*.png")):
            zip_file.write(
                image_path,
                arcname=f"{closest_images_dir.name}/{image_path.name}",
            )

    return closest_images_dir, zip_path


def _draw_closest_frame_image(
    frame: object,
    records: list[DetectionRecord],
    target_record: DetectionRecord,
) -> object:
    annotated = frame.copy()
    _draw_legend(annotated)

    details = [
        f"CLOSEST FRAME FOR CAR ID {target_record.track_id}",
        (
            f"Time: {target_record.timestamp_seconds:.2f}s | "
            f"Frame: {target_record.frame_index} | "
            f"Position: px={target_record.bottom_center_x:.0f}, "
            f"py={target_record.bottom_center_y:.0f}"
        ),
        (
            f"Confidence: {target_record.confidence:.2f} | "
            f"Proximity score: {target_record.proximity_score:.3f} | "
            f"Area score: {target_record.area_score:.3f}"
        ),
        (
            f"Box: x1={target_record.x1:.0f}, y1={target_record.y1:.0f}, "
            f"x2={target_record.x2:.0f}, y2={target_record.y2:.0f}"
        ),
    ]
    _draw_text_panel(annotated, details, 12, 92, (0, 180, 0))

    for record in records:
        is_target = record.track_id == target_record.track_id
        color = (0, 180, 0) if is_target else (0, 0, 255)
        thickness = 5 if is_target else 2
        status = "CLOSEST" if is_target else "TRACKED"
        x1, y1, x2, y2 = [int(round(value)) for value in (record.x1, record.y1, record.x2, record.y2)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        cv2.circle(
            annotated,
            (int(round(record.bottom_center_x)), int(round(record.bottom_center_y))),
            6 if is_target else 4,
            color,
            -1,
        )
        label = f"Car ID {record.track_id} | {status}"
        _draw_label(annotated, label, x1, max(0, y1 - 8), color)

    return annotated


def _draw_legend(frame: object) -> None:
    _draw_text_panel(
        frame,
        [
            "RED = tracked car",
            "GREEN = closest moment for this car",
        ],
        12,
        12,
        (255, 255, 255),
    )


def _draw_label(frame: object, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(text_height + 8, y)
    cv2.rectangle(
        frame,
        (x, y - text_height - baseline - 8),
        (x + text_width + 8, y + baseline),
        (20, 20, 20),
        -1,
    )
    cv2.putText(frame, text, (x + 4, y - 4), font, scale, color, thickness, cv2.LINE_AA)


def _draw_text_panel(
    frame: object,
    lines: list[str],
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    frame_height, frame_width = frame.shape[:2]
    scale = 0.48 if frame_width < 480 else 0.58
    thickness = 1
    padding = 8
    line_gap = 8
    max_text_width = max(80, frame_width - padding * 4)
    lines = _wrap_text_lines(lines, font, scale, thickness, max_text_width)
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    panel_width = max(width for width, _ in sizes) + padding * 2
    line_height = max(height for _, height in sizes)
    panel_height = len(lines) * line_height + (len(lines) - 1) * line_gap + padding * 2

    x = min(max(0, x), max(0, frame_width - panel_width - 1))
    y = min(max(0, y), max(0, frame_height - panel_height - 1))

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x, y),
        (x + panel_width, y + panel_height),
        (20, 20, 20),
        -1,
    )
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cursor_y = y + padding + line_height
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x + padding, cursor_y),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        cursor_y += line_height + line_gap


def _wrap_text_lines(
    lines: list[str],
    font: int,
    scale: float,
    thickness: int,
    max_width: int,
) -> list[str]:
    wrapped: list[str] = []
    for line in lines:
        current = ""
        for word in line.split():
            candidate = f"{current} {word}".strip()
            width = cv2.getTextSize(candidate, font, scale, thickness)[0][0]
            if current and width > max_width:
                wrapped.append(current)
                current = word
            else:
                current = candidate
        if current:
            wrapped.append(current)
    return wrapped or [""]


def _vehicle_class_ids(
    model_names: Mapping[int, str] | Sequence[str],
    vehicle_classes: tuple[str, ...],
) -> list[int]:
    wanted = {name.lower() for name in vehicle_classes}
    if isinstance(model_names, Mapping):
        return [int(index) for index, name in model_names.items() if str(name).lower() in wanted]
    return [index for index, name in enumerate(model_names) if str(name).lower() in wanted]


def _class_name(model_names: Mapping[int, str] | Sequence[str], class_id: int) -> str:
    if isinstance(model_names, Mapping):
        return str(model_names.get(class_id, class_id))
    if 0 <= class_id < len(model_names):
        return str(model_names[class_id])
    return str(class_id)
