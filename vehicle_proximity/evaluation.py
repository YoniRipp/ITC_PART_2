from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping


def box_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in box_a]
    bx1, by1, bx2, by2 = [float(value) for value in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def evaluate_detections(
    predictions: Iterable[Mapping[str, object]],
    labels: Iterable[Mapping[str, object]],
    iou_threshold: float = 0.5,
) -> dict[str, float | int]:
    """Evaluate predicted boxes against human-labeled boxes.

    Expected fields: frame, class, x1, y1, x2, y2. The class field is optional
    for labels and predictions; if present in both, it must match.
    """
    predictions_by_frame: dict[int, list[Mapping[str, object]]] = defaultdict(list)
    labels_by_frame: dict[int, list[Mapping[str, object]]] = defaultdict(list)

    for prediction in predictions:
        predictions_by_frame[int(prediction["frame"])].append(prediction)
    for label in labels:
        labels_by_frame[int(label["frame"])].append(label)

    true_positive = 0
    false_positive = 0
    false_negative = 0
    matched_ious: list[float] = []

    all_frames = sorted(set(predictions_by_frame) | set(labels_by_frame))
    for frame in all_frames:
        frame_predictions = predictions_by_frame.get(frame, [])
        frame_labels = labels_by_frame.get(frame, [])
        matched_predictions: set[int] = set()

        for label in frame_labels:
            label_box = (label["x1"], label["y1"], label["x2"], label["y2"])
            label_class = str(label.get("class", "")).lower()
            best_index = -1
            best_iou = 0.0

            for index, prediction in enumerate(frame_predictions):
                if index in matched_predictions:
                    continue
                prediction_class = str(prediction.get("class", "")).lower()
                if label_class and prediction_class and label_class != prediction_class:
                    continue
                prediction_box = (
                    prediction["x1"],
                    prediction["y1"],
                    prediction["x2"],
                    prediction["y2"],
                )
                iou = box_iou(label_box, prediction_box)
                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if best_index >= 0 and best_iou >= iou_threshold:
                true_positive += 1
                matched_predictions.add(best_index)
                matched_ious.append(best_iou)
            else:
                false_negative += 1

        false_positive += len(frame_predictions) - len(matched_predictions)

    precision = _safe_div(true_positive, true_positive + false_positive)
    recall = _safe_div(true_positive, true_positive + false_negative)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    return {
        "true_positives": true_positive,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": mean_iou,
    }


def evaluate_closest_frames(
    predicted_by_track: Mapping[int, int],
    labels: Iterable[Mapping[str, object]],
    fps: float,
    tolerance_frames: int = 5,
) -> dict[str, float | int]:
    """Evaluate closest-frame predictions against manually labeled track frames."""
    total = 0
    correct_within_tolerance = 0
    errors: list[int] = []

    for label in labels:
        track_id = int(label["track_id"])
        if track_id not in predicted_by_track:
            continue
        human_frame = int(label["closest_frame"])
        predicted_frame = int(predicted_by_track[track_id])
        error = abs(predicted_frame - human_frame)
        errors.append(error)
        total += 1
        if error <= tolerance_frames:
            correct_within_tolerance += 1

    mean_error_frames = sum(errors) / len(errors) if errors else 0.0
    return {
        "labeled_tracks": total,
        "correct_within_tolerance": correct_within_tolerance,
        "accuracy_within_tolerance": _safe_div(correct_within_tolerance, total),
        "mean_error_frames": mean_error_frames,
        "mean_error_seconds": _safe_div(mean_error_frames, fps),
    }


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
