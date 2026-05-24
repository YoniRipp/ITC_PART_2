import unittest

from vehicle_proximity.evaluation import box_iou, evaluate_closest_frames, evaluate_detections
from vehicle_proximity.proximity import compute_proximity_score, make_detection_record, summarize_tracks
from vehicle_proximity.tracking import TrackStitchingSettings, stitch_track_fragments


class ProximityTests(unittest.TestCase):
    def test_bottom_position_dominates_score(self):
        far = compute_proximity_score(100, 100, 200, 200, 1000, 1000)[0]
        close = compute_proximity_score(100, 700, 200, 900, 1000, 1000)[0]
        self.assertGreater(close, far)

    def test_summarize_tracks_chooses_highest_score(self):
        records = [
            make_detection_record(0, 0.0, 4, "car", 0.9, (10, 10, 100, 100), 500, 500),
            make_detection_record(1, 0.1, 4, "car", 0.9, (10, 300, 150, 450), 500, 500),
        ]
        summaries = summarize_tracks(records)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].closest_frame, 1)

    def test_track_fragments_are_stitched_into_one_logical_id(self):
        records = [
            make_detection_record(frame, frame / 10, 10, "car", 0.9, (20 + frame, 100, 80 + frame, 180), 400, 300)
            for frame in range(0, 10)
        ]
        records.extend(
            make_detection_record(frame, frame / 10, 31, "car", 0.9, (24 + frame, 102, 84 + frame, 182), 400, 300)
            for frame in range(14, 24)
        )
        stitched = stitch_track_fragments(
            records,
            TrackStitchingSettings(
                min_valid_frames=3,
                max_gap_frames=10,
                max_distance_ratio=0.2,
            ),
        )
        logical_ids = {record.track_id for record in stitched}
        raw_ids = {record.raw_track_id for record in stitched}
        self.assertEqual(logical_ids, {1})
        self.assertEqual(raw_ids, {10, 31})

    def test_short_tracks_are_removed(self):
        records = [
            make_detection_record(frame, frame / 10, 99, "car", 0.9, (20, 100, 80, 180), 400, 300)
            for frame in range(2)
        ]
        stitched = stitch_track_fragments(
            records,
            TrackStitchingSettings(min_valid_frames=3),
        )
        self.assertEqual(stitched, [])


class EvaluationTests(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_detection_metrics(self):
        predictions = [
            {"frame": 1, "class": "car", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"frame": 1, "class": "car", "x1": 50, "y1": 50, "x2": 60, "y2": 60},
        ]
        labels = [
            {"frame": 1, "class": "car", "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"frame": 2, "class": "car", "x1": 1, "y1": 1, "x2": 11, "y2": 11},
        ]
        metrics = evaluate_detections(predictions, labels)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)

    def test_closest_frame_metrics(self):
        metrics = evaluate_closest_frames(
            predicted_by_track={3: 105, 7: 200},
            labels=[
                {"track_id": 3, "closest_frame": 100},
                {"track_id": 7, "closest_frame": 220},
            ],
            fps=25.0,
            tolerance_frames=5,
        )
        self.assertEqual(metrics["labeled_tracks"], 2)
        self.assertEqual(metrics["correct_within_tolerance"], 1)
        self.assertAlmostEqual(metrics["mean_error_frames"], 12.5)


if __name__ == "__main__":
    unittest.main()
