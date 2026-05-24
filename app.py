from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from vehicle_proximity.video import ProcessingSettings, process_video


ANALYSIS_STATE_KEY = "vehicle_proximity_analysis"


st.set_page_config(page_title="Vehicle Proximity Analysis", layout="wide")


def main() -> None:
    st.title("Vehicle Proximity Analysis")
    st.caption(
        "Multi-car detection, tracking, and closest-visible-frame analysis for video."
    )

    if ANALYSIS_STATE_KEY in st.session_state:
        _show_results(st.session_state[ANALYSIS_STATE_KEY])
        _show_methodology()
        return

    settings = _show_settings()

    st.info(
        "This app estimates visual proximity in the image. It does not measure "
        "physical distance in meters."
    )

    video_file = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])

    if video_file is None:
        st.write("Upload a traffic video to begin.")
        _show_methodology()
        return

    if not settings.vehicle_classes:
        st.warning("Select at least one vehicle class before analyzing.")

    if st.button("Analyze Video", type="primary", disabled=not settings.vehicle_classes):
        _run_analysis(video_file, settings)

    _show_methodology()


def _show_settings() -> ProcessingSettings:
    with st.sidebar:
        st.header("Model Settings")
        model_name = st.text_input("YOLO model", value="yolo11n.pt")
        tracker_options = {
            "Stable BoT-SORT (recommended)": "tracker_configs/stable_botsort.yaml",
            "Default BoT-SORT": "botsort.yaml",
            "ByteTrack": "bytetrack.yaml",
        }
        tracker_label = st.selectbox("Tracker", list(tracker_options), index=0)
        tracker = tracker_options[tracker_label]
        confidence_threshold = st.slider("Detection confidence", 0.05, 0.95, 0.35, 0.05)
        iou_threshold = st.slider("Tracking IoU threshold", 0.10, 0.90, 0.50, 0.05)
        min_area_ratio = st.slider(
            "Minimum box area ratio",
            0.0000,
            0.0500,
            0.0010,
            0.0005,
            format="%.4f",
        )

        st.header("Proximity Formula")
        bottom_weight = st.slider("Bottom-position weight", 0.0, 1.0, 0.75, 0.05)
        area_weight = st.slider("Box-area weight", 0.0, 1.0, 0.25, 0.05)
        vehicle_classes = st.multiselect(
            "Vehicle classes",
            ["car", "truck", "bus", "motorcycle"],
            default=["car"],
        )
        st.header("Track Stability")
        min_track_valid_frames = st.slider("Ignore tracks shorter than N frames", 1, 30, 8, 1)
        stitch_gap_frames = st.slider("Reconnect track gaps up to N frames", 5, 180, 60, 5)
        stitch_distance_ratio = st.slider(
            "Reconnect distance tolerance",
            0.05,
            0.50,
            0.18,
            0.01,
            help="Higher values merge more fragments but can merge different cars if set too high.",
        )

    return ProcessingSettings(
        model_name=model_name,
        tracker=tracker,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        bottom_weight=bottom_weight,
        area_weight=area_weight,
        min_area_ratio=min_area_ratio,
        vehicle_classes=tuple(vehicle_classes),
        min_track_valid_frames=min_track_valid_frames,
        stitch_gap_frames=stitch_gap_frames,
        stitch_distance_ratio=stitch_distance_ratio,
    )


def _run_analysis(video_file: object, settings: ProcessingSettings) -> None:
    progress = st.progress(0.0, text="Preparing video")

    def update_progress(message: str, value: float) -> None:
        progress.progress(min(1.0, max(0.0, value)), text=message)

    run_dir = _make_run_dir(video_file.name)
    video_stem = _safe_stem(Path(video_file.name).stem)
    input_path = run_dir / f"{video_stem}{Path(video_file.name).suffix.lower() or '.mp4'}"
    input_path.write_bytes(video_file.getbuffer())

    with st.spinner("Running YOLO detection and multi-object tracking..."):
        result = process_video(
            input_video_path=input_path,
            output_dir=run_dir,
            settings=settings,
            progress_callback=update_progress,
        )

    st.session_state[ANALYSIS_STATE_KEY] = {
        "result": result,
        "annotated_video_bytes": result.output_video_path.read_bytes(),
        "annotated_video_name": result.output_video_path.name,
        "closest_zip_bytes": result.closest_images_zip_path.read_bytes(),
        "closest_zip_name": result.closest_images_zip_path.name,
        "closest_images_dir": str(result.closest_images_dir),
        "summary_df": pd.DataFrame([summary.to_dict() for summary in result.summaries]),
        "records_df": pd.DataFrame([record.to_dict() for record in result.records]),
    }
    st.rerun()


def _show_results(analysis: dict[str, object]) -> None:
    result = analysis["result"]

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.success("Analysis complete")
    with top_right:
        if st.button("Analyze another video", use_container_width=True):
            del st.session_state[ANALYSIS_STATE_KEY]
            st.rerun()

    _show_summary(result)

    st.subheader("Annotated Video")
    st.video(analysis["annotated_video_bytes"])
    video_col, images_col = st.columns(2)
    with video_col:
        st.download_button(
            "Download annotated video",
            data=analysis["annotated_video_bytes"],
            file_name=str(analysis["annotated_video_name"]),
            mime="video/mp4",
            use_container_width=True,
        )
    with images_col:
        st.download_button(
            "Download closest-frame images folder",
            data=analysis["closest_zip_bytes"],
            file_name=str(analysis["closest_zip_name"]),
            mime="application/zip",
            disabled=not bool(result.summaries),
            use_container_width=True,
        )

    st.caption(f"Closest-frame image folder saved at: {analysis['closest_images_dir']}")
    _show_tables(analysis)


def _show_summary(result: object) -> None:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Frames", f"{result.frame_count}")
    col2.metric("FPS", f"{result.fps:.2f}")
    col3.metric("Raw tracker IDs", f"{result.raw_track_count}")
    col4.metric("Stable car IDs", f"{len(result.summaries)}")
    col5.metric("Detections", f"{len(result.records)}")

    if not result.summaries:
        st.warning("No valid vehicles were detected.")
        return

    st.subheader("Per-Car Closest Moments")
    st.write(
        "Each tracked car is analyzed independently. Green means that car is at "
        "its own closest moment in the video."
    )


def _show_tables(analysis: dict[str, object]) -> None:
    summary_df = analysis["summary_df"]
    records_df = analysis["records_df"]

    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=True)

    if not records_df.empty:
        with st.expander("Frame-level detections"):
            st.dataframe(records_df, use_container_width=True)


def _show_methodology() -> None:
    with st.expander("Architecture, logic, and limitations", expanded=False):
        st.markdown(
            """
            **Architecture.** Streamlit manages the interface, YOLO detects
            vehicles, the tracker creates raw IDs, a cleanup step stitches
            broken raw IDs into stable car IDs, and OpenCV draws the red/green
            boxes, labels, and exported images.

            **Video legend.** Red means a tracked car. Green means that exact
            car is at its closest moment in the video.

            **Proximity logic.** The app assumes cars move closer to the camera
            as they move lower in the image. The score is:

            `0.75 * bottom_y/frame_height + 0.25 * bbox_area/frame_area`

            The highest score for each track ID is that car's closest visible
            moment. `px, py` is the bottom-center point of the car box and is
            the pixel position used by the proximity calculation.

            **Accuracy.** The app does not train a model. It uses a pretrained
            YOLO model. YOLO confidence is not the same as accuracy. Formal
            validation can be done by comparing predictions with human labels
            using IoU, precision, recall, false positives, and false negatives.

            **Track stability.** The stable tracker preset keeps missing cars
            alive longer, avoids creating IDs from weak detections, removes very
            short noisy tracks, and reconnects nearby fragments when a car was
            briefly lost.

            **Where it is good.** Fixed cameras, clear lighting, visible cars,
            and road scenes where closer cars appear lower and larger.

            **Where it is weak.** Moving cameras, zoom, heavy occlusion, poor
            lighting, unusual camera angles, overlapping vehicles, or cases
            where lower in the image does not mean closer to the camera.

            **One-hour improvement.** Add a calibration tool that lets the user
            mark the near-camera region, so the proximity score can adapt to
            bottom-left or bottom-right approaches instead of assuming the
            bottom of the image globally.
            """
        )


def _make_run_dir(video_name: str) -> Path:
    stem = _safe_stem(Path(video_name).stem)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("outputs") / f"{stem}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "video"


if __name__ == "__main__":
    main()
