# Vehicle Proximity Analysis

This Python app analyzes the video `car_video` and finds the closest visible
moment for each tracked car. It estimates **visual proximity in the image**, not
real-world distance in meters.

The app uses a simple visual rule: in this video setup, cars become closer to
the camera as they move lower in the frame and appear larger. Each car is
tracked separately, so every car ID gets its own closest moment.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

YOLO downloads the selected pretrained model, such as `yolo11n.pt`, the first time it is used.

## 1. Logic, Algorithm, And Stream Architecture

The flow of the stream is:

```text
car_video -> read frame -> detect vehicles -> track IDs -> calculate proximity
          -> draw visualization -> save annotated video and closest-frame images
```

The architecture is split into clear parts:

- **Streamlit UI**: handles upload, settings, results, and downloads.
- **YOLO model**: detects vehicles in each frame.
- **Stable BoT-SORT tracker**: gives each car a raw tracking ID across frames.
- **Track cleanup/stitching**: removes tiny noisy tracks and merges broken raw
  IDs into cleaner stable car IDs.
- **Proximity logic**: calculates how close each car appears in the image.
- **OpenCV renderer**: draws boxes, labels, timestamps, positions, and exports images.

For every detected car, the app stores:

```text
frame number
timestamp
stable car ID
raw tracker ID
bounding box
confidence
bottom-center pixel position px, py
proximity score
```

The proximity formula is:

```text
bottom_score = bottom_y / frame_height
area_score = bounding_box_area / frame_area

proximity_score = 0.75 * bottom_score + 0.25 * area_score
```

The closest frame for a car is the frame where that car has the highest
proximity score. `px, py` is the bottom-center point of the car box, which is
the position used by the proximity calculation.

The video is designed to be self-explanatory:

- **Red border** = tracked car.
- **Green border** = this car is at its closest moment.
- The label shows car ID, timestamp, frame number, and `px, py`.

To reduce cases where two real cars become many IDs, the app uses
`tracker_configs/stable_botsort.yaml` by default. It keeps lost tracks alive
longer, makes weak detections less likely to start new tracks, filters very
short tracks, and reconnects nearby fragments when a car was briefly lost.

## Outputs

After analysis, the app stays on the results screen. Downloading does not reset
the page. Use **Analyze another video** to return to the upload screen.

The closest-frame image folder contains files like:

```text
outputs/car_video_<timestamp>/closest_moments/car_id_3_closest_frame_184.png
```

Each image is the full video frame, not a crop. The selected car is green and
other visible cars are red for context.

## 2. Precision And Evaluation

The app does not train a model. It uses a pretrained YOLO model to detect
vehicles. YOLO confidence is useful, but it is not the same as measured
accuracy.

There are two things to evaluate:

1. **Vehicle detection precision**: whether the detected object is really a car.
2. **Closest-frame correctness**: whether the chosen frame is really the closest
   visible moment for that specific car ID.

Detection precision can be evaluated by manually labeling sample frames from
`car_video` and comparing YOLO predictions to the labels. A prediction is counted
as correct when it overlaps the human label enough, usually using IoU:

```text
IoU = overlap area / combined area
```

Useful detection metrics are:

- Precision
- Recall
- F1
- Mean IoU
- False positives
- False negatives

Closest-frame quality can be evaluated by manually marking the closest frame for
some car IDs and comparing it with the app result:

```text
closest_frame_error = abs(predicted_closest_frame - human_closest_frame)
closest_time_error = closest_frame_error / FPS
```

In normal use, the app reports YOLO confidence and proximity score. Those values
are reliability signals, but formal precision requires human-labeled comparison.

## 3. Where It Works Great And Where It Works Less

The app works well when:

- the camera is fixed,
- lighting is clear,
- cars are visible,
- cars are not heavily blocked,
- cars move toward the lower part of the image as they approach the camera,
- the video has enough frames for the tracker and stitching step to keep stable IDs.

The app works less well when:

- the camera moves or zooms,
- the video is dark, rainy, blurry, or has glare,
- cars overlap or hide each other,
- a car is visible for only a very short time,
- the tracker loses a car and gives it a new ID,
- two cars cross very close to each other and the stitching logic connects the wrong fragments,
- the camera angle does not match the assumption that lower in the image means closer,
- a large far vehicle looks visually bigger than a small closer vehicle.

The most important limitation is that this is an image-based proximity estimate.
It does not calculate physical distance in meters.

## 4. If I Had One Extra Hour

I would add a simple calibration step where the user marks the near-camera area
or direction in the first frame.

This would improve the project because not every camera angle has the same
geometry. Some videos may have cars approaching the bottom-left corner, the
bottom-right corner, or a specific road lane. A calibration step would make the
proximity score adapt to the actual camera view instead of always assuming the
whole bottom of the image is closest.

That improvement would make the app more reliable for real AI-company street
camera work, where each camera can have a different perspective.
