# Traffic Event Detection

## Existing Solutions

| No. | Author(s) / Year | Project / Article Title | Application / Field | Used Technologies | Methodology / Approach | Results | Limitations | Additional Comments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | B. Shyamala Gowri, Harini Harisitha S, Abishek Kanna M, Amirthavarshini N S / 2025 | You Only Look Once Version 8 (YOLOv8)-Driven Emergency Vehicle Detection and Graph Neural Networks (GNNs) based Traffic Signal Prioritization | Traffic Management System in case of emergency | Dashcams, drones and surveillance cameras are used to acquire data. The YOLOv8 (You Only Look Once) algorithm is used for object detection and GNN (Graph Neural Network)-based learning to dynamically adjust traffic signals. | The YOLOv8 algorithm is trained to detect emergency vehicles, DeepSORT tracks objects in real time across multiple frames and TensorRT and ONNX Runtime are used to optimize latency. GNNs analyze traffic flows and adjust traffic signals to prioritize emergency vehicles. | 40% reduction in emergency vehicle response time and 35% improvement in traffic flow, alongside 94.1% detection accuracy. | The cost for integration into existing infrastructure may be substantial and the solution has not been tested in real urban traffic as of yet. | The solution presented in this article uses the YOLO algorithm, the same algorithm family used in our project. The information detected using this method can be adapted to detect accidents and other events. |
| 2 | Hilman Taris Muttaqin, Ema Rachmawati, Edward Ferdian / 2024 | Toward End-to-End Detection for Traffic Accidents from CCTV Footage | Traffic Accidents Detection | CCTV recordings, roleplay using games and the MSCOCO Vehicle dataset provide training data for the DETR (Detection Transformer) algorithm. The AI training has been done using an Nvidia V100 / T4 GPU. | DETR is based on the concepts of end-to-end object detection, which combines spatial and contextual information, in order to generate better predictions for object class and location. The algorithm has multiple components: the backbone extracts features from the input image, the encoder separates objects in the image, the decoder identifies up to 100 objects simultaneously, the prediction heads predict an object's class, coordinates and the box's dimensions, before the items are compared against the ground truth. | Although the DETR algorithm (with Non-Maximum Suppression) has the lowest Average Precision (AP) when compared to Faster R-CNN and YOLOv3, it has the lowest detection of false negatives (vehicles) and false positives (accidents) out of these three. | This study only detects accidents in vehicles that have four or more wheels and only using footage from outside the viewpoint of the vehicle. | This article addresses the same problem that we are trying to solve, using a different algorithm than the one we use. |
| 3 | Rekha R. Nair, Tina Babu, Kishore S., Novy Jacob, Kalidasan A. S. / 2025 | Automated Traffic Signal Violation Detection and Real-Time Notification System for Enhanced Road Safety | Traffic Violation and Accident Detection | CCTV cameras are used for data collection. GPS provides the location and messaging applications and automatted phone calls are used to notify the authorities. | Firstly, the algorithm separates the foreground from the background, then it sets two offset lines and one threshold line. Once an object passes those lines, it is detected as an accident or violation. Lastly, the information regarding the event is sent to the authorities. | The authors claim that their model effectively identifies incidents in real time and notifies the relevant authorities, but they do not provide any statistics to prove its efficiency. | Some objects were not detected when MOG2 (Mixture of Gaussians) was used. The article does not provide any quantifiable data to prove their claims and does not say how the model differentiates an accident from a traffic violation. | This article illustrates how a system like ours (that detects accidents and other events) may be useful in real-life scenarios. The authors could have provided more data, such as the accuracy of the identification process. |
| 4 | Hadi Ghahremannezhad, Hang Shi, Chengjun Liu / 2023 | Object Detection in Traffic Videos: A Survey | Object Detection | Traffic cameras, motion-based methods (Frame Differencing, Optical Flow, Background Modeling) and appearance-based methods (Methods Based on Handcrafted Features, Methods Based on CNNs - Convolutional Neural Networks and Methods Based on Transformers) | This article classifies different object detection models and algorithms, such as Locating Objects Based on Hand-Crafted Features, Region-based CNN and YOLO. | This article is a survey that states the advantages and disadvantages of some popular object detection methods. The results vary from method to method. One of the best algorithms for real-time detection is the YOLO algorithm. | Motion-based methods are less suited for applications that use non-stationary cameras, they fail to detect moving objects after those objects stop and are sensitive to weather and illumination changes. Meanwhile, appearance-based methods could detect a high number of false positives, some of them have a low processing speed and they require a large dataset for training. | Although it is only a survey, this article provides an extensive overview of the methods used for object detection, which helped us choose a method that is suitable for our project. |
| 5 | Sarvesh Shirulkar, Rishabhdev Makode, Richa Khandelwal / 2025 | Adaptive Traffic Signal Management Using Real-Time Vehicle Detection and Tracking | Adaptive Traffic Signal Management | The dataset consists of CCTV footage and Shutterstock videos. The YOLO algorithm is used to detect vehicles. | The YOLO algorithm is used to detect vehicles, such as cars, motorcycles and trucks. The detection area is defined using bounding boxes and excludes irrelevant areas, in order to minimize the number of false positives. Every vehicle type is assigned a certain weight, called a PCU (Passenger Car Unit), based on its size. The green signal duration is calculated using the following formula: G = B + (P x E), where B = Base Time, P = Total PCU count, E = Extra time per PCU. Interconnection logic is also applied to coordinate signals for adjacent lanes. | This method improves the overall efficiency by about 10% when compared to traditional traffic signal systems. The cycle time was reduced from 120 to 107 seconds during a simulation. The system also proved to be most effective for high-density areas, reducing the waiting time by up to 40%. | The authors claim to have used a diverse set of traffic conditions, but the dataset is not standardized. The algorithm does not always detect objects that are partially or fully covered by other vehicles. Moreover, the system is affected by adverse weather conditions. These problems could be overcome by including LiDAR or radar sensors to supplement vision-based detection. The system was only simulated and not tested in real-life conditions. | The solution presented in this article uses the YOLO algorithm, the same algorithm family used in our project. The authors mention that this method could be adapted to detect accidents and other events. |

## Project Architecture

The system is a modular pipeline for detecting accidents and other traffic events in footage from fixed highway cameras, built on the A9 dataset (TUMTraf). A YOLOv8 model detects vehicles and an extra `accident` class; on top of it, a tracker follows every vehicle, its speed is estimated, and a set of rules detects traffic events. The final accident verdict combines the YOLO detections with the rules.

### Modular Diagram
![Modular_Diagram](Modular_diagram.png)

| # | Module | What it does | Where |
| --- | --- | --- | --- |
| 1 | Dataset A9 | Fixed-camera TUMTraf sets: `R0_S0` (contains the accident), `R0_S2` and `R1_S2` (no accidents, used as negative examples) | Google Drive / Colab |
| 2 | Loading and preprocessing | The TUMTraf dev-kit (patched) converts the A9 labels to YOLO format; the `accident` class is added by heuristic rules | `Yolov8_training.ipynb`, section 5 |
| 3 | YOLO training | YOLOv8s (COCO-pretrained), 50 epochs, `imgsz=960`, time-based split. Extra data (Roboflow, TUMTraf Event) goes to the training set only; vehicles in the Roboflow images are pseudo-labeled with a COCO-pretrained YOLOv8x | `Yolov8_training.ipynb`, sections 6-7 → `best.pt` |
| 3b | Retraining | Fine-tunes `best.pt` on Roboflow accident images only (30 epochs, low learning rate, first 10 layers frozen) | `YOLOv8_retrain.ipynb` → `best_retrain.pt` |
| 4 | Vehicle and accident detection | Detects the 11 object classes and the `accident` class in each frame | all `main_*.py` scripts |
| 5 | Multi-object tracking | ByteTrack (or BoT-SORT) gives every vehicle an ID across frames; the tracker is reset at every scene cut | `main_traffic.py` |
| 6 | Speed and trajectory features | Speed (km/h), acceleration (m/s²) and direction for every track, from a ground-plane camera model calibrated automatically | `main_traffic.py` |
| 7 | Event detection | Stopped vehicle, hard braking, congestion, wrong way, collisions | `main_traffic.py` |
| 8 | Accident fusion | Combines YOLO, collisions and stop rules into one score: `accident` / `possible_accident` / rejected | `main_traffic.py` |
| 9 | Outputs and evaluation | Annotated images and videos, CSV/JSON files, mAP and confusion matrices | `Output/`, `YOLOv8/Results/` |

## Folder Structure

```
Traffic_Event_Detection-main/
├── main_single_frame.py         # one image -> detected objects + accident verdict
├── main_frames.py               # many frames -> accident events over time (YOLO only)
├── main_traffic.py              # many frames -> tracking, speeds, traffic events, fused accident verdict
├── video2img_converter.py       # videos from Data/videos -> frames in an A9-like structure
├── Modular_diagram.png
├── README.md
├── YOLOv8/
│   ├── Yolov8_training.ipynb    # A9 conversion, accident labels, training, validation, test pipeline (Colab)
│   ├── YOLOv8_retrain.ipynb     # fine-tuning on Roboflow accident data (Colab)
│   ├── best.pt                  # weights from Yolov8_training
│   ├── best_retrain.pt          # weights from YOLOv8_retrain
│   └── Results/                 # training curves and confusion matrices (*_RETRAIN = retrained model)
├── Data/
│   ├── videos/                  # input videos for video2img_converter.py (video3.mp4, video_bike.mp4)
│   └── yolo_frames/val/images/  # a few test images for main_single_frame.py
├── Documentation/
│   ├── Existing_Solutions.pdf
│   ├── Technologies_and_Hardware.pdf
│   └── images/                  # result screenshots used in this README
├── Intermediate_Presentation/   # intermediate presentation (pptx, pdf) and Demo.mp4
├── Final_Presentation/          # Traffic Event Detection V1.pdf
└── Output/                      # created when the scripts run
    ├── output_single_frame/
    ├── output_frames/
    └── output_traffic/
```

## Installation

```bash
pip install ultralytics opencv-python numpy
```

`ultralytics` installs PyTorch. A GPU is used automatically if available (FP16); otherwise the scripts run on the CPU. **Run all scripts from the root of the repository**, because `main_traffic.py` imports `main_frames.py` and the default paths are relative to the root.

## Usage

### `main_single_frame.py`: one image

Detects the objects in one image and says whether there is an accident.

```bash
python main_single_frame.py --folder Data/yolo_frames/val/images --weights YOLOv8/best.pt          # random image from the folder
python main_single_frame.py --image Data/yolo_frames/val/images/img.png --weights YOLOv8/best.pt
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--image` / `--folder` | (one is required) | one image, or a folder from which a random image is picked |
| `--weights` | `best.pt` | model weights (`YOLOv8/best.pt` or `YOLOv8/best_retrain.pt`) |
| `--conf` | 0.25 | general detection threshold |
| `--acc-conf` | 0.35 | threshold for the `accident` class |
| `--imgsz` | 960 | inference size |
| `--out` | `Output/output_single_frame/result.jpg` | annotated image |

It prints the detected objects and `ACCIDENT DETECTED (confidence ...)` or `No accident detected.` In the saved image the red box is the accident and the green boxes are the other objects.

### `video2img_converter.py`: videos to frames

Extracts frames from every video (`.mp4`, `.avi`, `.mov`, `.mkv`) found in `Data/videos`, one frame every 0.1 s.

```bash
python video2img_converter.py
```

It takes no arguments. The frames of `Data/videos/<name>.mp4` are written to `Data/videos/<name>/_images/camera/`, named like the A9 frames (`<seconds>_<nanoseconds>_camera.png`), so that `main_frames.py` and `main_traffic.py` can read the time of each frame from its file name. Each video becomes one sequence:

```bash
python video2img_converter.py
python main_traffic.py --folder Data/videos --weights YOLOv8/best.pt
```

### `main_frames.py`: accident detection over many frames (YOLO only)

Runs YOLO on every frame and reports when an accident happens.

```bash
python main_frames.py --folder Data/yolo_frames/val/video_frames --weights YOLOv8/best.pt
python main_frames.py --folder Data/yolo_frames/val/video_frames --weights YOLOv8/best.pt --acc-conf 0.4 --min-frames 5
python main_frames.py --folder Data/yolo_frames/val/video_frames --weights YOLOv8/best.pt --video --fps 25 --stride 2 --batch 2
```

`Data/yolo_frames/val/video_frames` is not in the repository; put your frames there (e.g. extracted A9 sequences), or point `--folder` to `Data/videos` after running `video2img_converter.py`. Every sub-folder that contains images is processed as a separate sequence. Frames are sorted by the timestamp in their name, or by natural order if the names have no timestamp.

| Argument | Default | Meaning |
| --- | --- | --- |
| `--folder` | (required) | folder with frames; every sub-folder is one sequence |
| `--weights` | `best.pt` | model weights |
| `--conf` / `--acc-conf` | 0.25 / 0.35 | general threshold / `accident` threshold |
| `--imgsz` | 960 | inference size |
| `--min-frames` | 3 | accident frames in a row needed for the verdict |
| `--max-gap` | 1 | missed frames tolerated inside a run |
| `--margin` | 0.10 | how close a vehicle must be to the accident box to count as involved |
| `--batch` | 4 | images processed at once (lower = less RAM) |
| `--stride` | 1 | process every N-th frame |
| `--fps` | 30 | used for time only when file names have no timestamp |
| `--device` | automatic | e.g. `cpu` or `0` |
| `--save-all` | off | save every annotated frame, not only those with an accident |
| `--video` | off | write one annotated mp4 per sequence |
| `--out` | `Output/output_frames` | output folder |

Outputs: annotated frames with an accident in `<out>/<sequence>/`, optional `<out>/<sequence>.mp4`, and `<out>/detections.csv` (sequence, frame, time, confidence, number of involved vehicles, box). The console shows each accident event (first and last frame, time, peak confidence) and a summary per sequence.

### `main_traffic.py`: full pipeline (tracking, events, fused accident verdict)

```bash
python main_traffic.py --folder Data/yolo_frames/val/video_frames --weights YOLOv8/best.pt
```

Only three arguments are on the command line: `--folder` (required), `--weights` (default `best.pt`) and `--out` (default `Output/output_traffic`). Every other parameter (tracker, thresholds, accident mode, video, colours) is set in the `TUNING` and `COLORS` dictionaries at the top of the file.

Outputs in `--out`:

| File | Content |
| --- | --- |
| `events.csv`, `events.json` | every detected event: sequence, shot, type, track IDs, start/end time and frame, score, details |
| `accident_candidates.csv` | every accident candidate, including rejected ones, with its sources, score and the parts of the score |
| `tracks.csv` | every tracked vehicle in every frame: class, position, speed, whether the speed is reliable, acceleration |
| `<sequence>/*.jpg` | annotated frames that are part of an event (all frames if `save_all=True`) |
| `<sequence>.mp4` | annotated video (`video=True` by default) |

Box colours: green = ordinary vehicle, blue = vehicle in a traffic event, orange = vehicle involved in an accident, red = accident box. The label above each vehicle shows class, confidence, speed and the event name; a speed with `~` in front is too noisy and is not used by the rules.

## What Is an Accident in the Training Data

The `accident` class is a **heuristic label** derived from the A9 annotations, not a ground-truth annotation. The rules are in section 5 of `YOLOv8/Yolov8_training.ipynb`.

- **Contact:** two objects whose 3D boxes (top view, rotated by `rotationYaw`) intersect. A truck and its own trailer do not count.
- **Start:** the first frame where the contact lasts at least `MIN_CONTACT_FRAMES` (3) consecutive frames. Earlier frames have no accident label.
- **Label:** from then on, the `accident` box is the **union of the 2D boxes of the involved vehicles**, so it is larger than a single car.
- **Sets without 3D boxes (R0):** the vehicles that stopped first on the roadway are the involved ones. A group counts as an accident if at least `MIN_CUES` (2) cues hold: abnormal pose, sudden stop, several early stops, traffic stopped behind, overlap at the stop.

YOLOv8s then learns `accident` as the 12th class, next to `car`, `truck`, `trailer`, `van`, `motorcycle`, `bus`, `pedestrian`, `bicycle`, `emergency_vehicle`, `other` and `license_plate_location`.

## Event Detection Rules

### Accident verdict from YOLO only (`main_single_frame.py`, `main_frames.py`)

1. A frame is an accident frame if YOLO gives at least one `accident` box with confidence ≥ `--acc-conf`.
2. The accident box is expanded to cover the vehicles that touch it or are within `--margin` × the box size of it. If the expanded box would cover more than half of the image, the original box is kept.
3. **Single frame:** an accident frame is a positive verdict.
4. **Many frames:** accident frames are chained into runs, tolerating `--max-gap` missed frames. A run is an accident event only if it has at least `--min-frames` accident frames, because one frame alone is not reliable (see [Missed accidents](#missed-accidents)).

### Full pipeline (`main_traffic.py`)

#### 1. Shots and tracking
The frames of a sequence are split into **shots** (camera cuts in a video compilation). A new shot starts when the mean absolute difference between two consecutive frames (downscaled to 64×36 grey) is above 25, when the histogram correlation is below 0.5 and the difference is above 12.5, or when there is a gap of more than 1 s between frame timestamps. The tracker (ByteTrack by default) is reset at every shot, and every shot is analysed separately.

Tracks shorter than 8 detections are ignored, and tracks with a mean confidence below 0.45 (e.g. a tree detected as a car) are not used by the rules.

#### 2. Speed estimation
- **Calibrated shots:** for cars and vans, the box height grows linearly with how low the box is in the image. A line fitted to these points gives the horizon and the camera height (assuming a vehicle height of 1.5 m and a 70° field of view). With these, every position is projected on the road plane and the speed is computed in km/h over a 0.8 s window. A shot needs at least 40 good detections and a clean fit (R² ≥ 0.6, camera height between 3 and 40 m), otherwise it is uncalibrated.
- **Uncalibrated shots:** the speed is approximated from the movement measured in box sizes, assuming one box size ≈ 2.2 m.
- Positions are smoothed with a median filter, and the expected error of every speed is estimated. Speeds with an error above 2.5 km/h are marked as unreliable and are ignored by the rules.

#### 3. Traffic events

| Event | Rule |
| --- | --- |
| **Congestion** | at least 6 vehicles with a reliable speed and a median speed below 12 km/h, for at least 3 s. Only the vehicles that are slow in that interval are reported, and there must be at least 6 of them. |
| **Stopped vehicle** | the vehicle moved (≥ 0.5 box diagonals per second), then stayed still (< 0.1 diagonals per second) for at least 2 s, while the traffic around it keeps moving: within 8 box diagonals, at least half of the neighbour observations (and at least 3) are moving. A stop during congestion is not reported (it is a queue or a red light). With no neighbours at all, the stop must last at least 4 s. |
| **Hard braking** | deceleration stronger than 4 m/s² for at least 0.3 s, from a speed of at least 10 km/h, ending at no more than half of the previous peak speed. It is ignored during congestion and when at least 60% of the other vehicles (minimum 3) are braking at the same time. |
| **Wrong way** | off by default (`auto_wrong_way=False`), because it is unreliable on two-way roads. When on: the dominant direction of the traffic is computed from all moving vehicles; a vehicle moving at ≥ 10 km/h against it (cosine < -0.5) for at least 1.5 s and at least 3 box sizes is reported. |

A traffic event whose vehicle is also part of a confirmed accident (from 3 s before to 10 s after it) is marked `(part of accident)`.

#### 4. Accident evidence
Three independent sources produce accident candidates:

- **YOLO:** runs of frames with an `accident` box (threshold `acc_conf=0.30`, lower than in the other scripts because the fusion makes the final call). The involved vehicles are those whose centre is inside the accident box.
- **Contact (collision):** the 2D boxes of two tracks overlap by at least 15% of the smaller box for at least 0.3 s (truck + trailer is excluded). Both vehicles must have a reliable speed before the contact, and at least one that was moving (≥ 10 km/h) must stop (< 3 km/h) or slow down to 40% of its previous speed after it. The collision is *strong* if both vehicles drop or both stop.
- **Stop rules** (2D port of the training notebook rules): vehicles that moved and then stayed still until the end of their track are grouped if they are close to each other (closer than 2.5 × their mean diagonal). For every group four cues are checked:
  - *abrupt stop:* the vehicle stopped less than 1 s after its last movement;
  - *several stopped early:* at least 2 vehicles stopped within 2 s of the onset;
  - *traffic stopped behind:* at least one vehicle stopped later;
  - *overlap at stop:* the box of a stopped vehicle overlaps a partner (≥ 35%) for at least 3 frames around the moment it stops.

#### 5. Fusion and score
Candidates that overlap in time (with a 2 s tolerance) and share at least one vehicle are merged into one candidate. Its score is the sum of the following parts, clipped to [0, 1]:

| Part | Value |
| --- | --- |
| YOLO | up to +0.50: 0.5 × min(1, n / (2 × min_frames)) × min(1, peak / 0.6), where n is the number of YOLO accident frames and peak the best confidence |
| contact | +0.25 (+0.05 if strong) |
| overlap at stop | +0.30 |
| abrupt stop / several stopped early / traffic stopped behind | +0.10 each |
| speed drop of an involved vehicle | +0.15 |
| at least 2 involved vehicles halted after the onset | +0.10 |
| almost everybody stopped (≥ 60% of at least 4 tracks, no overlap cue) | -0.20 (red light or jam, not a crash) |
| YOLO only, during congestion | -0.15 |
| YOLO only, fewer than 2 involved vehicles | -0.10 |

Score ≥ 0.60 → **accident**, score ≥ 0.35 → **possible accident**, otherwise rejected (still written to `accident_candidates.csv`). With `accident_mode='yolo'` the fusion is skipped and only the YOLO runs with at least `min_frames` frames are used, for comparison.

The verdict of each shot is `ACCIDENT`, `POSSIBLE ACCIDENT` or `no accident`, printed in the summary together with the other events found.

## Evaluation

- **Split:** time-based and common to all cameras of a set (each phase is divided into 10 time blocks; blocks 5 and 10 go to validation), so almost identical neighbouring frames do not leak between train and validation. Accident frames in the training set are repeated twice.
- **Validation:** A9 only. Metrics are mAP and the confusion matrix (`YOLOv8/Results/`).
- **Results (`best.pt`, A9 validation):** mAP50 is approximately 0.97 and mAP50-95 approximately 0.84. In the normalized confusion matrix, 86% of the `accident` boxes are detected as `accident`.
- **Retrained model (`best_retrain.pt`):** validated on a holdout of the Roboflow images, not on A9; its plots are the `*_RETRAIN.png` files in `YOLOv8/Results/`.

> The validation split comes from the same scenes as the training split, so these numbers are optimistic. Qualitative tests on unseen footage (below) are the more honest check.

![Training curves](YOLOv8/Results/graph.png)
![Confusion matrix](YOLOv8/Results/confusion_matrix.png)

## Examples

### Correctly detected
The red box is the `accident` class (confidence 0.50-0.58), the green boxes are vehicles. It works for a simple collision and for a multi-vehicle pile-up in fog. On the pile-up, two overlapping accident boxes appear, but the verdict is still correct.

![Correct detections](Documentation/images/rezultate_bune.png)

### Missed accidents
Vehicles are detected (green boxes), but no `accident` box appears. These frames come from footage that differs from the A9 training domain (camera angle, night, external video compilations). The same intersection (orange car and dark SUV) is detected in one frame and missed in another, so a single frame is not reliable. This is why the verdict over many frames requires several consecutive detections, and why `main_traffic.py` adds evidence from tracking and speeds.

![Missed accidents](Documentation/images/rezultate_rele.png)

## Limitations and Future Work

- Only one accident event in A9 (about 309 frames), so the model has seen few accident scenes.
- The accident labels are heuristic, not ground truth.
- Rare classes (bus, pedestrian, bicycle) are barely represented.
- Speeds come from a single camera with an assumed field of view and vehicle height, so they are approximate, especially in uncalibrated shots.
- Wrong-way detection needs a single dominant direction and is off by default; lane polygons or a homography per camera would make it (and the speeds) more reliable.
- The event thresholds were tuned by hand on a few sequences and were not evaluated quantitatively.
- Next steps: more accident data with pseudo-labeling, per-camera scene configuration (lanes, homography), and a labelled test set for the traffic events.
