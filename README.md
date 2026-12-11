# Railway Obstacle Detection: Leakage Audit, YOLO / Faster R-CNN Comparison and Rail-Corridor Distance Estimation

Code for the paper **"Railway Obstacle Detection with YOLO, Faster R-CNN and Rail-Corridor Distance Estimation"**
by Ekram Mokhtar and Hamzah Luqman (King Fahd University of Petroleum and Minerals, KFUPM, Saudi Arabia).

The work has three parts:

1. **Leakage audit.** Two public Roboflow railway datasets (1,552 images and 619 images) are checked for near-duplicate images shared between the training, validation and test splits, and rebuilt with a group-aware split.
2. **Detector comparison.** YOLOv8 and YOLO11 (nano and small) and Faster R-CNN backbones are compared under the same protocols.
3. **Rail-corridor distance module.** A classical pipeline (CLAHE, Canny, Hough lines, fallback trapezoid) decides whether a detected object is inside the track corridor and gives an approximate distance from the gauge width.

## Repository contents

| Path | Purpose |
|---|---|
| `check_railway_split.py` | Leakage check of an existing split: perceptual-hash (pHash) siblings across splits and shared source keys. |
| `create_leak_free_split.py` | Builds the group-aware split of the 1,552-image dataset (Protocol D): pHash and source-key groups are merged with union-find, and whole groups go to train, validation or test. |
| `create_leak_free_split_v2.py` | Same idea with a rotation-invariant hash (eight orientations, each with and without mirroring) to reduce residual leakage. The detectors were not re-run on this split. |
| `create_leak_free_split_6cls.py` | Group-aware split for the six-class, 619-image dataset. |
| `YOLOV8&11n/`, `YOLOV8&11s/` | YOLOv8 and YOLO11 nano and small training and evaluation files. |
| `RCNN MODELS/` | Faster R-CNN backbone comparison (ResNet-50, MobileNetV2, EfficientNetV2-B0). |
| `rail_corridor_distance_work.py` | Rail-corridor module: corridor detection, in-corridor decision and distance estimate. |
| `best.pt` | Trained detector weights used by the corridor module. |

## Requirements

- Python 3.9 or newer
- `ultralytics`, `torch`, `torchvision`, `opencv-python`, `numpy`, `Pillow`, `imagehash`

```bash
pip install ultralytics torch torchvision opencv-python numpy Pillow imagehash
```

## Datasets

The images come from public Roboflow datasets and are not redistributed here. Download them in YOLO format and place them as:

```
dataset/
  images/   all images
  labels/   matching YOLO .txt label files
```

The Roboflow file names contain a `.rf.<hash>` suffix. The text before it is the source key, which the leakage scripts use to link augmented copies of the same photo.

## Usage

Each split script has a configuration block at the top (input folders, output folder, pHash threshold, seed) that you can edit before running.

```bash
# 1. Check the leakage of a split
python check_railway_split.py

# 2. Build a group-aware split (Protocol D, 1,552 images)
python create_leak_free_split.py

# 3. Rotation-invariant version
python create_leak_free_split_v2.py

# 4. Six-class dataset (619 images)
python create_leak_free_split_6cls.py

# 5. Rail-corridor module
python rail_corridor_distance_work.py
```

Each split script tries many seeds and keeps the one whose split is closest to 70 / 15 / 15. The paper's numbers (Protocol D: 88 groups, 1,105 / 206 / 241 images, seed 130; v2: 67 groups, 1,107 / 215 / 230 images, seed 349) depend on the dataset version downloaded, so re-running on a different download may give different counts.

## Main findings

- Under pHash grouping, 88.1% of test images have a sibling in the training set, so earlier split scores are optimistic.
- On the merged pHash and source-key split, a rotation-invariant check still finds a training copy for 3.3% of the test images. The v2 script lowers this to about 0.4% by an independent check.
- On the Faster R-CNN comparison (run on a split that still leaks), MobileNetV2 matches ResNet-50 in AP@0.5:0.95 with about a third of the parameters.

## Limitations

- Distances in image mode are nominal units, not metres. The camera height is unknown (public footage), the focal length is estimated at 1,070 px, and the module is not validated against measured distances.
- The corridor module can draw duplicate boxes and false detections, and it uses a fixed fallback trapezoid when the rails are not found.
- All results come from a single seed, with no confidence intervals.
- The detectors were not re-run on the v2 split.
- Latency was measured on a Tesla T4 GPU only. The target embedded board is the NVIDIA Jetson Orin Nano Developer Kit, and it has not been measured.

## Citation

If you use this code, please cite the paper (title and authors above). Add the venue and year here once the paper is published.

## Contact

- Ekram Mokhtar: g202525590@kfupm.edu.sa
