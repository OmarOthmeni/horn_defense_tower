# Data, labelling, training, and Hailo-8L deployment

## 1. Classes

| id | name | why |
|---|---|---|
| 0 | `vespa_velutina` | the target |
| 1 | `apis_mellifera` | must **never** be hit; also the most frequent object |
| 2 | `vespa_crabro` | native European hornet, looks similar, **not a target** |
| 3 | `other_insect` | wasps, flies, etc. |

The class that matters most for safety is the **confusion between 0 and 2**. Track it separately in every evaluation.

## 2. What data you need (and why public data isn't enough)

Public sets are mostly side-view photos of hornets on bait stations or flowers. Your camera looks **straight down from ~30–60 cm at insects in flight**, with short exposure, against the hive or the ground. That is a different domain. Use public data to bootstrap, then retrain on your own footage.

Bootstrap sources (check each licence before use; non-commercial licences are fine for a university project):
- VespAI (Univ. Exeter, *Communications Biology* 2024). Code and validation data are at `github.com/andrw3000/vespai`, CC BY-NC-SA 4.0, with 3,302 labelled images of V. velutina / V. crabro / other insects.
- Roboflow Universe has many YOLO-format sets. Search "Vespa velutina", "asian hornet", "bees and hornets", "vespa crabro". Export as *YOLOv8* and pass them to `scripts/prepare_dataset.py` (extend `CLASS_MAP` with their class names).
- iNaturalist research-grade photos are good for crabro vs velutina appearance, but they're side views.

Own data plan:
1. Mount the final camera rig on the hive **before** building the laser part. Run `scripts/collect_data.py --stereo --every 600` from August to October.
2. Pre-label with the bootstrap model, then correct the labels in CVAT / Label Studio / Roboflow. Boxes go around the **body plus the blurred wings, consistently**. The mono depth model depends on consistent box size.
3. Target at least 2,000 hornet instances and 5,000 bee instances from your viewpoint, plus several thousand empty frames (negatives).
4. Split **by recording day**, not by random frame (`--val-groups`). Consecutive frames are near-duplicates.
5. From the stereo pairs, fit the real `BODY_LENGTH_M` (box length vs true depth) used by mono mode.

## 3. Training (on a PC/GPU, not the Pi)

```bash
pip install ultralytics
python scripts/prepare_dataset.py --src <dirs...> --out data/yolo
yolo detect train model=yolov8n.pt data=data/yolo/data.yaml imgsz=640 epochs=150 batch=32 \
     degrees=180 flipud=0.5 fliplr=0.5 mosaic=1.0 scale=0.5   # top-down view: any rotation is valid
yolo detect val model=runs/detect/train/weights/best.pt data=data/yolo/data.yaml split=test
yolo export model=runs/detect/train/weights/best.pt format=onnx opset=11 imgsz=640
```

Notes:
- `yolov8n` / `yolov8s` (or YOLO11n/s) at 640 are well supported by the Hailo model zoo. At 1536 px wide and ~40 cm, a hornet is ~70 px long. After downscaling to 640 it is ~30 px, which is fine. If you need more range, run 2 tiles of 864×864 instead of one downscaled frame.
- Report per-class precision and recall **and** the velutina→crabro / velutina→bee confusion rate on the test split.

## 4. Compile for the Hailo-8L (x86 Linux PC with the Hailo Dataflow Compiler)

The DFC and model zoo come from the Hailo Developer Zone (free account). Roughly:

```bash
hailomz compile yolov8n --ckpt best.onnx --hw-arch hailo8l \
        --calib-path data/yolo/images/train --classes 4
# -> yolov8n.hef ; copy to the Pi as models/hornet_yolov8n_h8l.hef
```

Use ~500–1,000 **of your own field images** for calibration (quantization). Check the exact flags against the DFC/model-zoo version you install, because they change between releases. `hailo-ai/hailo-rpi5-examples` on GitHub shows the end-to-end retraining flow for the Pi.

On the Pi (Raspberry Pi OS Bookworm or later, 64-bit):

```bash
sudo apt install hailo-all            # HailoRT + driver + python bindings
hailortcli fw-control identify        # should list HAILO8L
hailortcli benchmark models/hornet_yolov8n_h8l.hef
```

## 5. Evaluating the full chain offline

Record clips, then replay them through the real pipeline without hardware:

```bash
python -m hornet_defense.app --source clip.mp4 --show   # laser/steering default to "log"
```

`runs/<date>/events.csv` logs every decision with its reason (why it did or did not fire).
