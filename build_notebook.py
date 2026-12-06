"""Build a short, lecture-style executable notebook."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md('''# MILESTONE #2 — YOLOv8 Quick Demo
IE7615 · Mixed grid + random placement · Custom detection of 20 object IDs

This notebook follows **Lecture 3 / YOLO - Quick Demo.ipynb**, especially sections
2–3: `YOLO`, `train`, `val`, `result.plot()` and `result.boxes`.
The new part is concatenating randomly selected single-object pictures and writing YOLO labels.

**Annotation convention:** object bounding boxes are proposed by Grounding DINO using the
known class name, with visual review and saved corrections. They are not exhaustive manual
ground truth; scores measure agreement with these reference boxes. Some source pictures also contain background objects;
the supplied folder ID is the target, not every visible background object.
''')
code('''from pathlib import Path
import json, shutil, copy, hashlib
import torch, cv2, pandas as pd, matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path.cwd()
assert (ROOT / "prepare_dataset.py").exists(), "Open this notebook from milestone2_2"
DEMO = ROOT.parents[1] / "LECTURE3/IE7615 Lecture 3 - YOLO Quick Demo-1/IE7615 Lecture 3 - YOLO Quick Demo"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DATA = str(ROOT / "dataset/data.yaml")
WEIGHTS = ROOT / "yolov8n.pt"
if not WEIGHTS.exists():
    shutil.copy2(DEMO / "yolov8n.pt", WEIGHTS)
print("device:", DEVICE)

# Lecture result.plot(), with short IDs so labels remain readable.
def plot_result(result):
    display_result = copy.copy(result)
    display_result.names = {k: v.split()[0] for k, v in result.names.items()}
    return display_result.plot()

def show(result, ax=None, title=""):
    if ax is None:
        ax = plt.subplots(figsize=(8, 6))[1]
    ax.imshow(plot_result(result)[:, :, ::-1])
    ax.set_title(title, fontsize=10)
    ax.axis("off")''')
md('''## 1. Generate training and testing data
Each 640 × 640 image combines 3–9 resized single-object pictures.
Every split contains 20% 2×2 grids, 15% 2×3 grids, 15% 3×3 grids and
50% randomly sized, randomly placed non-overlapping patches. Source aspect ratios
are preserved; 2×3 grids use centered square patches inside rectangular cells.
Random placement uses bounded rejection sampling with size reduction on failed packing;
it never silently falls back to a grid. The canvas has a randomly chosen neutral gray.
Classes, source pictures and positions are shuffled with seed 7615. The 600 composites
exceed the 100-image requirement. Each image has distinct classes. Per-class instance
counts within each split differ by at most one (the object count is variable).

The helper removes byte-identical duplicates from the sampling pool and splits sources
before concatenation. OBJ002 variants sharing `srcXX` stay in the same split.
Other classes are split by file; unknown related captures may remain correlated.
`prepare_dataset.py` adapts the existing sibling project's data preparation; the model
workflow below is kept explicitly in the lecture's form.

YOLO rows: `class_index center_x center_y width height`, normalized to [0, 1].
For source box (a,b,c,d), resized by scale s and pasted at patch origin (x,y),
the composite box is (s*a+x,s*b+y,s*c+x,s*d+y).
Divide center coordinates and box dimensions by 640.
`class_map.json` maps indices 0–19 back to OBJ IDs.
`source_annotations.json` preserves automatic proposals and `annotation_overrides.json`
preserves visual corrections/exclusions. The teacher is used only to prepare labels;
inference uses the custom-trained YOLOv8 alone.''')
code('''from prepare_dataset import prepare
from verify_dataset import verify
summary = prepare()
verification = verify()
print(Path(DATA).read_text())
display(pd.DataFrame(summary["classes"]))''')
code('''plt.figure(figsize=(16, 8))
plt.imshow(plt.imread(ROOT / "ground_truth_examples.jpg"))
plt.axis("off"); plt.show()''')
md('''## 2. Custom train YOLOv8
As in Lecture 3, start with the supplied COCO-pretrained `yolov8n.pt` and call
`model.train(data=..., epochs=..., imgsz=..., device=...)`.
We use 50 epochs at 640 pixels rather than the lecture's 5-epoch, 320-pixel demonstration,
with batch 16 and early-stopping patience 15. `workers=0` supports Windows notebooks.
Standard YOLO training augmentation is retained. The best checkpoint is chosen on validation.

Saved runs are reused when reopening the notebook; set `RETRAIN=True` for a new training run.
The exact new run path is used by subsequent evaluation cells.''')
code('''RETRAIN = False
run_record = ROOT / "trained_run.json"
saved = json.loads(run_record.read_text()) if run_record.exists() else {}
fingerprint = hashlib.sha256((ROOT / "dataset/manifest.json").read_bytes()).hexdigest()
reuse = saved.get("revision") == "mixed_layout_v1" and saved.get("manifest_sha256") == fingerprint
run = ROOT / saved["run"] if reuse else ROOT / "runs/mixed_yolov8n"
if RETRAIN or not reuse or not (run / "weights/best.pt").exists():
    model = YOLO(str(WEIGHTS))
    model.train(data=DATA, epochs=50, imgsz=640, device=DEVICE,
                batch=16, workers=0, seed=7615, patience=15,
                project=str(ROOT / "runs"), name="mixed_yolov8n", plots=True)
    run = Path(model.trainer.save_dir)
    run_record.write_text(json.dumps({"run": run.relative_to(ROOT).as_posix(),
        "revision": "mixed_layout_v1", "manifest_sha256": fingerprint, "imgsz": 640}, indent=2))
print("results saved in", run)''')
code('''plt.figure(figsize=(16, 8))
plt.imshow(plt.imread(run / "results.png")); plt.axis("off"); plt.show()
fig, axes = plt.subplots(1, 2, figsize=(18, 9))
for ax, f, title in zip(axes, ("val_batch0_labels.jpg", "val_batch0_pred.jpg"),
                        ("ground truth", "predictions")):
    ax.imshow(plt.imread(run / f)); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.show()''')
md('''## 3. Score the trained detector
The lecture reloads `best.pt` and evaluates validation and test splits.
We keep the low evaluation threshold `conf=0.001` for mAP. Test is held out from training
and checkpoint selection. Pixel boxes below use top-left origin: x increases right, y down.
Scores against automatically proposed labels do not establish independently measured
human-ground-truth accuracy or generalization to natural multi-object scenes.''')
code('''trained = YOLO(run / "weights" / "best.pt")
rows = {}
for split in ("val", "test"):
    m = trained.val(data=DATA, split=split, imgsz=640, conf=0.001,
                    device=DEVICE, batch=16, workers=0, plots=True,
                    project=str(ROOT / "runs"), name="mixed_evaluate_" + split)
    rows[split] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                   "precision": float(m.box.mp), "recall": float(m.box.mr)}
(ROOT / "metrics.json").write_text(json.dumps(rows, indent=2))
display(pd.DataFrame(rows).T)

# Predefined layout strata of the SAME test set, not model selection.
layout_metrics = {}
for layout in ("grid_2x2", "grid_2x3", "grid_3x3", "random"):
    m = trained.val(data=str(ROOT / f"dataset/data_{layout}.yaml"), split="test",
                    imgsz=640, conf=0.001, device=DEVICE, batch=16, workers=0,
                    plots=False, project=str(ROOT / "runs"), name="mixed_test_" + layout)
    layout_metrics[layout] = {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
                              "precision": float(m.box.mp), "recall": float(m.box.mr)}
(ROOT / "layout_metrics.json").write_text(json.dumps(layout_metrics, indent=2))
display(pd.DataFrame(layout_metrics).T)''')
md('''## 4. Given an image, return IDs and locations
This is the lecture's `model(image, conf=..., iou=...)` and `for box in result.boxes`
loop. Change `IMAGE` to another image path. Confidence 0.25 and NMS IoU 0.7 are fixed
before looking at test results. Detections may include mistakes or omissions.
The JSON output includes class index, original OBJ ID, confidence and pixel corners.''')
code('''IMAGE = ROOT / "dataset/images/test/test_0000.jpg"
result = trained(IMAGE, imgsz=640, conf=0.25, iou=0.7, device=DEVICE)[0]
show(result, title="Custom YOLOv8: IDs and locations")
plt.show()
detections = []
for box in result.boxes:
    cls = int(box.cls.item())
    corners = [round(float(v),1) for v in box.xyxy[0].cpu().tolist()]
    row = {"class_index": cls, "object_id": result.names[cls].split()[0],
           "confidence": float(box.conf.item()), "xyxy": corners}
    detections.append(row)
    print(f"{row['object_id']:10s} confidence {row['confidence']:.2f}   corners (x1, y1, x2, y2) = {corners}")
out = ROOT / "predictions"; out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "example.jpg"), plot_result(result))
(out / "example.json").write_text(json.dumps(detections, indent=2))''')
code('''test_images = sorted((ROOT / "dataset/images/test").glob("*.jpg"))
manifest = json.loads((ROOT / "dataset/manifest.json").read_text())["test"]
examples = [r for layout in ("grid_2x2", "grid_2x3", "grid_3x3", "random")
            for r in [q for q in manifest if q["layout"] == layout][:2]]
example_names = [Path(r["image"]).name for r in examples]
layout_by_image = {Path(r["image"]).name:r["layout"] for r in manifest}
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
all_predictions = []
for i, result in enumerate(trained.predict(str(ROOT / "dataset/images/test"), stream=True,
                         imgsz=640, conf=0.25, iou=0.7, device=DEVICE, verbose=False)):
    entries = [{"object_id": result.names[int(b.cls.item())].split()[0],
                "class_index": int(b.cls.item()), "confidence": float(b.conf.item()),
                "xyxy": b.xyxy[0].cpu().tolist()} for b in result.boxes]
    name = Path(result.path).name
    all_predictions.append({"image": name, "layout":layout_by_image[name], "detections": entries})
    if name in example_names:
        show(result, axes.flat[example_names.index(name)], title=layout_by_image[name]+" / "+name)
    cv2.imwrite(str(out / name), plot_result(result))
plt.tight_layout(); plt.savefig(ROOT / "prediction_examples.jpg", dpi=140); plt.show()
(ROOT / "test_predictions.json").write_text(json.dumps(all_predictions, indent=2))
print("Saved IDs and pixel locations for", len(all_predictions), "test images")
from summarize_detections import main as summarize
detection_summary = summarize()
display(pd.DataFrame(detection_summary["by_layout"]).T)''')
md('''## Deliverables and limitations
- `dataset/`: 600 images, YOLO annotations and dataset YAML.
- `submission_100.zip`: 100 held-out test composites and labels.
- `runs/mixed_yolov8n*/weights/best.pt`: custom YOLOv8 weights (actual path in `trained_run.json`).
- `metrics.json`, `test_predictions.json`, `predictions/`: scores, IDs, locations and annotated images.

The supplied source IDs define 20 classes. The model learns synthetic mixed-layout compositions.
Reference boxes are automatically proposed with visual corrections and may retain errors.
Natural multi-object photographs, overlapping targets, and all visible background objects are not
covered by this evaluation. Data reuse and related photographs also limit independence.
The earlier 2×2-only result is archived and is not a controlled baseline: both input resolution
and test compositions changed. No accuracy improvement claim is made from that comparison.
''')
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python", "version": "3.12"}}
nbf.write(nb, Path(__file__).with_name("Milestone2_YOLO_Quick_Demo.ipynb"))
