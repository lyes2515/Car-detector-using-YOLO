# Agentic Vehicle Condition Assessment

**YOLOv8 damage detection + a rule-based AI agent that judges a vehicle's exterior condition from photos.**

Academic project, November 2026.
Authors: Ait Kaki Lyes, Lecheb Mohamed Wassim.

---

## Objective

**English.** This project builds an agentic AI system that assesses a vehicle's exterior condition from photos. A YOLOv8 detector finds damage in close-ups of the car, and an agent applies explicit rules to rate it Excellent, Average, Rough or Pretty bad, asking for more photos when the evidence is incomplete.

**Français.** Ce projet conçoit un système d'IA agentique qui évalue l'état extérieur d'un véhicule à partir de photos. Un détecteur YOLOv8 repère les dommages sur des gros plans de la voiture, puis un agent applique des règles explicites pour attribuer le niveau Excellent, Average, Rough ou Pretty bad, et demande des photos supplémentaires si les preuves sont incomplètes.

---

## Table of contents

1. [Key results](#key-results)
2. [How it works](#how-it-works)
3. [Decision rules](#decision-rules)
4. [Repository structure](#repository-structure)
5. [Installation](#installation)
6. [Quick start](#quick-start)
7. [Dataset](#dataset)
8. [Training and evaluation](#training-and-evaluation)
9. [Results in detail](#results-in-detail)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [Configuration reference](#configuration-reference)
13. [Troubleshooting](#troubleshooting)
14. [References and acknowledgements](#references-and-acknowledgements)
15. [License](#license)

---

## Key results

| | |
|---|---|
| Detector | YOLOv8s, 11.1 M parameters, 22.5 MB weights, 4.4 ms per image on a T4 GPU |
| Training data | 2,816 labelled close-up images from CarDD (2,253 train / 563 validation) |
| Damage types | scratch, dent, crack, glass shatter, lamp broken, tire flat |
| Validation mAP50 | **0.690** (precision 0.715, recall 0.684, mAP50-95 0.557) |
| Structural damage (glass, lamp, tire) | mAP50 **0.91 to 0.99** |
| Scratch and dent | mAP50 about **0.53** (recall about 0.47 at the chosen thresholds) |
| Crack | mAP50 0.20, **report-only**, never decides the verdict |
| Condition levels | Excellent, Average, Rough, Pretty bad |

The verdict is produced by explicit, testable rules, not by a neural network. The scratch and dent results mean that "Excellent" really means "no damage detected". See [Limitations](#limitations).

---

## How it works

```
 User photos                 YOLOv8s                 Aggregation              Rule engine          Verdict + report
 front, rear, left, right  -> detector (6 classes) -> per area, max count  -> points and          -> condition level,
 + extra close-ups            boxes + type + conf.    no double counting       structural checks     reasons, requests
        ^                                                                                                |
        +---------------- asks for a missing side, a retake, or another angle <-------------------------+
```

1. **Photos.** The user supplies close-up photos, each tagged with the area it shows: `front`, `rear`, `left`, `right`, or any extra name (for example `damage1`).
2. **Detection.** The YOLOv8s model returns boxes with a damage type and a confidence for each photo.
3. **Aggregation.** Findings are grouped per area. For each area and damage type, the largest count seen in any single photo of that area is kept, so two photos of the same dent are not counted twice.
4. **Rules.** Confirmed detections (confidence above a per-class threshold) become points and structural findings, and the rules decide the condition level.
5. **Agent loop.** If evidence is missing or uncertain, the agent asks for more photos instead of guessing:
   - a required side (`front`, `rear`, `left`, `right`) has no photo,
   - a detection is "possible" (confidence between the lower and the counting threshold),
   - a photo is low resolution (shortest side under 400 px).
6. **Report.** The agent prints the verdict, the findings per area, the reasons, anything it did not count, and what it still needs.

Why an "agent"? It perceives (the detector), decides (the rules), acts (requests specific extra photos) and explains. The verdict itself is always computed by code, so it is deterministic and every decision can be traced to a rule.

---

## Decision rules

Structural damage means **glass shatter, lamp broken or tire flat**. Panel damage means scratches and dents. Each counted scratch is worth 1 point and each dent 2 points.

| Verdict | Rule |
|---|---|
| **Pretty bad** | 2 or more structural damage types, or structural damage together with 6 or more points |
| **Rough** | Any structural damage, or 8 or more points |
| **Average** | At least one counted scratch or dent, below 8 points |
| **Excellent** | Nothing counted, and all four sides (`front`, `rear`, `left`, `right`) photographed |

If the verdict is Excellent or Average and a side is missing, or a detection is uncertain, the report is **provisional** and lists what to add. If damage is already structural (Rough or Pretty bad), no extra photos are requested, because more evidence could not lower the verdict.

### Confidence thresholds

Chosen from per-class precision and recall on the validation set (`tune_thresholds.py`).

| Class | Counts at confidence ≥ | "Possible" band (asks for a retake) | Validation precision / recall at threshold |
|---|---|---|---|
| scratch | 0.55 | 0.35 to 0.55 | 0.70 / 0.47 |
| dent | 0.45 | 0.30 to 0.45 | 0.71 / 0.48 |
| glass shatter | 0.80 | 0.75 to 0.80 | 0.99 / 0.95 |
| lamp broken | 0.50 | 0.25 to 0.50 | 0.87 / 0.85 |
| tire flat | 0.50 | 0.25 to 0.50 | 0.98 / 0.94 |
| crack | never counts | n/a | below 0.56 precision at every threshold |

**Crack is report-only.** Its precision never exceeded 0.56, so a detection at confidence 0.50 or more is mentioned in the report ("please check by eye") but never changes the verdict.

**Glass threshold.** It was raised from 0.50 to 0.80 after a real-photo test in which intact windows produced false "glass shatter" detections (0.58 and 0.71). On validation, glass recall changes only from 0.96 to 0.95.

The point thresholds (8 for Rough, 6 for Pretty bad with structural damage) are design choices and have **not** been tuned on labelled data. "Pretty bad" is rule-based: no dataset used here contains crash-level examples, so it was not validated.

### Example output

```
Condition: Average (provisional)
Based on 4 photo(s).

Findings:
  - left: 1 scratch
  - right: 2 scratches

Why: only minor panel damage was found (3 scratches); this verdict is provisional until the extra photos below are added.

To finish the assessment I still need:
  - I may have seen a dent on the rear side (confidence 0.42); please send another close-up of that area from a different angle.
```

---

## Repository structure

Suggested layout (adjust to your repository):

```
.
├── README.md
├── condition_agent.py        # detector wrapper, aggregation, rules, report
├── run_photo_test.py         # run the agent on a folder of photos, car by car
├── tune_thresholds.py        # precision/recall per class and threshold on the validation set
├── notebooks/
│   ├── cardd_merged_960.ipynb  # CarDD download, YOLO conversion, training, experiments
│   └── ...                     # your training / evaluation notebooks
├── weights/
│   └── best.pt               # trained YOLOv8s weights (22.5 MB)
├── photos/                   # example input photos (cover licence plates)
└── docs/
    └── presentation.pdf
```

---

## Installation

Requirements: Python 3.9 or newer. A GPU is recommended for training and optional for running the agent.

```bash
pip install ultralytics pillow pandas scikit-learn huggingface_hub
```

`ultralytics` installs PyTorch. `scikit-learn` and `huggingface_hub` are only needed for the experiment notebook and the dataset download.

The trained weights (`best.pt`) are not part of the CarDD download. Place them in `weights/` or train your own (see [Training and evaluation](#training-and-evaluation)).

---

## Quick start

### Run the agent on photos

Name your photos `<car>_<area>.jpg`, for example:

```
photos/
  carA_front.jpg
  carA_rear.jpg
  carA_left.jpg
  carA_right.jpg
  carA_damage1.jpg     # optional extra close-up, any name after the underscore
```

```python
from run_photo_test import run

run("photos", "weights/best.pt", out_dir="test_out")
```

For every car this prints the agent's report plus **every raw detection above 0.25**, including those the agent ignores, and saves annotated copies of the photos in `out_dir`.

### Use the agent directly

```python
from ultralytics import YOLO
from condition_agent import assess_photos

model = YOLO("weights/best.pt")
report = assess_photos(model, [
    ("front", "photos/carA_front.jpg"),
    ("rear",  "photos/carA_rear.jpg"),
    ("left",  "photos/carA_left.jpg"),
    ("right", "photos/carA_right.jpg"),
])

print(report.text)        # full report
print(report.verdict)     # "Excellent" | "Average" | "Rough" | "Pretty bad"
print(report.status)      # "final" or "provisional"
print(report.requests)    # what the agent still wants (empty when final)
```

Pass `final=True` to `assess_photos` to stop the agent from asking for more: it then gives its verdict and lists the gaps as caveats.

### Photo guidelines

- Use **close-ups** where the panel fills most of the frame. The model was trained on close-ups, and whole-car photos produce many false alarms.
- Photograph each of the four sides. Without all four, an Excellent or Average verdict stays provisional.
- Use one photo per side tag. Two photos with the same tag are treated as views of the same spot and are **not added together**. Extra photos with different names are counted separately, so overlapping extras can double-count the same damage.
- Avoid wet panels, strong reflections and glare, and keep the photos sharp.
- Use JPG or PNG. HEIC (iPhone default) is not supported; set the camera to "Most Compatible" or convert first.
- Cover licence plates before sharing or publishing any photo.

---

## Dataset

### CarDD (used for training)

[CarDD: A New Dataset for Vision-based Car Damage Detection](https://arxiv.org/abs/2211.00945) (arXiv:2211.00945) has 4,000 high-resolution images with more than 9,000 annotated damage instances in six categories, labelled with boxes and masks.

This project used a public Hugging Face copy, [`mouen5/CarDD`](https://huggingface.co/datasets/mouen5/CarDD), which contains **2,816 images** (a duplicate of `harpreetsahota/CarDD` in FiftyOne format). The official release is linked from the CarDD paper.

- **Split:** 80% train (2,253 images) and 20% validation (563 images, 1,190 labelled instances), shuffled with seed 42.
- **Images containing each type:** scratch 1,507, dent 1,242, lamp broken 489, glass shatter 469, crack 434, tire flat 219. About 45% of images show a single damage instance.
- **Validation instances per class:** scratch 514, dent 319, crack 113, glass shatter 111, lamp broken 85, tire flat 48.
- **Almost entirely close-ups.** A whole-car-versus-close-up check found essentially no whole-car shots.
- **Licence:** for non-commercial research and educational use, subject to the Flickr and Shutterstock terms accepted when downloading.

Class ids in the YOLO labels: `0 scratch`, `1 dent`, `2 crack`, `3 glass shatter`, `4 lamp broken`, `5 tire flat`.

### TQVCD (whole-car experiment only)

The [Three-Quarter View Car Damage dataset](https://github.com/dxlabskku/TQVCD) was only partly used: its public repository holds a **120-image sample** (20 per class: front/rear × normal/breakage/crushed) out of 2,300 images. We used it as a small whole-car test set, not for training.

---

## Training and evaluation

All experiments ran on a Kaggle notebook with a T4 GPU.

### 1. Get the data

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="mouen5/CarDD", repo_type="dataset", local_dir="CarDD")
```

### 2. Convert to YOLO format

Run the conversion section of `notebooks/cardd_merged_960.ipynb`. It writes `yolo/` with `images/{train,val}`, `labels/{train,val}` and `data.yaml`, using the same 80/20 split (seed 42) as all reported results. Boxes are converted from the top-left-corner format of the source to YOLO's normalised center format.

### 3. Train

```python
from ultralytics import YOLO

model = YOLO("yolov8s.pt")                      # COCO-pretrained starting point
model.train(data="yolo/data.yaml", epochs=50, imgsz=640, batch=16,
            project="runs", name="cardd_v8s")
```

Training took about 27 minutes on a T4. The best weights are saved to `runs/cardd_v8s/weights/best.pt`. The confusion matrix and result curves are saved in the same run folder.

### 4. Evaluate and choose thresholds

```python
model = YOLO("runs/cardd_v8s/weights/best.pt")
model.val(data="yolo/data.yaml")
```

Then edit the paths at the top of `tune_thresholds.py` (`WEIGHTS`, `IMG_DIR`, `LAB_DIR`, which default to Kaggle locations) and run it:

```bash
python tune_thresholds.py
```

It prints precision and recall per class at several thresholds and suggests, for each class, the lowest threshold that reaches precision 0.70 while still finding at least 10% of the real damage. The final thresholds in this project also take the real-photo test into account (see above for glass).

---

## Results in detail

### Detector, per class (563 validation images, 1,190 instances)

| Class | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **all** | 1,190 | 0.715 | 0.684 | 0.690 | 0.557 |
| scratch | 514 | 0.560 | 0.558 | 0.544 | 0.303 |
| dent | 319 | 0.613 | 0.487 | 0.528 | 0.316 |
| crack | 113 | 0.330 | 0.257 | 0.199 | 0.104 |
| glass shatter | 111 | 0.962 | 0.964 | 0.991 | 0.913 |
| lamp broken | 85 | 0.846 | 0.882 | 0.909 | 0.784 |
| tire flat | 48 | 0.979 | 0.955 | 0.970 | 0.922 |

mAP50 rose from 0.34 after the first epoch to 0.69 after the last. In the validation confusion matrix, only about 7% of scratch, dent and crack errors are confusions among those three classes. Most errors are missed damage or low-confidence false alarms on background.

### Precision and recall by confidence threshold

Precision:

| Class | 0.25 | 0.35 | 0.45 | 0.50 | 0.60 | 0.70 | 0.80 |
|---|---|---|---|---|---|---|---|
| scratch | 0.54 | 0.60 | 0.64 | 0.68 | 0.72 | 0.78 | 0.83 |
| dent | 0.60 | 0.66 | 0.71 | 0.72 | 0.76 | 0.82 | 0.89 |
| crack | 0.32 | 0.34 | 0.39 | 0.41 | 0.42 | 0.56 | 0.50 |
| glass shatter | 0.92 | 0.93 | 0.95 | 0.96 | 0.98 | 0.99 | 0.99 |
| lamp broken | 0.81 | 0.82 | 0.85 | 0.87 | 0.89 | 0.92 | 0.94 |
| tire flat | 0.96 | 0.96 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 |

Recall:

| Class | 0.25 | 0.35 | 0.45 | 0.50 | 0.60 | 0.70 | 0.80 |
|---|---|---|---|---|---|---|---|
| scratch | 0.61 | 0.56 | 0.53 | 0.50 | 0.45 | 0.37 | 0.24 |
| dent | 0.55 | 0.50 | 0.48 | 0.46 | 0.45 | 0.38 | 0.28 |
| crack | 0.31 | 0.25 | 0.19 | 0.19 | 0.15 | 0.09 | 0.04 |
| glass shatter | 0.96 | 0.96 | 0.96 | 0.96 | 0.95 | 0.95 | 0.95 |
| lamp broken | 0.88 | 0.87 | 0.87 | 0.85 | 0.84 | 0.81 | 0.78 |
| tire flat | 0.96 | 0.96 | 0.94 | 0.94 | 0.90 | 0.88 | 0.85 |

Matching uses an IoU of 0.5. The validation images all contain damage, so these numbers measure false alarms on damaged cars only, not on clean panels.

### Improvement experiments

Each configuration was trained once, so differences of one to three points may be noise.

| mAP50 | Baseline (6 classes, 640 px) | 6 classes, 960 px | Merged, 640 px | Merged, 960 px |
|---|---|---|---|---|
| scratch | 0.544 | 0.528 | n/a | n/a |
| dent | 0.528 | 0.527 | n/a | n/a |
| crack | 0.199 | 0.267 | n/a | n/a |
| body damage (scratch + dent + crack) | n/a | n/a | 0.545 | 0.501 |
| glass shatter | 0.991 | 0.965 | 0.964 | 0.959 |
| lamp broken | 0.909 | 0.934 | 0.902 | 0.901 |
| tire flat | 0.970 | 0.952 | 0.993 | 0.956 |
| all (mAP50) | 0.690 | 0.695 | 0.851 | 0.829 |
| all (mAP50-95) | 0.557 | 0.544 | 0.715 | 0.684 |
| training time | about 27 min | about 58 min | not recorded | not recorded |

- **Higher resolution (960 px)** brought no clear gain and doubled the training time.
- **Merging scratch, dent and crack into "body damage"** did not improve detection of that group, and it loses the damage type that the rules use. The "all" rows of the merged models average over 4 classes instead of 6, so they are **not comparable** with the baseline.
- **Threshold tuning** from validation precision and recall was adopted.

The baseline model is the one used by the agent.

### Whole-car experiment (TQVCD sample, 120 images)

| Setting | Result |
|---|---|
| Detector flags any damage (confidence ≥ 0.40) | Normal 48%, Breakage 82%, Crushed 82% |
| Detector flags structural damage (confidence ≥ 0.40) | Normal about 5%, Breakage 30%, Crushed about 12% |
| Normal vs damaged AUC from the detector's strongest detection | 0.749 (all classes), 0.608 (structural only), 0.563 (scratch only) |
| CLIP embeddings + logistic regression, 5-fold cross-validation | 3-class accuracy 0.59, normal vs damaged AUC 0.88 |
| CLIP + detector features | 3-class accuracy 0.66, AUC 0.878 |

The detector flags damage on almost half of undamaged whole cars, which is why the system is designed around close-up photos. The CLIP experiment suggests that a whole-car component is feasible with more labelled data, but 120 images is small and cross-validation may be optimistic if photos of the same car appear in both folds.

### Real-photo test

Four close-up photos of one real vehicle (a dent, a small dent like a bullet hole, and two scratches). The first run returned **Rough**, which was wrong: the model reported "glass shatter" at 0.58 and 0.71 on intact windows, and one structural detection is enough for Rough. After raising the glass threshold to 0.80 the verdict is **Average (provisional)** with three scratches counted, and the agent asks for a second photo of the rear, where the small dent was detected at 0.42 (below the 0.45 counting threshold). The model also missed a dent on the hood edge and damage to the front grille. Four photos of one vehicle is a sanity check, not an evaluation, and the threshold was adjusted after seeing this test.

---

## Limitations

- **Close-ups only.** The training data is almost all close-ups. On whole-car photos the detector raises many false alarms.
- **False alarms on intact glass.** CarDD's glass examples are mostly shattered windows, and its validation images all contain damage, so false alarms on undamaged glass were not measured. Hard-negative training (intact windows and clean panels) is the proper fix.
- **Scratch and dent are weak.** mAP50 is about 0.53 and recall about 0.47 at the chosen thresholds, so about half of minor damage is missed. "Excellent" therefore means "no damage detected".
- **Crack is unreliable** and never decides the verdict.
- **Untuned rules.** The point thresholds and the "Pretty bad" rule come from design choices, not from labelled end-to-end data. "Pretty bad" is not a trained class and was never validated against real crash examples.
- **Small real-world evidence.** The real-photo test used four photos of one vehicle.
- **Single training runs.** No repeated runs or seeds, so small differences between experiments are within noise.
- **Area tags matter.** Two photos with the same area tag are not added together, and extras with different names can double-count overlapping damage.
- **Data licence.** CarDD is for non-commercial research and education.

---

## Future work

- **Hard-negative training** with intact windows and clean panels as "no damage" examples.
- **More data:** the official CarDD release (4,000 images) instead of the 2,816-image copy.
- **A labelled full-car test set** to tune the point rules and measure false alarms on clean cars.
- **A whole-car component** trained on the full TQVCD (2,300 images), combining whole-car and close-up evidence.
- **A stronger detector** (larger YOLO model, segmentation, or loss functions aimed at small objects).
- **LLM-written explanations** generated from the structured findings, with the verdict still decided by the rules.
- **A web or mobile app** with guided photo capture (which angles to shoot, quality checks).

---

## Configuration reference

All settings are constants at the top of `condition_agent.py`.

| Constant | Meaning | Default |
|---|---|---|
| `STRUCTURAL` | Classes that count as structural damage | glass shatter, lamp broken, tire flat |
| `PANEL` | Classes scored with points | scratch, dent |
| `CONF` | Confidence needed to count a detection, per class | scratch 0.55, dent 0.45, glass 0.80, lamp 0.50, tire 0.50 |
| `POSSIBLE_MIN` | Lowest confidence that triggers a "possible" retake request | scratch 0.35, dent 0.30, glass 0.75, lamp 0.25, tire 0.25 |
| `WEAK` | Classes that are reported but never counted, with the confidence needed to be mentioned | crack 0.50 |
| `POINTS` | Points per counted panel damage | scratch 1, dent 2 |
| `ROUGH_POINTS` | Points for Rough | 8 |
| `SEVERE_POINTS_WITH_STRUCTURAL` | Points that, with structural damage, make Pretty bad | 6 |
| `REQUIRED_AREAS` | Sides needed before Excellent or Average can be final | front, rear, left, right |
| `MIN_SIDE_PX` | Photos with a shorter side are flagged low resolution | 400 |
| `MODEL_FLOOR` | Lowest confidence the detector returns | 0.25 |
| `IMGSZ` | Inference image size | 640 |

If you change the model or its training size, re-run `tune_thresholds.py` and update `CONF`, `POSSIBLE_MIN` and `IMGSZ`.

---

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `No module named condition_agent` | Run from the folder containing `condition_agent.py`, or add it to `PYTHONPATH`. |
| "No photos found" | Wrong folder path, or file names that do not match `<car>_<area>.jpg`. |
| A photo is skipped | Its name has no underscore, or it is HEIC. Rename it or convert it to JPG. |
| The agent asks for all four sides | Photos are not tagged `front`, `rear`, `left`, `right` (for example `1`, `2`). |
| Verdict is Rough on a car with intact glass | A false "glass shatter" detection. Check the raw detection list and the glass threshold. |
| Out of GPU memory during training | Lower `batch` (for example 8 or 4). |
| Edits to `condition_agent.py` have no effect in a notebook | Restart the kernel, or reload the module with `importlib.reload`. |

---

## References and acknowledgements

- CarDD: *CarDD: A New Dataset for Vision-based Car Damage Detection*, arXiv:2211.00945.
- TQVCD: *Automated vehicle damage classification using the three-quarter view car damage dataset and deep learning approaches*, Heliyon, 2024 (DOI 10.1016/j.heliyon.2024.e34016). Repository: https://github.com/dxlabskku/TQVCD
- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
- CLIP (used in the whole-car experiment): `openai/clip-vit-base-patch32`.
- Compute: Kaggle notebooks (T4 GPU).

---

## License

Code: to be chosen by the authors (add a `LICENSE` file). The CarDD data is subject to its own licence, for non-commercial research and educational use only. Do not redistribute the dataset or publish photos showing readable licence plates.
