# Traffic Sign Recognition on GTSRB

**Hand-crafted features versus learned representations under a shared evaluation protocol.**

CPS 843 — Introduction to Computer Vision | Group 19

Repository: <https://github.com/aathushankugendran/cps843-gtsrb>

Final report: [report/Final_Project_Report_Kugendran_Gogia.pdf](report/Final_Project_Report_Kugendran_Gogia.pdf)

---

## Overview

Traffic sign recognition is a safety-critical perception task: a sign must be classified from a single frame, in real time, despite motion blur, low resolution, oblique angles, occlusion and extreme illumination. We treat it as 43-class single-image classification on the German Traffic Sign Recognition Benchmark (GTSRB).

Two tracks share one preprocessing module, one track-aware train/validation split and one evaluation harness, so any difference between them is attributable to the representation rather than the pipeline.

| Track | Representation | Classifiers |
|---|---|---|
| A — hand-crafted | HOG descriptors (324-D at 32 px) | Linear SVM, linear SVM + colour histogram, RBF SVM, random forest |
| B — learned | Compact CNN trained from scratch (0.29M parameters) | Softmax head |
| B′ — transfer | ResNet-18 (11.2M parameters), ImageNet-pretrained vs. from scratch | Fine-tuned |

## Research questions

1. **RQ1.** How large is the accuracy gap between HOG-based classifiers and learned models when preprocessing, splits, resolution and metrics are held fixed?
2. **RQ2.** Which classes and sign families carry the residual error, and do errors stay inside visually confusable sub-families?
3. **RQ3.** What accuracy is traded for deployability: can each model run at interactive frame rates on one CPU thread?

## Results (official 12,630-image test set)

| Model | Top-1 acc. | CPU latency (batch 1, 1 thread) |
|---|---|---|
| ResNet-18 (ImageNet-pretrained, 64 px) | **99.17%** | 5.53 ms (181 fps) |
| ResNet-18 (from scratch, 64 px) | 98.67% | — |
| Compact CNN (32 px) | 98.55% | 1.23 ms (812 fps) |
| HOG + RBF SVM | 85.91% | — |
| HOG + linear SVM | 83.37% | 0.45 ms (2,202 fps) |
| HOG + linear SVM + colour | 82.87% | — |
| HOG + random forest | 82.80% | — |

Reference points: committee of CNNs (IDSIA, 2011) 99.46%; human performance 98.84%; random forests on HOG 96.14% (Stallkamp et al.). Our HOG pipeline is well below the published HOG figure; the gap to the learned models is therefore a statement about this pipeline at this resolution, not about HOG in general. Latency is the median over 500 timed runs after 50 warm-ups, file to class.

Exact McNemar tests, bootstrap intervals, per-family error analysis and ablations are written to `results/` and `results/report_tables.md` by the pipeline. The pretrained and scratch ResNet-18 configurations differ in learning rate (5e-4 vs 1e-3) and input normalisation (ImageNet vs training-set statistics), so their 0.5-point difference is not a pure test of initialisation; `configs/resnet18_scratch_matched.yaml` is the matched control.

## Dataset

GTSRB (Stallkamp et al., 2012): 51,839 colour images in 43 classes, officially split into 39,209 training and 12,630 test images. Training images come in 1,307 tracks of about 30 frames of the same physical sign. Side lengths range from 15 to 250 pixels; per-class counts are imbalanced about 10.7:1.

The dataset is **not** committed to this repository. `run_all.sh` downloads it into `data/raw/` (or point `DATA_ROOT` at a copy you already have):

```
data/raw/
├── GTSRB_Final_Training_Images/
└── GTSRB_Final_Test_Images/
```

## Quick start

### 1. Verify the reported numbers (no training, about a minute)

The repository ships the saved test-set predictions for all seven models. This command rebuilds the paper's Table II (accuracy, 95% Wilson interval, macro-F1, errors) and Figures 2-3 from them:

```bash
git clone https://github.com/aathushankugendran/cps843-gtsrb.git
cd cps843-gtsrb
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.paper_stats --split test      # writes results/paper_table_ii.md and figures/paper_fig_*.pdf
```

The committed `results/paper_table_ii.md` is the output of this command. Full scoring (bootstrap intervals, McNemar tests, family analysis) is in `results/eval_test.json`, and the original test ledger is `results/test_evaluation_log.jsonl`.

### 2. Retrain everything from scratch

```bash
./run_all.sh            # clean clone -> the seven reported models, every number and figure
```

Because `results/` already holds the submitted test ledger (one test scoring per model), `run_all.sh` writes a fresh run to `results_rerun/` and `figures_rerun/` with their own ledger, so the submitted evidence is never overwritten. Choose other folders with `RESULTS_DIR=... FIGURES_DIR=... ./run_all.sh`. A full run takes several hours on a laptop.

Variants (all write to the same output folders as above):

```bash
FAST=1 ./run_all.sh                       # ~15 min smoke run (short epochs, no RBF/ablations)
RUN_SWEEP=1 ./run_all.sh                  # also run the exploratory HOG sweep (off by default)
SKIP_ABLATIONS=1 ./run_all.sh
SKIP_RESNET=1 ./run_all.sh
EPOCHS=40 ./run_all.sh
DATA_ROOT=/path/to/GTSRB ./run_all.sh     # dataset you already have
```

On Apple silicon the scripts enable the MPS fallback automatically.

Single-image demo (loads trained checkpoints, writes `figures/demo_samples.png`):

```bash
python -m src.demo                        # random test images
python -m src.demo --only-errors          # images the compact CNN gets wrong
```

## Evaluation protocol

- Images are cropped to the supplied ROI, resized (32×32 for HOG and the compact CNN, 64×64 for ResNet-18; at 48 px and 64 px the stock ResNet-18 final map is 2×2, 64 px keeps larger intermediate maps), CLAHE-normalised on the luminance channel (clip 2.0, 8×8 tiles), and cached as uint8 RGB. Both tracks read the same cache.
- The training set is split about 80/20 (31,349 / 7,860) by **track-aware** grouped sampling, so no physical sign appears on both sides. A random split is kept only as a deliberate ablation, to quantify leakage (+0.66 validation points).
- Test predictions are written once at the end of each training run. Scoring them with `src.evaluate` is recorded in `results/test_evaluation_log.jsonl`, and a repeat scoring is refused without `--force`. (Training scripts no longer print test accuracy.)
- `run_all.sh` ends by checking that all seven reported models (`cnn32`, `hog_svm`, `hog_svm_color`, `hog_rf`, `hog_rbf`, `resnet18`, `resnet18_scratch`) are present, scored on exactly 12,630 test images, and that the pretrained run really loaded ImageNet weights.
- Augmentation: affine (small rotation, translation, scale) and colour jitter. No horizontal flips, because they change sign semantics.
- Loss: label smoothing 0.05 and inverse-frequency class weights; AdamW; best-validation macro-F1 checkpoint; seed 1337.
- Reported: top-1 accuracy, macro-F1, bootstrap/Wilson 95% intervals, exact McNemar tests, per-class and per-family error analysis, CPU latency.

## Repository layout

```
configs/              one YAML per experiment
src/
  common.py           seeding, paths, config, environment stamp
  classes.py          43 class names and the 6 sub-family partition
  data/
    download.py       acquire GTSRB
    index.py          layout discovery and manifest
    verify.py         integrity assertions (run before training)
    preprocess.py     ROI crop -> resize -> CLAHE -> uint8 cache   [shared]
    splits.py         track-aware split, written once to splits/
    datasets.py       torch datasets, augmentation, normalisation
  features/hog_features.py   HOG (+ optional colour histogram)
  models/cnn.py              compact CNN
  models/resnet.py           ResNet-18 transfer
  train_classical.py  Track A training
  train_deep.py       Track B training
  evaluate.py         the shared metric harness
  latency.py          single-thread batch-1 CPU benchmark
  explain.py          Grad-CAM and SVM-weight maps
  paper_stats.py      Table II (Wilson CIs, macro-F1) and Figures 2-3 from saved predictions
  check_runs.py       fail if any of the seven reported models is missing
  ablations.py        resolution / CLAHE / augmentation / class-weight / split-mode
  figures.py          every report figure
  report.py           every report table -> results/report_tables.md
  demo.py             single-image demo
results/              JSON results, tables, logs
figures/              generated figures
tests/make_fixture.py synthetic GTSRB-shaped data for offline pipeline checks
run_all.sh            one-command reproduction
requirements.txt
```

## Regenerating a single artefact

| Artefact | Command |
|---|---|
| Dataset integrity report | `python -m src.data.verify` |
| Test results and McNemar tests (`results/eval_test.json`) | `python -m src.evaluate --split test --compare-all` |
| Latency (`results/latency.json`) | `python -m src.latency --configs configs/hog_svm.yaml configs/cnn32.yaml` |
| Ablations (`results/ablations.json`) | `python -m src.ablations --config configs/cnn32.yaml` |
| All figures | `python -m src.figures --split test` |
| Grad-CAM / HOG weight maps | `python -m src.explain --deep-config configs/cnn32.yaml --errors-only` |
| All tables (`results/report_tables.md`) | `python -m src.report --split test` |
| Paper Table II (Wilson 95% intervals, macro-F1, errors) and Figures 2-3, from saved predictions | `python -m src.paper_stats --split test` |
| Matched ResNet-18 control (same lr and normalisation, no pretraining; optional) | `python -m src.train_deep --config configs/resnet18_scratch_matched.yaml --final` |

## Offline pipeline check

No dataset needed:

```bash
python tests/make_fixture.py --root tests/fixture
ALLOW_COUNT_MISMATCH=1 DATA_ROOT=tests/fixture FAST=1 ./run_all.sh
```

The fixture is synthetic data shaped like GTSRB. It checks the pipeline's structure only; its accuracy numbers are meaningless.

## Reproducibility

- Seed 1337 across `random`, `numpy` and `torch`, deterministic algorithms enabled where supported.
- Every results JSON carries an `environment` block (Python and library versions, device, git commit).
- The train/validation split is computed once and written to `splits/`.
- Results in the paper were produced on a MacBook Pro (Apple silicon, MPS); latency is measured on CPU, one thread.

## Team

| Member | Student ID | Role |
|---|---|---|
| Aathushan Kugendran | 501178236 | Data, preprocessing, HOG/SVM/random-forest baselines, CPU latency |
| Dev Gogia | 501163625 | Compact CNN, ResNet-18, metric harness, error analysis, demo, figures |

## Acknowledgements and third-party code

GTSRB dataset (Stallkamp et al.). Open-source libraries: PyTorch/torchvision (including ImageNet-pretrained ResNet-18 weights), scikit-learn, scikit-image, OpenCV, NumPy, pandas, SciPy and Matplotlib. All reported results come from running the project pipeline on the project data.

## References

- J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition," *Neural Networks*, vol. 32, pp. 323–332, 2012.
- J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "The German Traffic Sign Recognition Benchmark: A multi-class classification competition," in *Proc. IJCNN*, 2011, pp. 1453–1460.
