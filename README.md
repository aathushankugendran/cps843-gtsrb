# Traffic Sign Recognition on GTSRB
 
Hand-crafted features versus learned representations under a shared evaluation protocol.
 
**CPS 843 — Introduction to Computer Vision | Group 19 | Toronto Metropolitan University**
 
---
 
## Overview
 
Traffic sign recognition is a safety-critical perception task: a sign must be classified from a single frame, in real time, despite motion blur, low resolution, oblique angles, occlusion and extreme illumination. We treat it as 43-class single-image classification on the German Traffic Sign Recognition Benchmark (GTSRB).
 
Two tracks share an identical preprocessing and evaluation protocol, so that any difference between them is attributable to the representation rather than the pipeline:
 
| Track | Representation | Classifier |
|---|---|---|
| **A — hand-crafted** | HOG descriptors | Linear SVM (random forest as secondary) |
| **B — learned** | Compact CNN trained from scratch | Softmax head |
| **B′ — transfer** | ResNet-18, ImageNet pre-trained | Fine-tuned |
 
## Research questions
 
1. How large is the accuracy gap between HOG+SVM and a learned representation when preprocessing, splits, resolution and metrics are held fixed?
2. Which classes account for the residual error, and do errors concentrate inside visually confusable sub-families?
3. What accuracy is sacrificed for deployability — can either model sustain interactive frame rates on CPU?
## Dataset
 
[GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) (Stallkamp et al., 2012): 51,839 colour images in 43 classes, officially partitioned into 39,209 training and 12,630 test images. Side lengths range from 15 to 250 pixels; per-class counts are imbalanced near 10:1.
 
The dataset is **not** committed to this repository. Download it and place it under `data/`:
 
```
data/
├── GTSRB_Final_Training_Images/
└── GTSRB_Final_Test_Images/
```
 
## Reference points
 
| Method | Top-1 accuracy |
|---|---|
| Committee of CNNs (IDSIA, 2011) | 99.46% |
| Human performance | 98.84% |
| Random forests on HOG | 96.14% |
 
Our target is **≥ 98%** top-1 on the official test set.
 
## Repository layout
 
```
├── data/              # GTSRB images (gitignored)
├── notebooks/         # Colab notebooks
├── src/
│   ├── dataset.py     # annotation parsing, ROI cropping
│   ├── preprocess.py  # resize, CLAHE, normalization, augmentation
│   ├── features.py    # HOG extraction
│   ├── baseline.py    # SVM / random forest
│   ├── cnn.py         # compact CNN + ResNet-18 transfer
│   └── evaluate.py    # metrics, confusion matrix, Grad-CAM
├── results/           # figures, confusion matrices, logs
├── requirements.txt
└── README.md
```
 
## Setup
 
```bash
git clone https://github.com/<user>/cps843-gtsrb.git
cd cps843-gtsrb
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
 
## Evaluation protocol
 
- Images cropped to the supplied bounding-box annotations, resized to 32×32 (48×48 for transfer), CLAHE-normalized on the luminance channel, standardized per channel.
- Training set split 80/20 by **stratified, track-aware** sampling — frames of the same physical sign are grouped, so random splitting would leak near-duplicates.
- Official test set evaluated **once** per model family.
- Augmentation: rotation up to ±10°, translation, scaling, brightness jitter. No horizontal flips (they alter sign semantics).
- Reported: top-1 accuracy, macro-F1, per-class precision/recall, confusion matrix, mean CPU latency.
## Team
 
| Member | Student ID | Role |
|---|---|---|
| Aathushan Kugendran | 501178236 | Data, preprocessing & classical baseline |
| Dev Gogia | 501163625 | Deep model & evaluation |
 
## Timeline
 
| Dates | Milestone |
|---|---|
| Dec 3–5 | Freeze preprocessing; HOG+SVM baseline end to end |
| Dec 6–8 | Compact CNN implemented and tuned |
| Dec 9–11 | ResNet-18 transfer comparison; resolution ablation; latency |
| Dec 12–14 | Test-set evaluation; confusion matrix; Grad-CAM; demo |
| Dec 15–16 | Final report, presentation, reproducibility pass |
 
## Reference
 
Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*, 32, 323–332.
