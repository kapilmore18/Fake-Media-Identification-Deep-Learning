# Fake Media Identification using Deep Learning

**AI/ML Internship Project** | Nestopar *(May 2025 – July 2025)*

An end-to-end deepfake detection and temporal localization pipeline that identifies AI-manipulated facial segments in digital video streams and isolates exact forged timestamp intervals (`[t_start, t_end]`) to accelerate content moderation and forensic review.

---

## Architecture Overview

```
Raw Video (.mp4)
   │
   ▼
[1. Demuxing & Frame Extraction]   ── FFmpeg (sparse 5–6 frames/video for training; 5 FPS for inference)
   │
   ▼
[2. Face & Landmark Detection]     ── MTCNN (3-stage P-Net → R-Net → O-Net; 5 facial landmarks)
   │
   ▼
[3. Partial Face Cropping]         ── Landmark-guided eye, nose & mouth crop (256×256×3, normalized [0, 1])
   │
   ▼
[4. Deepfake Classifier]           ── Lightweight CNN (MesoNet / Meso-4) & EfficientNet evaluation
   │                                  Trained with SMOTE + Weighted Binary Cross-Entropy Loss
   ▼
[5. Temporal Localization]         ── Confidence gate (θ ≥ 0.85) + 5-frame sliding-window majority vote (≥ 3/5)
   │
   ▼
[6. Outputs]                       ── Structured JSON audit report + OpenCV-annotated video overlays
```

> Detailed module-level design, mathematical formulations, and edge-case handling are documented in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md).

---

## Key Technical Highlights

- **Scale & Data Ingestion:** Processed **1,800+ videos** and **10,000+ frames** from **Celeb-DF v2** using **FFmpeg** for deterministic demuxing and sparse frame sampling, avoiding adjacent-frame redundancy and memory bottlenecks.
- **Landmark-Guided Partial Face Cropping:** Used **MTCNN** 5-point facial landmarks (left/right eye, nose tip, left/right mouth corners) to isolate only the central facial region (eyes, nose, mouth), eliminating background, hair, and lighting shortcuts and improving generalization.
- **Class Imbalance Mitigation:** Addressed the ~10:1 fake-to-real skew in Celeb-DF v2 via **SMOTE** oversampling in feature space, **Weighted Binary Cross-Entropy Loss**, and geometric/photometric augmentations (horizontal flip, ±10° rotation, brightness/contrast jitter).
- **Model Selection & Evaluation:** Evaluated lightweight mesoscopic CNN (**Meso-4**, ~28K parameters) and **EfficientNet** backbones using **Adam** (`lr = 1e-4`), achieving **89% validation accuracy** on Celeb-DF v2 and strong threshold-independent **AUC-ROC** discrimination.
- **False-Positive Suppression & Temporal Segmentation:** Applied a **0.85 confidence gate** and a **5-frame sliding-window majority vote** ($\ge 3$ of 5 frames) to merge contiguous detections into timestamped intervals `[t_start, t_end]` while filtering sub-300 ms noise spikes.
- **Actionable Moderation Outputs:** Exports machine-readable **JSON** segment logs and **OpenCV-annotated** video clips (`cv2.rectangle`, `cv2.putText`) highlighting flagged regions and confidence scores.

---

## Design Decisions & Trade-offs

| Component | Selected Approach | Alternatives Evaluated | Rationale |
|---|---|---|---|
| **Video Decoding** | `FFmpeg` | `cv2.VideoCapture`, `PyAV` | Deterministic demuxing across variable frame rate (VFR) containers and codecs. |
| **Face & Landmarks** | `MTCNN` | Haar Cascades, Dlib HOG | Robust 3-stage cascaded CNN with 5-point landmarks; handles head tilt/lighting better than Haar/HOG. |
| **Region Selection** | Eye/Nose/Mouth Landmark Crop | Full-face crop, SSIM maps | Prevents background/identity overfitting; invariant to natural head motion unlike pixel-aligned SSIM. |
| **Backbone** | `Meso-4` / `EfficientNet` | `ResNet-50`, `XceptionNet`, `RawNet2` | Compact capacity avoids memorizing actor identities; `RawNet2` (audio) was unstable on short Celeb-DF v2 clips. |
| **Class Balancing** | `SMOTE` + Weighted BCE | Random oversampling, Undersampling | Avoids duplicate-sample overfitting and preserves fake-class diversity while heavily penalizing false positives. |
| **Temporal Aggregation** | 5-Frame Sliding Window | Single-frame cutoff, 3D-CNN / LSTM | $O(N)$ linear smoothing eliminates transient noise spikes without requiring dense sequence-level labels. |

---

## Inference Heuristics

| Parameter | Value | Purpose |
|---|---|---|
| Inference Sampling Rate | `5 FPS` | Captures facial expression transitions (every 200 ms) while cutting compute by >80% vs. 30 FPS. |
| Input Crop Resolution | `256 × 256 × 3` | Matches Meso-4 downsampling factor ($32\times \rightarrow 8\times 8$ final feature map). |
| Confidence Gate ($\theta$) | `0.85` | High-precision cutoff suppressing compression/blinking false positives. |
| Sliding Window ($W$) | `5 frames` (1.0 s at 5 FPS) | Requires $\ge 3$ frames $\ge 0.85$ to flag a segment; drops segments $< 300\text{ ms}$. |

---

## Tech Stack

- **Languages & Frameworks:** Python, PyTorch, OpenCV, Scikit-learn, imbalanced-learn (SMOTE)
- **Media & Vision Tools:** FFmpeg, MTCNN (`facenet-pytorch`), MesoNet (Meso-4), EfficientNet
- **Dataset:** Celeb-DF v2

---

## Limitations & Future Work

- **Crop Perimeter Blind Spots:** Restricting input to the eye-nose-mouth region ignores manipulations along the hairline, ears, or neck blending boundary; a two-stream local + global architecture is a natural extension.
- **Frame-Level Spatial Modeling:** Temporal consistency is currently enforced post-hoc via sliding-window voting rather than end-to-end sequence modeling (e.g., ConvLSTM or Video Transformers).
- **Cross-Dataset Generalization:** Evaluated on Celeb-DF v2; cross-dataset benchmarking on FaceForensics++ and DFDC with aggressive compression augmentations is scoped for future work.
