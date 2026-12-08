# Technical Architecture & Pipeline Specification

## 1. End-to-End Workflow

The system separates **offline model training** (sparse, high-diversity sampling) from **online/batch video inference** (dense sequential evaluation with temporal smoothing).

### 1.1 Data Ingestion & Preprocessing
1. **Container Demuxing:** Raw `.mp4` streams are demuxed with `FFmpeg` to extract video frames deterministically across variable frame rates.
   - *Training:* Uniformly samples **5–6 diverse frames per video** across 1,800+ Celeb-DF v2 clips (~10,000+ face crops), preventing 95%+ adjacent-frame redundancy and memory overflow.
   - *Inference:* Extracts sequential frames at **5 FPS** (`ffmpeg -i input.mp4 -vf "fps=5" frame_%04d.jpg`).
2. **Face & Landmark Detection (MTCNN):**
   - **P-Net (Proposal Network):** Multi-scale sliding scan for candidate face regions.
   - **R-Net (Refinement Network):** Rejects background false positives and tightens bounding boxes via Non-Maximum Suppression (IoU threshold).
   - **O-Net (Output Network):** Produces final face coordinates and **5 facial landmarks** (left eye, right eye, nose tip, left mouth corner, right mouth corner).
3. **Partial Face Cropping & Normalization:**
   - Computes a tight bounding region enclosing the 5 facial landmarks (eyes, nose, mouth), discarding forehead, hair, ears, and background.
   - Resizes crops to `256 × 256 × 3` RGB and normalizes pixel intensities to `[0.0, 1.0]`.
   - *Note on SSIM:* Pixel-aligned SSIM difference maps were evaluated during prototyping but replaced by landmark-guided cropping because natural head motion and speech break pixel registration and trigger false structural alarms.

### 1.2 Training & Class Imbalance Handling
- **Stratified Video-Level Splits:** Train/validation/test splits are stratified by source video/identity to prevent frame-level data leakage.
- **SMOTE Oversampling:** Synthesizes minority-class (`Real`) representations in feature space ($x_{\text{new}} = A + \lambda (B - A),\ \lambda \in [0, 1]$) to counter the ~10:1 fake-to-real imbalance in Celeb-DF v2.
- **Weighted Binary Cross-Entropy Loss:**
  $$\mathcal{L}_{\text{Weighted}} = -\left[ w_{\text{fake}} \cdot y \ln(\hat{y}) + w_{\text{real}} \cdot (1 - y) \ln(1 - \hat{y}) \right]$$
  Assigning a higher penalty weight ($w_{\text{real}} > w_{\text{fake}}$) suppresses false positives on authentic frames.
- **Data Augmentation:** Random horizontal flips, small rotations ($\pm 10^\circ$), and brightness/contrast jitter.
- **Optimization:** Trained with Adam (`lr = 1e-4`, batch size `32`) with early stopping on validation loss, evaluated using **AUC-ROC** and validation accuracy.

### 1.3 Inference & Temporal Localization
1. Each extracted frame at `5 FPS` is cropped via MTCNN and scored by the trained classifier ($\hat{y}_t \in [0.0, 1.0]$).
2. **Confidence Gate:** Frames with $\hat{y}_t < 0.85$ are treated as uncertain/authentic to minimize false positives.
3. **Sliding-Window Majority Voting:** A window of length $W = 5$ frames (1.0 s at 5 FPS) is marked forged if $\ge 3$ frames exceed `0.85`.
4. **Segment Merging:** Contiguous flagged windows are merged into timestamp intervals `[t_start, t_end] = [f_start / FPS, f_end / FPS]`, discarding transient fragments shorter than `300 ms`.

---

## 2. Edge-Case Handling

| Edge Case | System Behavior |
|---|---|
| **No Face Detected (`0` faces)** | Frame is tagged `NO_FACE` and excluded from sliding-window voting so occlusions or turn-aways do not trigger false alarms. |
| **Multiple Faces in Frame** | Selects the dominant face (largest bounding box area with highest MTCNN confidence). |
| **Corrupted / 0-Byte Containers** | Non-zero `FFmpeg` exit codes are caught pre-inference, logged as `STATUS_CORRUPTED`, and skipped safely. |
| **Motion Blur / Whip Pans** | Low-confidence MTCNN detections are skipped; the 5-frame majority window absorbs isolated dropped frames without breaking valid segments. |

---

## 3. Output Format

### JSON Audit Report (Example Schema)
```json
{
  "video_id": "sample_clip.mp4",
  "fps_sampled": 5,
  "confidence_threshold": 0.85,
  "window_size": 5,
  "flagged_segments": [
    {
      "start_time_sec": 3.0,
      "end_time_sec": 7.2,
      "peak_confidence": 0.94,
      "flagged_frames": 19
    }
  ]
}
```

### Annotated Video Export
Frames within flagged intervals are rendered via OpenCV (`cv2.rectangle`, `cv2.putText`) with bounding-box overlays and per-frame confidence scores for rapid human compliance review.
