# Fake Media Identification using Deep Learning

**AI/ML Internship Project** | Nestopar *(May 2025 – July 2025)*

## Overview
End-to-end deepfake detection pipeline designed to automatically isolate forged video segments, reducing manual moderation and video review time.

## Key Highlights
- **Automated Video & Face Extraction:** Processed **1,800+ videos** and **10,000+ frames** for automated face detection and extraction using **FFmpeg**, **OpenCV**, and **MTCNN**.
- **Robust Fine-Tuning:** Fine-tuned **EfficientNet** with augmented real/fake face crops and eye, nose, and mouth region masking to improve cross-manipulation generalization.
- **High Validation Accuracy:** Achieved **89% validation accuracy** on **CelebDF-v2**, with confidence-based filtering of low-confidence frame detections to reduce false positives.

## Tech Stack
- **Frameworks & Libraries:** Python, PyTorch, EfficientNet, OpenCV, MTCNN, FFmpeg
- **Dataset:** CelebDF-v2
