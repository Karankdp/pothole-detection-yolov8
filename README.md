# 🕳️ Pothole Detection — YOLOv8 + Streamlit

An end-to-end pothole detection pipeline: download and convert an annotated road-image dataset, fine-tune YOLOv8, evaluate it, run inference on images/video, export for deployment, and demo it live with an interactive Streamlit app.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLOv8](https://img.shields.io/badge/model-YOLOv8n-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 Overview

Manually inspecting roads for potholes is slow and expensive. This project trains an **object detector** (not just a classifier) that draws bounding boxes around potholes in road images and video, so detections carry both *presence* and *location* — the information you'd actually need to dispatch a repair crew or build a maintenance map.

**Pipeline:**

| Step | What happens |
|---|---|
| 1 | Environment setup & GPU check |
| 2 | Download dataset (Kaggle) + convert Pascal VOC XML → YOLO `.txt` |
| 3 | Train / valid / test split (70/20/10) + `data.yaml` |
| 4 | Verify & visualize the dataset |
| 5 | Train YOLOv8 (nano, transfer-learned from COCO) |
| 6 | Evaluate — mAP, precision, recall, F1 |
| 7 | Run inference on images & video |
| 8 | Export model (ONNX) |
| 9 | Save weights to Google Drive |
| 10 | **Streamlit app** — interactive image/video demo |

---

## 🗂️ Dataset

**[Annotated Potholes Image Dataset](https://www.kaggle.com/datasets/chitholian/annotated-potholes-dataset)** (Chitholian, Kaggle)
- 665 road images
- Pascal VOC XML annotations
- Single class: `pothole`

Annotations are auto-converted to YOLO format (`class x_center y_center width height`, normalized 0–1) as part of the notebook — no manual conversion needed.

> **Note:** 665 images is a small dataset for detection from scratch. Expect some variance in results; see [Limitations](#-limitations--next-steps) below.

---

## 📁 Project Structure

```
.
├── pothole_detection_yolo_with_streamlit.ipynb   # Full training pipeline (Colab)
├── app.py                                        # Streamlit inference app
├── requirements.txt                              # All dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Train the model (Google Colab)
