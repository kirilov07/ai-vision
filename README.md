<div align="center">

# AI Vision

### Computer vision and AI inference — object detection, emotion recognition, image processing

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logoColor=black)
![OpenCV](https://img.shields.io/badge/opencv-%235C3EE8.svg?style=for-the-badge&logo=opencv&logoColor=white)
![CUDA](https://img.shields.io/badge/cuda-000000.svg?style=for-the-badge&logo=nVIDIA&logoColor=76B900)

</div>

Each folder is a focused demo: working code, explanation of the model and pipeline, and a screenshot or video of the output. All projects run on standard hardware (CPU) unless marked `[CUDA]`.

---

## Projects

| Folder | Model / Library | What it does |
|--------|----------------|-------------|
| [yolov8](./yolov8/) | YOLOv8 (Ultralytics) | Real-time object detection — 80 COCO classes |
| [deepface](./deepface/) | DeepFace | Facial emotion recognition, age/gender estimation |
| [opencv](./opencv/) | OpenCV | Image processing fundamentals — filters, contours, color |

---

## Setup

```bash
git clone https://github.com/kirilov07/ai-vision
cd ai-vision
pip install -r requirements.txt
```

Each subfolder has its own README with specific instructions.

---

## Hardware

These projects run on:
- Any machine with Python 3.10+ and a webcam
- NVIDIA Jetson Orin Nano (CUDA-accelerated inference — see S.Y.N.A.P.S.E)

---

<div align="center">

Built by [Kiril Kirilov Kirilov](https://github.com/kirilov07) — Embedded Systems & AI Engineer

</div>
