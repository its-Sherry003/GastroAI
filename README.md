---
title: ColonAI Cancer Detection
emoji: 🔬
colorFrom: teal
colorTo: blue
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# 🔬 ColonAI — Colon Cancer Detection System

A deep learning diagnostic tool for automated colon cancer detection
using two complementary medical imaging modalities.

## Models

| Model          | Dataset              | Task                            | Architecture      | Performance |
| -------------- | -------------------- | ------------------------------- | ----------------- | ----------- |
| EfficientNetB0 | Colon Histopathology | Binary (ACA vs Normal)          | Transfer Learning | —           |
| DenseNet121    | GI Endoscopy         | 3-Class (Normal/Colitis/Polyps) | Transfer Learning | —           |

## Features

- Upload histopathology slides or endoscopy images
- Automatic prediction with confidence scores
- Grad-CAM explainability heatmaps showing model attention
- Clinical interpretation of results
- Supports both imaging modalities in one app

## How to Use

1. Upload a medical image (histopathology slide or endoscopy photo)
2. Select the correct dataset type
3. Click Analyse Image
4. Review the prediction, Grad-CAM heatmap, and confidence chart

## Disclaimer

This tool is for **research and educational purposes only**.
It does not constitute medical advice and must not replace
professional clinical diagnosis by a qualified healthcare provider.

## Authors

**Namembwa Sherry & Kayiwa Rahim**
School of Computing and Informatics Technology
Makerere University, Kampala, Uganda — 2026
