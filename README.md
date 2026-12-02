# salem-mineral-dl-segmentation

Companion code and reproducible workflow for the manuscript **Multi-Source Geospatial Data Integration and Deep Learning-Based Segmentation for Mineral Identification and Mapping in Salem District, Tamil Nadu, India** (*Computers & Geosciences*).

## Overview
This repository provides a modular workflow to:
1. Preprocess, reproject, normalize, and align multi-source geospatial layers (e.g., multispectral/hyperspectral remote sensing bands, geological/lithological layers, and topographic/geophysical rasters).
2. Create training/validation/test patches and segmentation masks for mineral identification.
3. Train a deep learning semantic segmentation model and save checkpoints.
4. Run inference across the study area to export georeferenced mineral segmentation maps and accuracy metrics.

## Repository Structure
```text
salem-mineral-dl-segmentation/
├── LICENSE
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml
└── src/
    ├── __init__.py
    ├── preprocess.py
    ├── train.py
    ├── predict.py
    └── evaluate.py

