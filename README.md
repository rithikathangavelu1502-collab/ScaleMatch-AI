# ScaleMatch-AI

AI-based multi-scale image localization for semiconductor and FinFET patterns.

## Project Overview

ScaleMatch-AI is a computer-vision-based system designed to localize a high-resolution semiconductor/FinFET reference pattern inside a large search image.

The system handles scale differences between the reference and search images and determines the position of the target pattern.

## Objective

The main objective is to accurately identify the location of a semiconductor/FinFET pattern in a large image with high localization accuracy and low execution time.

## Methodology

The project follows these main steps:

1. Generate synthetic FinFET/semiconductor patterns.
2. Create high-resolution reference images and large search images.
3. Introduce image degradation such as rotation, blur and noise.
4. Perform scale matching between reference and search images.
5. Localize the target using template matching.
6. Compare predicted coordinates with ground-truth coordinates.
7. Calculate localization error, accuracy and runtime.
8. Generate performance analysis graphs.

## Project Structure

```text
ScaleMatch-AI/
│
├── generate_dataset.py
├── localize.py
├── evaluate.py
├── analyze_results.py
├── README.md
│
├── dataset/
│   ├── reference/
│   ├── search/
│   └── metadata/
│
└── results/
    └── plots/
