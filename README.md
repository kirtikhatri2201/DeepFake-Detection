# Reliability-Aware Masked Depthfake Network (RA-MDN) for Deepfake Detection

## Overview

This project presents a Reliability-Aware Masked Depthfake Network (RA-MDN), an RGB-guided depth-feature fusion approach for deepfake detection.

The project investigates whether a reliability-aware fusion mechanism can improve the robustness of the Masked Depthfake Network (MDN), which uses an RGB-derived hard binary mask to guide depth-feature selection.

The proposed RA-MDN introduces a constrained soft gate, six depth-quality descriptors, and a deterministic RGB fallback to adapt the contribution of depth features when depth information is missing or invalid.

Four model variants are implemented and compared:

- **RGB-only:** MobileNetV2 visual baseline.
- **Hard-mask MDN:** Two-stream MDN with a hard RGB-derived mask.
- **Soft-gate MDN:** Two-stream MDN with a bounded soft gate.
- **RA-MDN:** Soft gate with six depth-quality descriptors and RGB fallback.

## Research Objective

The main objective is to investigate the robustness of RGB-guided depth-feature fusion when estimated depth information is degraded, corrupted, missing, or unreliable.

The study evaluates clean-data performance, robustness to deterministic corruptions, cross-manipulation generalisation, video-level predictions, and computational cost.

## Dataset and Depth Estimation

- **Dataset:** FaceForensics++ H.264 C23 (`xdxd003/ff-c23`)
- **Manipulations:** Deepfakes, Face2Face, FaceShifter, FaceSwap, and NeuralTextures.
- **Input:** Four sampled frames per video.
- **Image Resolution:** 224 × 224 pixels.
- **Depth Estimation:** Depth Anything V2 Small.
- **Data Splitting:** Source-video pairs are group-separated to reduce identity and video leakage.

The experiments use a reduced C23 subset of the FaceForensics++ dataset.

## Proposed RA-MDN Approach

RA-MDN estimates depth reliability using six depth-quality descriptors:

1. Mean
2. Standard deviation (contrast)
3. Mean absolute gradient
4. High-frequency energy
5. Fraction of near-zero pixels
6. Dynamic range

These descriptors contribute to a learned gate bounded between zero and one.

The gate controls the contribution of depth features. When depth information is missing, non-finite, or nearly constant/invalid, the depth contribution is set to zero, allowing the model to fall back to RGB information.

## Methodology

The experimental pipeline consists of:

1. Sampling four frames from each video.
2. Detecting and cropping face regions.
3. Resizing face crops to 224 × 224 pixels.
4. Estimating monocular depth using Depth Anything V2 Small.
5. Processing RGB and depth through the selected model variant.
6. Applying the corresponding feature-fusion mechanism.
7. Producing calibrated REAL/FAKE predictions.
8. Evaluating frame-level and video-level performance.

Models were trained using AdamW, class-weighted cross-entropy, and a ReduceLROnPlateau learning-rate schedule. Three random seeds were used: 42, 1337, and 2026.

## Experimental Results

The following results are reported in the research paper based on the reduced FaceForensics++ C23 experimental subset.

### Clean Frame-Level Performance

| Model | Accuracy | Balanced Accuracy | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| RGB-only | 0.811 | 0.818 | 0.877 | 0.911 |
| Hard-mask MDN | 0.831 | 0.824 | 0.892 | 0.913 |
| Soft-gate MDN | 0.795 | 0.818 | 0.864 | 0.910 |
| **RA-MDN** | **0.843** | **0.836** | **0.901** | **0.920** |

### Corruption-Averaged Performance

| Model | Balanced Accuracy | ROC-AUC |
|---|---:|---:|
| RGB-only | 0.718 | 0.816 |
| Hard-mask MDN | 0.726 | 0.821 |
| Soft-gate MDN | 0.715 | 0.826 |
| **RA-MDN** | **0.738** | **0.822** |

Across 33 corruption conditions, RA-MDN achieved a mean balanced accuracy of 0.738 compared with 0.726 for hard-mask MDN.

### Cross-Manipulation and Video-Level Results

| Model | NeuralTextures Holdout Balanced Accuracy | NeuralTextures Holdout ROC-AUC | Video Balanced Accuracy | Video ROC-AUC |
|---|---:|---:|---:|---:|
| RGB-only | 0.634 | 0.710 | 0.846 | 0.941 |
| Hard-mask MDN | 0.629 | 0.725 | 0.845 | 0.944 |
| Soft-gate MDN | Not reported | Not reported | 0.842 | 0.939 |
| **RA-MDN** | **0.635** | **0.726** | **0.848** | **0.945** |

Video-level predictions are obtained by averaging frame-wise predictions and do not explicitly model temporal structure.

## Computational Cost

| Model | Parameters | FP32 Size | Latency per Image (Batch 16) |
|---|---:|---:|---:|
| RGB-only | 2.58M | 9.86 MB | 0.96 ms |
| Hard-mask MDN | 5.17M | 19.72 MB | 1.92 ms |
| Soft-gate MDN | 5.27M | 20.09 MB | 1.91 ms |
| RA-MDN | 5.27M | 20.11 MB | 1.96 ms |

Measurements were reported using an NVIDIA T4 GPU.

## Project Structure

```text
RA-MDN-Deepfake-Detection/
│
├── README.md
│
├── notebook/
│   └── RA_MDN_Implementation.ipynb
│
├── research_paper/
│   └── Minor_Project_Research_Paper.pdf
│
├── report/
│   └── Minor_Project_Report.pdf
│
├── presentation/
│   └── Minor_Project_Presentation.pptx
│
└── dataset/
    └── README.md
```

## Project Resources

- **Kaggle Notebook:** [Add Kaggle Notebook Link]
- **Dataset:** [Add Kaggle Dataset Link]
- **Research Paper:** Available in the `research_paper` folder.
- **Project Report:** Available in the `report` folder.
- **Presentation:** Available in the `presentation` folder.

## How to Run

1. Open the Kaggle notebook using the link provided above.
2. Open the linked Kaggle dataset.
3. Configure the dataset paths as required by the notebook.
4. Install or use the required dependencies.
5. Execute the notebook cells in sequence to reproduce the implementation and experiments.

## Limitations and Future Work

The current research identifies several limitations:

- Experiments are based on H.264 C23 data and do not cover all RAW and C40 compression settings.
- Depth Anything V2 Small is used instead of the FaceDepth checkpoint from the original MDN work.
- Global depth statistics cannot reliably identify all depth degradation types, particularly misalignment, blur, and noise.
- Video-level evaluation uses frame-wise prediction averaging and does not explicitly model temporal structure.
- Inter-dataset evaluation on datasets such as Celeb-DF and DFDC is outside the scope of the current study.

Future work includes improved depth-reliability estimation, RGB-depth co-registration, additional compression settings, inter-dataset evaluation, and temporal video modelling.

## Team Members

- Kirti
- Varnika Nimesh
- Bhoomi
- Adeeba Khan

**Department:** Artificial Intelligence and Data Sciences  
**Institution:** Indira Gandhi Delhi Technical University for Women (IGDTUW), New Delhi, India.

## Acknowledgements

This project builds upon previous research on RGB-depth feature fusion and the Masked Depthfake Network (MDN). Refer to the accompanying research paper for the complete references and original source attribution.

## Disclaimer

This repository is intended for academic and educational purposes. Dataset access and reuse are subject to the original dataset provider's terms and licence. Model predictions should not be treated as definitive proof that media is authentic or manipulated.
