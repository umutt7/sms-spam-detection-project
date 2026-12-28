# SMS Spam Classification with 1D-CNN

A lightweight PyTorch 1D Convolutional Neural Network (1D-CNN) for binary SMS spam classification on the **UCI SMS Spam Collection** dataset, benchmarked against a classical **TF-IDF + Logistic Regression** baseline.

## Overview

- **Dataset:** UCI SMS Spam Collection (5,572 messages — 86.6% Ham, 13.4% Spam)
- **Split:** Stratified 70% Train / 15% Validation / 15% Test (no data leakage)
- **Models Compared:**
  - **Baseline:** TF-IDF (unigrams + bigrams, 5,000 features) + Logistic Regression (`class_weight="balanced"`)
  - **Main Model:** Multi-kernel PyTorch 1D-CNN (`kernel_size=3, 5`, `embed_dim=64`, `dropout=0.3`)
  - **Ablation:** Unweighted vs. Class-Weighted `BCEWithLogitsLoss` (`pos_weight = N_ham / N_spam`) + Validation PR-Curve Threshold Tuning

## Test Set Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LogReg (Baseline) | 0.9821 | 0.9369 | 0.9286 | 0.9327 | 0.9905 | 0.9745 |
| 1D-CNN (Unweighted, t=0.50) | 0.9868 | 0.9810 | 0.9196 | 0.9493 | 0.9854 | 0.9684 |
| 1D-CNN (Weighted, t=0.50) | 0.9868 | 0.9720 | 0.9286 | 0.9498 | 0.9849 | 0.9660 |
| **1D-CNN (Weighted, t=0.51)** | **0.9868** | **0.9720** | **0.9286** | **0.9498** | **0.9849** | **0.9660** |

### Confusion Matrix (Weighted 1D-CNN, t=0.51)

- **True Negatives (Ham → Ham):** 721
- **False Positives (Ham → Spam):** 3
- **False Negatives (Spam → Ham):** 8
- **True Positives (Spam → Spam):** 104
- **Total Errors:** 11 / 836 test messages

## How to Run

1. Open the `.ipynb` notebook in **Google Colab**.
2. Run all cells (`Runtime → Run all`). The script automatically downloads the UCI dataset, trains both models, evaluates metrics, and saves plots under `figures/`.

## Course Information

- **Course:** Introduction to Deep Learning
- **Framework:** PyTorch, Scikit-Learn, Pandas, Matplotlib, Seaborn
