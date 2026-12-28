SMS Spam Detection with Multi-Kernel 1D-CNN

Term project for Introduction to Deep Learning. This repository implements and evaluates a lightweight multi-kernel 1D Convolutional Neural Network (1D-CNN) in PyTorch for SMS spam classification on the UCI SMS Spam Collection, benchmarked against a TF-IDF + Logistic Regression baseline.

Key Results (Held-Out Test Set, n = 836)

Model Configuration

Accuracy

Precision

Recall

F1-Score

ROC-AUC

PR-AUC

TF-IDF + LogReg (Baseline)

0.9821

0.9369

0.9286

0.9327

0.9905

0.9745

1D-CNN (Unweighted, t = 0.50)

0.9868

0.9810

0.9196

0.9493

0.9854

0.9684

1D-CNN (Weighted, t = 0.50)

0.9868

0.9720

0.9286

0.9498

0.9849

0.9660

1D-CNN (Weighted, t = 0.51)

0.9868

0.9720

0.9286

0.9498

0.9849

0.9660

Confusion Matrix (Weighted 1D-CNN, t = 0.51): TN = 721, FP = 3, FN = 8, TP = 104 (11 total errors).

Quick Start (Google Colab / Local)

Open the notebook in Google Colab (CPU or T4 GPU).

Run all cells to automatically download the UCI SMS Spam Collection, train the baseline and 1D-CNN models, and generate figures in figures/.
