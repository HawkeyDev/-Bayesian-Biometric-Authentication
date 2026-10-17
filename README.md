# AI-Driven Biometric Authentication Through Bayesian Inference and Probability

## Overview
This project explores biometric authentication using facial embeddings and Bayesian probability-based decision-making. It uses the Labeled Faces in the Wild (LFW) dataset and CNN-based feature extraction.

## Methodology
1. Prepare and preprocess facial images.
2. Extract 512-dimensional facial embeddings using a pretrained FaceNet/InceptionResnetV1 model.
3. Train and evaluate a CNN-feature-based SVM classifier.
4. Estimate genuine and impostor score distributions using Kernel Density Estimation (KDE).
5. Select an authentication threshold using validation data.
6. Evaluate authentication performance on held-out test data.

## Technologies
- Python
- PyTorch
- facenet-pytorch
- scikit-learn
- NumPy
- Matplotlib

## Evaluation
The current experimental run reported:
- Classification accuracy: 99.60%
- Authentication test accuracy: 99.69%
- False Acceptance Rate (FAR): 0.304%
- False Rejection Rate (FRR): 0.397%
- Authentication ROC-AUC: 0.9994

These are experimental results for the current dataset split and evaluation protocol, not a guarantee of real-world biometric performance.

## Project Structure
- `src/` — Source code for preprocessing, feature extraction, classification, and authentication evaluation.
- `final_report/` — Methodology report, graphs, and evaluation outputs, if generated.

## Dataset and Models
The dataset and saved model files are excluded from this repository. Review the source scripts and obtain the LFW dataset before reproducing the experiments.

## Limitations
The evaluation uses a sampled impostor-claim protocol. Results should not be interpreted as proof of generalization to unseen identities or real-world authentication conditions.

## Disclaimer
This project is intended for academic research and experimentation, not production biometric security.
