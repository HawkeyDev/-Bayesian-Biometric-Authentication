
# AI-Driven Biometric Authentication Through Bayesian Inference and Probability

## 1. Objective
Build a face-based identity classifier and verify identity claims using
SVM probability evidence and Bayesian inference.

## 2. Methodology

1. **Dataset:** Labeled Faces in the Wild (LFW) cropped face images.
2. **Feature extraction:** Pretrained FaceNet/InceptionResnetV1 extracts
   512-dimensional face embeddings.
3. **Data partition:** Stratified 75% development and 25% held-out test
   partition, using random seed 42. The development data is split into
   fitting and validation subsets.
4. **Identity classification:** StandardScaler and an RBF-kernel SVM
   classify the identities. The SVM probability assigned to a claimed
   identity is used as verification evidence.
5. **Claim generation:** Each validation/test image has one genuine
   claim and ten distinct randomly sampled impostor identity claims.
6. **Likelihood estimation:** KDE estimates p(s|G) for genuine scores
   and p(s|I) for impostor scores using validation trials.
7. **Bayesian inference:**

   P(G|s) = p(s|G)P(G) /
   [p(s|G)P(G) + p(s|I)P(I)]

   G represents a genuine claim, I an impostor claim, and s the SVM
   score for the claimed identity. The implementation assumes equal
   priors P(G)=P(I)=0.5.
8. **Threshold selection:** The threshold is selected using validation
   trials by finding the point where validation FAR and FRR are closest.
   The fixed threshold is then applied to the held-out test set.
9. **Evaluation:** Accuracy, FAR, FRR, ROC-AUC, approximate EER,
   Brier score, and confusion matrix.

## 3. CNN + SVM classification results

| Metric | Result |
|---|---:|
| Accuracy | 0.9960 (99.60%) |
| Macro precision | 0.9936 |
| Macro recall | 0.9951 |
| Macro F1-score | 0.9940 |

Graph: `classification_metrics.png`

## 4. Robust Bayesian authentication results

| Metric | Result |
|---|---:|
| Validation-selected threshold | 0.894997698863 |
| Test accuracy | 0.996873 (99.69%) |
| FAR | 0.003042 (0.304%) |
| FRR | 0.003968 (0.397%) |
| ROC-AUC | 0.999414 |
| Approximate test EER | 0.004365 (0.437%) |
| Brier score | 0.004045 |
| Genuine claims | 756 |
| Impostor claims | 7,560 |

## 5. Confusion matrix

| Actual class | Predicted impostor/reject | Predicted genuine/accept |
|---|---:|---:|
| Impostor | 7,537 true rejects | 23 false accepts |
| Genuine | 3 false rejects | 753 true accepts |

See `confusion_matrix.png` and `confusion_matrix.csv`.

## 6. Metric interpretation
- **Accuracy:** fraction of all claims classified correctly.
- **FAR:** fraction of impostor claims incorrectly accepted.
- **FRR:** fraction of genuine claims incorrectly rejected.
- **ROC-AUC:** ability to rank genuine claims above impostor claims across thresholds.
- **EER:** approximate point where FAR and FRR are equal, calculated here
  descriptively from the test ROC.
- **Brier score:** mean squared error between posterior estimates and
  trial labels; lower is better, but it does not alone prove calibration.

## 7. Limitations
- This is closed-set LFW identity classification: test identities are
  represented in training. It does not establish performance on identities
  entirely unseen during training.
- Ten sampled impostor claims per image is not the standard LFW pairs
  protocol; results depend on this experimental design.
- Equal priors of 0.5/0.5 differ from the 1:10 test-trial proportions and
  may not represent deployment prevalence. Do not claim calibrated
  real-world posterior probabilities without further calibration analysis.
- EER is descriptive and was not used to choose the threshold.
- Spoofing and presentation attacks were not evaluated.

## 8. Conclusion
The system combines pretrained CNN embeddings, SVM identity probabilities,
KDE-based score likelihoods, Bayes' theorem, and validation-based threshold
selection. The reported metrics exceed the 80% numerical target under this
experiment's protocols. The limitations above should accompany the results
in the final presentation.
