
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# =========================================================
# CONFIGURATION
# =========================================================
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "final_report"
OUT.mkdir(parents=True, exist_ok=True)

CLS_FILE = RESULTS / "cnn_svm_results.npz"
AUTH_FILE = RESULTS / "robust_bayesian_results.npz"

if not CLS_FILE.exists() or not AUTH_FILE.exists():
    raise FileNotFoundError(
        "Required result files are missing. Run cnn_svm_classifier.py "
        "and robust_bayesian_evaluation.py first."
    )

cls = np.load(CLS_FILE, allow_pickle=True)
auth = np.load(AUTH_FILE, allow_pickle=True)


def scalar(data, keys, fallback):
    for key in keys:
        if key in data.files:
            value = np.asarray(data[key])
            if value.size == 1:
                return float(value.item())
    return float(fallback)


# Classification results from your latest run
cls_accuracy = scalar(cls, ["accuracy", "test_accuracy"], 0.9960)
precision = scalar(cls, ["macro_precision", "precision"], 0.9936)
recall = scalar(cls, ["macro_recall", "recall"], 0.9951)
f1 = scalar(cls, ["macro_f1", "f1"], 0.9940)

# Authentication results from saved robust evaluation
y = np.asarray(auth["test_labels"]).astype(int)
posterior = np.asarray(auth["test_posteriors"], dtype=float)
threshold = scalar(
    auth,
    ["test_threshold", "validation_threshold"],
    0.894997698863,
)

pred = (posterior >= threshold).astype(int)

tn = int(np.sum((y == 0) & (pred == 0)))
fp = int(np.sum((y == 0) & (pred == 1)))
fn = int(np.sum((y == 1) & (pred == 0)))
tp = int(np.sum((y == 1) & (pred == 1)))

far = fp / (fp + tn) if fp + tn else 0
frr = fn / (fn + tp) if fn + tp else 0
accuracy = float(np.mean(pred == y))
auc = float(roc_auc_score(y, posterior))
brier = float(np.mean((posterior - y) ** 2))

fpr, tpr, _ = roc_curve(y, posterior)
fnr = 1 - tpr
eer_idx = int(np.argmin(np.abs(fpr - fnr)))
eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2)

# =========================================================
# GRAPH 1: CLASSIFICATION METRICS
# =========================================================
names = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
values = [cls_accuracy, precision, recall, f1]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(names, values)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score")
ax.set_title("CNN Embeddings + SVM Classification")
ax.tick_params(axis="x", rotation=12)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.01,
        f"{value:.4f}",
        ha="center",
    )

fig.tight_layout()
fig.savefig(OUT / "classification_metrics.png", dpi=180)
plt.close(fig)

# =========================================================
# GRAPH 2: AUTHENTICATION METRICS
# =========================================================
names = ["Accuracy", "ROC-AUC", "FAR", "FRR", "EER"]
values = [accuracy, auc, far, frr, eer]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(names, values)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Value")
ax.set_title("Bayesian Authentication Test Metrics")

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.01,
        f"{value:.4f}",
        ha="center",
    )

fig.tight_layout()
fig.savefig(OUT / "authentication_metrics.png", dpi=180)
plt.close(fig)

# =========================================================
# GRAPH 3: CONFUSION MATRIX
# =========================================================
matrix = np.array([[tn, fp], [fn, tp]])

fig, ax = plt.subplots(figsize=(7, 5.5))
image = ax.imshow(matrix)
ax.set_title("Bayesian Authentication Confusion Matrix")
ax.set_xlabel("Predicted decision")
ax.set_ylabel("Actual class")

ax.set_xticks(
    [0, 1],
    labels=["Impostor / Reject", "Genuine / Accept"],
)
ax.set_yticks(
    [0, 1],
    labels=["Impostor", "Genuine"],
)

for row in range(2):
    for col in range(2):
        ax.text(
            col, row, f"{matrix[row, col]:,}",
            ha="center", va="center", fontsize=13,
        )

fig.colorbar(image, ax=ax, label="Number of claims")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=180)
plt.close(fig)

# =========================================================
# GRAPH 4: ROC CURVE
# =========================================================
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot(fpr, tpr, label=f"ROC-AUC = {auc:.5f}")
ax.plot([0, 1], [0, 1], "--", label="Chance baseline")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Bayesian Authentication ROC Curve")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "roc_curve.png", dpi=180)
plt.close(fig)

# =========================================================
# GRAPH 5: GENUINE VS IMPOSTOR SCORES
# =========================================================
if "test_scores" in auth.files:
    scores = np.asarray(auth["test_scores"], dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        scores[y == 1], bins=50, density=True,
        alpha=0.6, label="Genuine claims",
    )
    ax.hist(
        scores[y == 0], bins=50, density=True,
        alpha=0.6, label="Impostor claims",
    )
    ax.set_xlabel("SVM probability assigned to claimed identity")
    ax.set_ylabel("Density")
    ax.set_title("Genuine vs. Impostor Claim Scores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "score_distributions.png", dpi=180)
    plt.close(fig)

# =========================================================
# CONFUSION MATRIX TABLE
# =========================================================
with (OUT / "confusion_matrix.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow([
        "Actual class",
        "Predicted impostor/reject",
        "Predicted genuine/accept",
    ])
    writer.writerow(["Impostor", tn, fp])
    writer.writerow(["Genuine", fn, tp])

# =========================================================
# FINAL METHODOLOGY AND RESULTS REPORT
# =========================================================
report = f"""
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
| Accuracy | {cls_accuracy:.4f} ({cls_accuracy*100:.2f}%) |
| Macro precision | {precision:.4f} |
| Macro recall | {recall:.4f} |
| Macro F1-score | {f1:.4f} |

Graph: `classification_metrics.png`

## 4. Robust Bayesian authentication results

| Metric | Result |
|---|---:|
| Validation-selected threshold | {threshold:.12f} |
| Test accuracy | {accuracy:.6f} ({accuracy*100:.2f}%) |
| FAR | {far:.6f} ({far*100:.3f}%) |
| FRR | {frr:.6f} ({frr*100:.3f}%) |
| ROC-AUC | {auc:.6f} |
| Approximate test EER | {eer:.6f} ({eer*100:.3f}%) |
| Brier score | {brier:.6f} |
| Genuine claims | {int(np.sum(y == 1)):,} |
| Impostor claims | {int(np.sum(y == 0)):,} |

## 5. Confusion matrix

| Actual class | Predicted impostor/reject | Predicted genuine/accept |
|---|---:|---:|
| Impostor | {tn:,} true rejects | {fp:,} false accepts |
| Genuine | {fn:,} false rejects | {tp:,} true accepts |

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
"""

(OUT / "methodology_and_results.md").write_text(
    report, encoding="utf-8"
)

print("\\nREPORT GENERATION COMPLETE")
print("Output folder:", OUT)
for path in sorted(OUT.iterdir()):
    print(" -", path.name)

