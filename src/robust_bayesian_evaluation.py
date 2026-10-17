
from pathlib import Path

import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    brier_score_loss,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "lfw_embeddings.npz"
MODEL_PATH = ROOT / "models" / "bayesian_auth_model.joblib"
RESULTS_PATH = ROOT / "results" / "robust_bayesian_results.npz"

N_IMPOSTORS = 10
RANDOM_STATE = 42
EPS = 1e-12

# Priors used by the existing Bayesian model.
# These are modeling assumptions, not the trial proportions.
PRIOR_GENUINE = 0.5
PRIOR_IMPOSTOR = 0.5

# ============================================================
# 2. LOAD DATA AND EXISTING MODEL
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Bayesian model not found: {MODEL_PATH}")

data = np.load(DATA_PATH, allow_pickle=True)

X = data["embeddings"].astype(np.float32)
y = data["labels"]

saved = joblib.load(MODEL_PATH)

scaler = saved["scaler"]
svm = saved["svm"]
kde_genuine = saved["kde_genuine"]
kde_impostor = saved["kde_impostor"]

original_threshold = float(saved["threshold"])

indices = np.arange(len(y))

# Recreate the original held-out test partition.
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Split training data into fit and validation partitions.
fit_idx, val_idx = train_test_split(
    train_idx,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y[train_idx],
)

print("Training partition:", len(fit_idx))
print("Validation partition:", len(val_idx))
print("Held-out test partition:", len(test_idx))

# ============================================================
# 3. BAYESIAN POSTERIOR CALCULATION
# ============================================================

def bayesian_posterior(scores):
    """
    Estimate P(genuine | score) using KDE likelihoods
    and the configured prior probabilities.
    """
    scores = np.asarray(scores, dtype=float)

    likelihood_genuine = np.maximum(
        kde_genuine(scores), EPS
    )

    likelihood_impostor = np.maximum(
        kde_impostor(scores), EPS
    )

    numerator = likelihood_genuine * PRIOR_GENUINE

    denominator = (
        numerator
        + likelihood_impostor * PRIOR_IMPOSTOR
    )

    return numerator / np.maximum(denominator, EPS)


# ============================================================
# 4. GENERATE GENUINE AND IMPOSTOR CLAIMS
# ============================================================

def generate_trials(sample_indices, seed):
    """
    For each image, generate:
      - one genuine identity claim
      - up to N_IMPOSTORS distinct impostor claims

    The already-trained SVM is used without retraining.
    """

    rng = np.random.default_rng(seed)

    features = scaler.transform(X[sample_indices])
    actual_labels = y[sample_indices]

    probabilities = svm.predict_proba(features)
    classes = svm.classes_

    class_to_index = {
        label: index for index, label in enumerate(classes)
    }

    genuine_scores = []
    impostor_scores = []

    for row, actual_identity in enumerate(actual_labels):

        # Genuine claim: the claimed identity is correct.
        actual_column = class_to_index[actual_identity]

        genuine_scores.append(
            probabilities[row, actual_column]
        )

        # Impostor claims: sample different identities.
        alternatives = classes[classes != actual_identity]

        selected_claims = rng.choice(
            alternatives,
            size=min(N_IMPOSTORS, len(alternatives)),
            replace=False,
        )

        for claimed_identity in selected_claims:
            claimed_column = class_to_index[claimed_identity]

            impostor_scores.append(
                probabilities[row, claimed_column]
            )

    genuine_scores = np.asarray(genuine_scores, dtype=float)
    impostor_scores = np.asarray(impostor_scores, dtype=float)

    scores = np.concatenate([
        genuine_scores,
        impostor_scores,
    ])

    labels = np.concatenate([
        np.ones(len(genuine_scores), dtype=int),
        np.zeros(len(impostor_scores), dtype=int),
    ])

    return genuine_scores, impostor_scores, scores, labels


# ============================================================
# 5. SELECT THRESHOLD USING VALIDATION DATA ONLY
# ============================================================

val_genuine, val_impostor, val_scores, val_labels = (
    generate_trials(val_idx, seed=123)
)

val_posteriors = bayesian_posterior(val_scores)

# Use quantiles to form candidate thresholds from observed
# validation posterior scores. This avoids selecting infinity
# or an ROC endpoint directly.
candidate_thresholds = np.unique(
    np.quantile(
        val_posteriors,
        np.linspace(0.001, 0.999, 2000),
    )
)

candidate_thresholds = candidate_thresholds[
    (candidate_thresholds > 0.0)
    & (candidate_thresholds < 1.0)
]

if len(candidate_thresholds) == 0:
    raise RuntimeError(
        "No interior validation thresholds found. "
        "Inspect the posterior score distribution."
    )

best_threshold = None
best_difference = float("inf")
best_far = None
best_frr = None

impostor_mask = val_labels == 0
genuine_mask = val_labels == 1

for candidate in candidate_thresholds:
    accepted = val_posteriors >= candidate

    candidate_far = float(
        np.mean(accepted[impostor_mask])
    )

    candidate_frr = float(
        np.mean(~accepted[genuine_mask])
    )

    difference = abs(candidate_far - candidate_frr)

    # If several thresholds tie, prefer the one with lower
    # combined validation error, then the higher threshold.
    if (
        difference < best_difference
        or (
            np.isclose(difference, best_difference)
            and candidate_far + candidate_frr
            < best_far + best_frr
        )
    ):
        best_difference = difference
        best_threshold = float(candidate)
        best_far = candidate_far
        best_frr = candidate_frr

threshold = best_threshold
validation_far = best_far
validation_frr = best_frr

validation_auc = float(
    roc_auc_score(val_labels, val_posteriors)
)

print("\n========== VALIDATION RESULTS ==========")
print("Genuine claims:", len(val_genuine))
print("Impostor claims:", len(val_impostor))
print(f"Selected threshold: {threshold:.12f}")
print(f"Validation FAR: {validation_far:.6f}")
print(f"Validation FRR: {validation_frr:.6f}")
print(f"Validation ROC-AUC: {validation_auc:.6f}")
print(f"FAR-FRR difference: {best_difference:.6f}")

if threshold >= 0.99:
    print(
        "\nWARNING: Selected threshold is near 1.0. "
        "Posterior saturation may be affecting threshold selection."
    )

# ============================================================
# 6. FINAL EVALUATION ON HELD-OUT TEST DATA
# ============================================================

test_genuine, test_impostor, test_scores, test_labels = (
    generate_trials(test_idx, seed=456)
)

test_posteriors = bayesian_posterior(test_scores)

# Freeze the threshold chosen on validation data.
predictions = (test_posteriors >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    test_labels,
    predictions,
    labels=[0, 1],
).ravel()

far = float(fp / (fp + tn)) if (fp + tn) else 0.0
frr = float(fn / (fn + tp)) if (fn + tp) else 0.0

accuracy = float(np.mean(predictions == test_labels))

auc = float(
    roc_auc_score(test_labels, test_posteriors)
)

brier = float(
    brier_score_loss(test_labels, test_posteriors)
)

# Descriptive test EER. It does not select the threshold.
test_fpr, test_tpr, _ = roc_curve(
    test_labels,
    test_posteriors,
)

test_fnr = 1.0 - test_tpr

eer_index = np.argmin(np.abs(test_fpr - test_fnr))

eer = float(
    (test_fpr[eer_index] + test_fnr[eer_index]) / 2
)

print("\n========== FINAL TEST RESULTS ==========")
print("Genuine claims:", len(test_genuine))
print("Impostor claims:", len(test_impostor))
print(f"Validation-selected threshold: {threshold:.12f}")
print(f"Accuracy: {accuracy:.6f}")
print(f"FAR: {far:.6f}")
print(f"FRR: {frr:.6f}")
print(f"ROC-AUC: {auc:.6f}")
print(f"Approximate test EER: {eer:.6f}")
print(f"Brier score: {brier:.6f}")

print("\nConfusion matrix counts:")
print("True accepts:", tp)
print("False rejects:", fn)
print("False accepts:", fp)
print("True rejects:", tn)

# ============================================================
# 7. SAVE RESULTS WITHOUT OVERWRITING THE MODEL
# ============================================================

np.savez_compressed(
    RESULTS_PATH,
    validation_threshold=threshold,
    validation_far=validation_far,
    validation_frr=validation_frr,
    validation_auc=validation_auc,
    test_labels=test_labels,
    test_scores=test_scores,
    test_posteriors=test_posteriors,
    test_threshold=threshold,
    accuracy=accuracy,
    far=far,
    frr=frr,
    auc=auc,
    eer=eer,
    brier=brier,
    tp=tp,
    tn=tn,
    fp=fp,
    fn=fn,
    original_threshold=original_threshold,
    n_impostors=N_IMPOSTORS,
)

print("\nResults saved to:")
print(RESULTS_PATH)
print("Existing model file was not modified.")
