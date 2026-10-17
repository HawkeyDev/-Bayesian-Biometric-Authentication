
from pathlib import Path

import joblib
import numpy as np

from scipy.stats import gaussian_kde
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "lfw_embeddings.npz"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EPS = 1e-12

# Equal priors match the balanced validation-trial design.
PRIOR_GENUINE = 0.5
PRIOR_IMPOSTOR = 0.5

# --------------------------------------------------
# 2. Load existing CNN embeddings
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Missing embeddings: {DATA_PATH}")

data = np.load(DATA_PATH, allow_pickle=True)
X = data["embeddings"].astype(np.float32)
y = data["labels"]

indices = np.arange(len(y))

# Reproduce the established held-out test split.
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y,
)

fit_idx, val_idx = train_test_split(
    train_idx,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y[train_idx],
)

# --------------------------------------------------
# 3. Fit SVM using training data only
# --------------------------------------------------

scaler = StandardScaler()
X_fit = scaler.fit_transform(X[fit_idx])
X_val = scaler.transform(X[val_idx])
X_test = scaler.transform(X[test_idx])

y_fit = y[fit_idx]
y_val = y[val_idx]
y_test = y[test_idx]

svm = SVC(
    kernel="rbf",
    C=1.0,
    probability=True,
    random_state=RANDOM_STATE,
)
svm.fit(X_fit, y_fit)

classes = svm.classes_
class_to_index = {label: i for i, label in enumerate(classes)}

# --------------------------------------------------
# 4. Generate identity-claim scores
# --------------------------------------------------

def make_claim_scores(features, actual_labels, seed):
    """Return one genuine and one random impostor score per image."""
    rng = np.random.default_rng(seed)
    probabilities = svm.predict_proba(features)

    genuine_scores = []
    impostor_scores = []

    for row, actual in enumerate(actual_labels):
        genuine_col = class_to_index[actual]
        genuine_scores.append(probabilities[row, genuine_col])

        alternatives = classes[classes != actual]
        claimed_identity = rng.choice(alternatives)
        impostor_col = class_to_index[claimed_identity]
        impostor_scores.append(probabilities[row, impostor_col])

    return (
        np.asarray(genuine_scores, dtype=float),
        np.asarray(impostor_scores, dtype=float),
    )


val_genuine, val_impostor = make_claim_scores(
    X_val, y_val, seed=123
)

test_genuine, test_impostor = make_claim_scores(
    X_test, y_test, seed=456
)

# --------------------------------------------------
# 5. Fit score likelihoods on validation data
# --------------------------------------------------

# KDE estimates p(score | genuine) and p(score | impostor).
# These are score likelihoods, not SVM identity posteriors.

kde_genuine = gaussian_kde(val_genuine)
kde_impostor = gaussian_kde(val_impostor)

def bayesian_posterior(scores):
    """Compute P(genuine | score) using Bayes' theorem."""
    scores = np.asarray(scores, dtype=float)

    likelihood_g = np.maximum(kde_genuine(scores), EPS)
    likelihood_i = np.maximum(kde_impostor(scores), EPS)

    numerator = likelihood_g * PRIOR_GENUINE
    denominator = (
        numerator + likelihood_i * PRIOR_IMPOSTOR
    )

    return numerator / np.maximum(denominator, EPS)


# --------------------------------------------------
# 6. Select threshold on validation trials only
# --------------------------------------------------

val_scores = np.concatenate([val_genuine, val_impostor])
val_labels = np.concatenate([
    np.ones(len(val_genuine), dtype=int),
    np.zeros(len(val_impostor), dtype=int),
])

val_posteriors = bayesian_posterior(val_scores)

fpr_val, tpr_val, thresholds_val = roc_curve(
    val_labels, val_posteriors
)
fnr_val = 1.0 - tpr_val

valid = np.isfinite(thresholds_val)

if not np.any(valid):
    raise RuntimeError("No finite validation thresholds found.")

eer_idx = np.argmin(
    np.where(
        valid,
        np.abs(fpr_val - fnr_val),
        np.inf,
    )
)
threshold = float(thresholds_val[eer_idx])

print("--- VALIDATION RESULTS ---")
print(f"Genuine score mean:  {val_genuine.mean():.6f}")
print(f"Impostor score mean: {val_impostor.mean():.6f}")
print(f"Bayesian threshold:  {threshold:.6f}")
print(f"Validation FAR:      {fpr_val[eer_idx]:.4f}")
print(f"Validation FRR:      {fnr_val[eer_idx]:.4f}")

# --------------------------------------------------
# 7. Evaluate held-out test trials
# --------------------------------------------------

test_scores = np.concatenate([test_genuine, test_impostor])
test_labels = np.concatenate([
    np.ones(len(test_genuine), dtype=int),
    np.zeros(len(test_impostor), dtype=int),
])

test_posteriors = bayesian_posterior(test_scores)
accepted = test_posteriors >= threshold

far = float(np.mean(accepted[test_labels == 0]))
frr = float(np.mean(~accepted[test_labels == 1]))
auc = float(roc_auc_score(test_labels, test_posteriors))
brier = float(brier_score_loss(test_labels, test_posteriors))
accuracy = float(np.mean(accepted == test_labels))

print("\n--- BAYESIAN AUTHENTICATION TEST RESULTS ---")
print("Genuine trials:", len(test_genuine))
print("Impostor trials:", len(test_impostor))
print(f"Threshold:  {threshold:.6f}")
print(f"Accuracy:   {accuracy:.4f}")
print(f"FAR:        {far:.4f}")
print(f"FRR:        {frr:.4f}")
print(f"ROC-AUC:    {auc:.4f}")
print(f"Brier:      {brier:.4f}")

# --------------------------------------------------
# 8. Save model and results
# --------------------------------------------------

joblib.dump(
    {
        "scaler": scaler,
        "svm": svm,
        "kde_genuine": kde_genuine,
        "kde_impostor": kde_impostor,
        "prior_genuine": PRIOR_GENUINE,
        "prior_impostor": PRIOR_IMPOSTOR,
        "threshold": threshold,
        "random_state": RANDOM_STATE,
    },
    MODEL_DIR / "bayesian_auth_model.joblib",
)

np.savez_compressed(
    RESULTS_DIR / "bayesian_auth_results.npz",
    test_labels=test_labels,
    test_posteriors=test_posteriors,
    test_scores=test_scores,
    threshold=threshold,
    accuracy=accuracy,
    far=far,
    frr=frr,
    auc=auc,
    brier_score=brier,
    validation_far=float(fpr_val[eer_idx]),
    validation_frr=float(fnr_val[eer_idx]),
)

print("\nSaved model: models/bayesian_auth_model.joblib")
print("Saved results: results/bayesian_auth_results.npz")
