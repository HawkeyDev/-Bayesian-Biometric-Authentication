"""
Step 5 - Apply Bayes' theorem

    P(G|s) = fG(s)*P(G) / ( fG(s)*P(G) + fI(s)*P(I) )

G  : claim is genuine          I  : claim is impostor
s  : SVM probability score for the CLAIMED identity
fG, fI : KDE-estimated score densities (genuine / impostor)
Priors : P(G) = P(I) = 0.5
"""
import numpy as np
from scipy.stats import gaussian_kde


class BayesianScoreCalibrator:
    def __init__(self, p_genuine=0.5, p_impostor=0.5):
        self.p_g = p_genuine      # P(G)
        self.p_i = p_impostor     # P(I)
        self.kde_g = None         # fG(s)
        self.kde_i = None         # fI(s)

    def fit(self, genuine_scores, impostor_scores):
        self.kde_g = gaussian_kde(np.asarray(genuine_scores, float))
        self.kde_i = gaussian_kde(np.asarray(impostor_scores, float))
        return self

    def posterior(self, s):
        """P(G | s) -- the Bayes formula from the slide."""
        s = np.atleast_1d(np.asarray(s, float))
        fg = self.kde_g(s)                      # fG(s)
        fi = self.kde_i(s)                      # fI(s)
        num = fg * self.p_g                     # fG(s) * P(G)
        den = fg * self.p_g + fi * self.p_i     # fG(s)*P(G) + fI(s)*P(I)
        return num / np.maximum(den, 1e-12)     # guard against 0/0



# ======================= DEMO / EVALUATION =======================
import warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X_tr, X_r, y_tr, y_r = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
X_cal, X_te, y_cal, y_te = train_test_split(X_r, y_r, test_size=0.5, random_state=0, stratify=y_r)
svm = SVC(probability=True, random_state=0).fit(X_tr, y_tr)
classes = list(svm.classes_)

def scores(X_, y_):
    P = svm.predict_proba(X_); i = np.arange(len(y_))
    gen = P[i, [classes.index(c) for c in y_]]
    wrong = [rng.choice([c for c in classes if c != t]) for t in y_]
    imp = P[i, [classes.index(c) for c in wrong]]
    return gen, imp

g_cal, i_cal = scores(X_cal, y_cal)
cal = BayesianScoreCalibrator().fit(g_cal, i_cal)
g_te, i_te = scores(X_te, y_te)

line = "=" * 64
print(line); print("STEP 5 - APPLY BAYES' THEOREM"); print(line)
print("\nFORMULA:")
print("  P(G|s) = [ fG(s) x P(G) ] / [ fG(s) x P(G) + fI(s) x P(I) ]")

print("\nWHAT EACH SYMBOL MEANS:")
print("  G       : the claim is genuine")
print("  I       : the claim is an impostor claim")
print("  s       : SVM probability score for the claimed identity")
print("  fG, fI  : KDE-estimated score densities (genuine / impostor)")

print("\nGIVEN VALUES:")
print(f"  P(G) = {cal.p_g}")
print(f"  P(I) = {cal.p_i}")
print(f"  KDE fitted on {len(g_cal)} genuine and {len(i_cal)} impostor calibration scores")

print("\n" + line); print("WORKED EVALUATION (sample claims)"); print(line)
samples = [("Genuine claim ", g_te[0]), ("Genuine claim ", g_te[1]),
           ("Impostor claim", i_te[0]), ("Impostor claim", i_te[1]),
           ("Ambiguous     ", 0.30)]
for k, (name, s) in enumerate(samples, 1):
    s = float(s)
    fg, fi = float(cal.kde_g(s)[0]), float(cal.kde_i(s)[0])
    num = fg * cal.p_g
    den = fg * cal.p_g + fi * cal.p_i
    post = num / den
    print(f"\n[{k}] {name}  s = {s:.4f}")
    print(f"    fG(s) = {fg:.4f}    fI(s) = {fi:.4f}")
    print(f"    numerator   = fG x P(G)            = {fg:.4f} x {cal.p_g} = {num:.4f}")
    print(f"    denominator = fG x P(G) + fI x P(I) = {num:.4f} + {fi*cal.p_i:.4f} = {den:.4f}")
    print(f"    P(G|s) = {num:.4f} / {den:.4f} = {post:.4f}")
    print(f"    Decision: {'ACCEPT (genuine)' if post > 0.5 else 'REJECT (impostor)'}")

pg, pi_ = cal.posterior(g_te), cal.posterior(i_te)
print("\n" + line); print("FINAL EVALUATION (held-out test set)"); print(line)
print(f"  Genuine claims  tested : {len(g_te)}   mean P(G|s) = {pg.mean():.4f}")
print(f"  Impostor claims tested : {len(i_te)}   mean P(G|s) = {pi_.mean():.4f}")
tp, fn = (pg > 0.5).sum(), (pg <= 0.5).sum()
tn, fp = (pi_ <= 0.5).sum(), (pi_ > 0.5).sum()
print(f"  Genuine accepted  : {tp}/{len(pg)}   (FRR = {fn/len(pg):.3%})")
print(f"  Impostor rejected : {tn}/{len(pi_)}   (FAR = {fp/len(pi_):.3%})")
print(f"  Overall accuracy at P(G|s) > 0.5 : {(tp+tn)/(len(pg)+len(pi_)):.3%}")