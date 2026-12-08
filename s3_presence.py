"""
s3_presence.py  --  CatBoost stage on SHREC: "does this image contain a pothole?" (CPU).

Same CatBoost set-up as ADIP step4b_severity_ml.py: same hyper-parameter grid (depth 3/4/6 x 300/600/1000
iterations, lr 0.03, l2 3), 5-fold cross-validation for the choice, decision cut-point fitted on out-of-fold
predictions, final model = average of 5 seeds, SHAP importance. Only the TARGET changes, because SHREC has no
severity labels: target = pothole present (1) / absent (0), from the ground-truth masks. Loss = Logloss (binary).

Fitted on the 'calib' images (official TRAIN images held out from SegFormer training, so the features come from
SegFormer predictions on unseen images), evaluated on the official VAL and TEST splits.

Methods compared (same images):
    segformer_only     SegFormer alone: score = highest pothole probability, decision = SegFormer kept a region
    catboost_full      CatBoost on step3 features of the SegFormer region + SegFormer confidence   (main)
    catboost_step3     CatBoost on step3 features only
    logistic_full      logistic regression on the same features as catboost_full (linear baseline, like step4b ridge)

Results for ALL images, and for the DNIT source alone (cracks-and-potholes-in-road): one camera, with and without
potholes, so the result cannot come from recognising which source dataset an image belongs to.

    python s3_presence.py
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
import shrec_common as sc
import step4b_severity_ml as s4b         # original ADIP CatBoost set-up (backend, grid values, seeds)

BACKEND = s4b.BACKEND
SEG_COLS = ["seg_max_prob", "seg_mean_prob_cand", "seg_found", "cand_is_fallback"]
DROP = {"image_id", "error"}
GRID = [dict(depth=d, lr=0.03, iters=it, l2=3.0) for d in (3, 4, 6) for it in (300, 600, 1000)]   # = step4b
N_SEEDS = 5


def make_clf(p, seed):
    if sc.SMOKE:
        p = dict(p, iters=30)
    if BACKEND == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(depth=p["depth"], learning_rate=p["lr"], iterations=p["iters"], l2_leaf_reg=p["l2"],
                                  loss_function="Logloss", random_seed=seed, verbose=0, allow_writing_files=False)
    if BACKEND == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(max_depth=p["depth"], num_leaves=2 ** p["depth"] - 1, learning_rate=p["lr"],
                              n_estimators=p["iters"], reg_lambda=p["l2"], min_child_samples=15, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=p["depth"], learning_rate=p["lr"], max_iter=p["iters"],
                                          l2_regularization=p["l2"], min_samples_leaf=15, random_state=seed)


def make_logit(p=None, seed=0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), max_iter=5000))


class Bag:
    def __init__(self, maker, p, seeds):
        self.models = [maker(p, s) for s in seeds]

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)


def oof(maker, p, X, y, seeds=(0,)):
    out = np.zeros(len(y))
    k = min(5, int(min(np.bincount(y))))
    for tr, te in StratifiedKFold(n_splits=max(k, 2), shuffle=True, random_state=0).split(X, y):
        out[te] = Bag(maker, p, seeds).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return out


def best_cut(score, y):
    """cut-point maximising F1 on out-of-fold scores (the binary counterpart of step4b's kappa-optimal cuts)"""
    cands = np.unique(np.percentile(score, np.arange(1, 100, 1)))
    f = [f1_score(y, (score >= t).astype(int), zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f))])


def load(split):
    P = pd.read_csv(os.path.join(sc.D_FEAT, f"feat_pred_{split}.csv"))
    Sg = pd.read_csv(sc.seg_stats_file(split))
    S = sc.splits()[["image_id", "source", "has_pothole"]]
    D = S.merge(Sg, on="image_id").merge(P, on="image_id", how="left")
    D["y"] = D.has_pothole.astype(str).str.lower().isin(["true", "1"]).astype(int)
    for c in ("seg_found", "cand_is_fallback"):
        D[c] = D[c].astype(str).str.lower().isin(["true", "1"]).astype(float)
    return D.sort_values("image_id").reset_index(drop=True)


def metrics(y, score, pred):
    y, score, pred = np.asarray(y), np.asarray(score, float), np.asarray(pred).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    two = len(np.unique(y)) == 2
    r = dict(n=len(y), n_pothole=int(y.sum()),
             auc=roc_auc_score(y, score) if two else np.nan,
             avg_precision=average_precision_score(y, score) if two else np.nan,
             f1=f1_score(y, pred, zero_division=0), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
             specificity=tn / max(tn + fp, 1), accuracy=(tp + tn) / max(len(y), 1))
    if two and len(y) >= 10:
        r["auc_ci"] = "%.3f-%.3f" % s4b.boot_ci_stat(lambda a, b: roc_auc_score(a, b), y, score)
        r["f1_ci"] = "%.3f-%.3f" % s4b.boot_ci_stat(lambda a, b: f1_score(a, b, zero_division=0), y, pred)
    return r


def main():
    res_f = os.path.join(sc.D_PRES, "results.csv")
    if sc.done(res_f):
        print(f"[skip] {res_f} exists")
        return
    print(f"backend: {BACKEND}")
    fit = load("calib")
    feat3 = [c for c in fit.columns if c not in DROP | set(SEG_COLS) | {"source", "has_pothole", "y"}
             and not c.startswith("seg_") and pd.api.types.is_numeric_dtype(fit[c]) and fit[c].notna().any()]
    sets = {"catboost_full": feat3 + SEG_COLS, "catboost_step3": feat3}
    y = fit.y.values
    print(f"fit on calib: {len(fit)} images ({y.sum()} with potholes), {len(feat3)} step3 features + {len(SEG_COLS)} SegFormer")
    models, cfg = {}, dict(backend=BACKEND, n_fit=len(fit), n_fit_pothole=int(y.sum()), step3_features=feat3,
                           seg_features=SEG_COLS)
    for name, cols in sets.items():
        X = fit[cols]
        cv = []
        for p in GRID:
            o = oof(make_clf, p, X, y)
            cv.append((roc_auc_score(y, o), p, o))
            print(f"  {name} cv {p}: AUC {cv[-1][0]:.3f}")
        auc, p, o = max(cv, key=lambda t: t[0])
        cut = best_cut(o, y)
        models[name] = (Bag(make_clf, p, range(N_SEEDS)).fit(X, y), cols, cut)
        cfg[name] = dict(params=p, cv_auc=float(auc), cut=cut)
        print(f"{name}: chosen {p} (CV AUC {auc:.3f}), cut-point {cut:.3f}")
    cols = sets["catboost_full"]
    o = oof(make_logit, None, fit[cols], y)
    models["logistic_full"] = (Bag(make_logit, None, [0]).fit(fit[cols], y), cols, best_cut(o, y))
    cfg["logistic_full"] = dict(cv_auc=float(roc_auc_score(y, o)), cut=models["logistic_full"][2])

    rows, scores = [], []
    for split in ("val", "test"):
        D = load(split)
        out = {"segformer_only": (D.seg_max_prob.values, D.seg_found.values.astype(int))}
        for name, (m, c, cut) in models.items():
            s = m.predict(D[c])
            out[name] = (s, (s >= cut).astype(int))
        for name, (s, pr) in out.items():
            for subset, sel in (("all", np.ones(len(D), bool)), ("DNIT only", (D.source == sc.DNIT).values)):
                if sel.sum() == 0:
                    continue
                r = metrics(D.y.values[sel], s[sel], pr[sel])
                r.update(split=split, subset=subset, method=name)
                rows.append(r)
            for src, g in D.groupby("source"):
                sel = (D.source == src).values
                r = metrics(D.y.values[sel], s[sel], pr[sel])
                r.update(split=split, subset=f"source: {src}", method=name)
                rows.append(r)
            scores.append(pd.DataFrame(dict(image_id=D.image_id, split=split, source=D.source, method=name,
                                            y=D.y, score=s, pred=pr)))
    R = pd.DataFrame(rows)
    lead = ["split", "subset", "method", "n", "n_pothole", "auc", "auc_ci", "avg_precision", "f1", "f1_ci", "precision",
            "recall", "specificity", "accuracy"]
    R = R[[c for c in lead if c in R.columns]]
    sc.write_csv(pd.concat(scores).round(5), os.path.join(sc.D_PRES, "scores.csv"), index=False)

    # importance of the main model (SHAP for CatBoost, as step4b; else permutation)
    m, c, _ = models["catboost_full"]
    Dt = load("test")
    if BACKEND == "catboost":
        from catboost import Pool
        imp = np.mean([np.abs(mm.get_feature_importance(Pool(Dt[c]), type="ShapValues")[:, :-1]).mean(0)
                       for mm in m.models], axis=0)
        imp = pd.Series(imp, index=c, name="mean_abs_shap")
    else:
        from sklearn.inspection import permutation_importance
        Xi = Dt[c].fillna(fit[c].median())
        pi = permutation_importance(m.models[0], Xi, Dt.y.values, n_repeats=10, random_state=0, scoring="roc_auc")
        imp = pd.Series(pi.importances_mean, index=c, name="permutation_drop_in_auc")
    sc.write_csv(imp.sort_values(ascending=False).round(5).to_frame(), os.path.join(sc.D_PRES, "importance_test.csv"))
    sc.write_json(cfg, os.path.join(sc.D_PRES, "config.json"))
    sc.write_csv(R.round(4), res_f, index=False)
    pd.set_option("display.width", 250)
    print(R[R.subset.isin(["all", "DNIT only"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
