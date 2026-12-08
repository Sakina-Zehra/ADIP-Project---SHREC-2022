"""
s4_severity_transfer.py  --  severity without SHREC severity labels (CPU).

Part A, on PothRGBD (your labelled data): the step4b CatBoost severity model with ALL Step-3 features vs with
the RGB-ONLY features (the ones that exist on SHREC). Shows what depth contributes, and gives the RGB-only
severity model used in part B. Uses step4b's own functions (grid, grouped CV with time groups, confidence
weights, 5-seed bag, kappa-optimal cut-points), unchanged.
  evaluation: fit train+val -> test if your PothRGBD test features are found (ADIP_OUTPUTS), else train -> val.

Part B, on SHREC (no labels needed): the RGB-only severity model (fitted on all labelled PothRGBD images used
in part A's fit) scores every SHREC pothole twice: from the TRUE outline and from the SegFormer outline.
Agreement between the two (Spearman, weighted kappa) = how much segmentation errors on a new dataset change the
severity output. It does NOT claim the severities are correct on SHREC (no labels exist).

    python s4_severity_transfer.py
"""
import os, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
import shrec_common as sc
import step4_severity as s4
import step4b_severity_ml as s4b

RGB_COLS = ["area_px", "area_frac", "n_blobs", "diam_px_norm", "rough_lap_in", "rough_lap_ratio", "smooth_ratio",
            "chroma_std_in", "dark_in", "pale_cue", "d_a", "d_b", "spec_frac", "water_cue"]
LABELS = os.path.join(sc.ADIP_DIR, "severity_labels.csv")


def pothrgbd_features():
    """train / val from the ADIP repo outputs; test from your Drive outputs if available."""
    F = {s: pd.read_csv(os.path.join(sc.ADIP_DIR, "outputs", f"features_gt_{s}.csv")) for s in ("train", "val")}
    cands = []
    if sc.ADIP_OUTPUTS:
        cands = [os.path.join(sc.ADIP_OUTPUTS, "features_gt_test.csv"), os.path.join(sc.ADIP_OUTPUTS, "features_gt_all.csv")]
    for p in cands:
        if os.path.exists(p):
            T = pd.read_csv(p)
            sp = pd.read_csv(os.path.join(sc.ADIP_DIR, "splits.csv"))
            T = T[T.image_id.isin(sp.image_id[sp.split == "test"])]
            if len(T) > 20:
                F["test"] = T
                print(f"PothRGBD test features found: {p} ({len(T)} images)")
                break
    return F


def fit_gbm(fit, cols, kf_cols=None):
    X = s4b.clean_features(fit[cols])
    y, k = fit.target_cont.values, fit.target_class.values
    w = s4b.sample_weights(fit, kf_cols or [])
    groups = pd.read_csv(os.path.join(sc.ADIP_DIR, "splits.csv")).set_index("image_id")["group"].loc[fit.image_id].values
    grid = [dict(depth=d, lr=0.03, iters=it, l2=3.0) for d in (3, 4, 6) for it in (300, 600, 1000)]
    if sc.SMOKE:
        grid = [dict(depth=3, lr=0.03, iters=30, l2=3.0)]
    cv = []
    for p in grid:
        o = s4b.oof_predict(s4b.make_gbm, p, X, y, w, groups)
        cv.append((spearmanr(o, y)[0], p, o))
    rho, p, o = max(cv, key=lambda t: t[0])
    cuts, _ = s4.fit_thresholds(o, k)
    model = s4b.Bag(s4b.make_gbm, p, range(1 if sc.SMOKE else 5)).fit(X, y, w)
    return model, cuts, dict(params=p, cv_spearman=float(rho), cuts=list(map(float, cuts)))


def predict(model, cuts, F, cols):
    s = model.predict(s4b.clean_features(F.reindex(columns=cols)))
    return s, np.digitize(s, cuts) + 1


def main():
    out_a = os.path.join(sc.D_SEV, "pothrgbd_full_vs_rgb.csv")
    out_b = os.path.join(sc.D_SEV, "shrec_consistency.csv")
    if sc.done(out_a, out_b):
        print("[skip] severity results exist")
        return
    print(f"backend: {s4b.BACKEND}")
    F = pothrgbd_features()
    lab = s4.load_labels(LABELS)
    raw, score_cols, conf_cols = s4b.raters(LABELS)
    extra = [c for c in ["high_disagreement"] + conf_cols if c in raw.columns]
    lab = lab.merge(raw[["image_id"] + extra], on="image_id", how="left")
    ev = "test" if "test" in F else "val"
    fit_splits = ["train", "val"] if ev == "test" else ["train"]
    fit = pd.concat([F[s] for s in fit_splits], ignore_index=True).merge(lab, on="image_id")
    evd = F[ev].merge(lab, on="image_id")
    full_cols = [c for c in F["train"].columns if c not in ("image_id", "error") and pd.api.types.is_numeric_dtype(fit[c])]
    rows, cfg = [], dict(eval_split=ev, fit_splits=fit_splits, rgb_cols=RGB_COLS, backend=s4b.BACKEND)
    models = {}
    for name, cols in (("all features (RGB + depth)", full_cols), ("RGB-only features", RGB_COLS)):
        m, cuts, info = fit_gbm(fit, cols, conf_cols)
        s, c = predict(m, cuts, evd, cols)
        r = s4b.evaluate(s, c, evd.target_cont.values, evd.target_class.values)
        r.update(features=name, fit=" + ".join(fit_splits), eval=ev)
        rows.append(r)
        cfg[name] = info
        models[name] = (m, cuts)
        print(f"PothRGBD {ev}, {name}: Spearman {r['spearman']:.3f}  weighted kappa {r['weighted_kappa']:.3f}")
    A = pd.DataFrame(rows)[["features", "fit", "eval", "n", "spearman", "spearman_ci", "weighted_kappa", "kappa_ci",
                            "exact_acc", "within1_acc"]]

    # ---- part B: SHREC consistency (true outline vs SegFormer outline)
    m, cuts = models["RGB-only features"]
    per, crows = [], []
    for split in ("val", "test"):
        G = pd.read_csv(os.path.join(sc.D_FEAT, f"feat_gt_{split}.csv"))
        P = pd.read_csv(os.path.join(sc.D_FEAT, f"feat_pred_{split}.csv"))
        St = pd.read_csv(sc.seg_stats_file(split))
        found = set(St.image_id[St.seg_found.astype(str).str.lower().isin(["true", "1"])])
        keep = sorted(set(G.image_id) & set(P.image_id) & found)
        G = G.set_index("image_id").loc[keep].reset_index()
        P = P.set_index("image_id").loc[keep].reset_index()
        sg, cg = predict(m, cuts, G, RGB_COLS)
        sp_, cp = predict(m, cuts, P, RGB_COLS)
        src = sc.splits().set_index("image_id").loc[keep, "source"].values
        per.append(pd.DataFrame(dict(image_id=keep, split=split, source=src, score_true_outline=sg,
                                     score_segformer=sp_, class_true_outline=cg, class_segformer=cp)))
    PB = pd.concat(per, ignore_index=True)
    for split in ("val", "test"):
        for subset, g in [("all", PB[PB.split == split])] + [(f"source: {s}", gg) for s, gg in PB[PB.split == split].groupby("source")]:
            if len(g) < 5:
                continue
            crows.append(dict(split=split, subset=subset, n=len(g),
                              spearman=spearmanr(g.score_true_outline, g.score_segformer)[0],
                              weighted_kappa=cohen_kappa_score(g.class_true_outline, g.class_segformer, weights="quadratic")
                              if g.class_true_outline.nunique() > 1 or g.class_segformer.nunique() > 1 else np.nan,
                              exact_agreement=float((g.class_true_outline == g.class_segformer).mean()),
                              class_counts_true=str(g.class_true_outline.value_counts().sort_index().to_dict()),
                              class_counts_segformer=str(g.class_segformer.value_counts().sort_index().to_dict())))
    B = pd.DataFrame(crows)
    sc.write_csv(PB.round(5), os.path.join(sc.D_SEV, "shrec_severity_scores.csv"), index=False)
    sc.write_json(cfg, os.path.join(sc.D_SEV, "config.json"))
    sc.write_csv(A.round(4), out_a, index=False)
    sc.write_csv(B.round(4), out_b, index=False)
    pd.set_option("display.width", 220)
    print("\n" + A.round(3).to_string(index=False))
    print("\nSHREC, severity from true outline vs SegFormer outline:\n" + B.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
