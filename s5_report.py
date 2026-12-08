"""
s5_report.py  --  final tables + figures for the paper (CPU). Re-runnable any time (it only reads results).

Segmentation metrics are the ones of ADIP step5_compare_all.py (boundary F1 and instance matching imported
from it): per-image Dice / IoU with bootstrap CI, pixel precision / recall, boundary F1 (6 px), instance
precision / recall / F1 at IoU >= 0.5, plus the prior-mask baseline. Dice is reported on images that contain
potholes (as on PothRGBD, where every image had one); pothole-free images are reported as the share where
SegFormer wrongly drew a pothole.

Writes final/report.md, final/tables/*.csv, final/figures/*.png + .pdf
"""
import os, json
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
import shrec_common as sc
import step5_compare_all as s5           # original ADIP metric code

TAB = os.path.join(sc.D_FINAL, "tables")
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def save_fig(fig, name):
    for ext in ("png", "pdf"):
        p = os.path.join(sc.D_FIG, f"{name}.{ext}")
        sc._atomic(p, lambda t: fig.savefig(t, dpi=300, bbox_inches="tight", format=ext), "." + ext)
    plt.close(fig)


def seg_rows(name, masks, ids, gts):
    rows = []
    for i in ids:
        p, g = masks.get(i, np.zeros((sc.H, sc.W), np.uint8)), gts[i]
        d, j = sc.pc.dice_iou(p, g)
        tp, fp, fn = s5.match(sc.dc.components(p, 300), sc.dc.components(g, 20))
        pb, gb = p > 0, g > 0
        rows.append(dict(image_id=i, dice=d, iou=j, bf1=s5.boundary_f1(p, g), tp=tp, fp=fp, fn=fn,
                         ptp=float((pb & gb).sum()), pfp=float((pb & ~gb).sum()), pfn=float((~pb & gb).sum())))
    return pd.DataFrame(rows)


def seg_summary(name, R):
    lo, hi = sc.pc.boot_ci(R.dice.values)
    TP, FP, FN = R.tp.sum(), R.fp.sum(), R.fn.sum()
    ip, ir = TP / max(TP + FP, 1), TP / max(TP + FN, 1)
    return dict(method=name, n=len(R), dice=R.dice.mean(), dice_ci=f"{lo:.3f}-{hi:.3f}", iou=R.iou.mean(),
                pixel_precision=R.ptp.sum() / max(R.ptp.sum() + R.pfp.sum(), 1),
                pixel_recall=R.ptp.sum() / max(R.ptp.sum() + R.pfn.sum(), 1), boundary_f1=R.bf1.mean(),
                inst_precision_iou50=ip, inst_recall_iou50=ir, inst_f1_iou50=2 * ip * ir / max(ip + ir, 1e-9),
                hit_iou50=float((R.iou >= 0.5).mean()))


def overlay(rgb, m, colour):
    out = rgb.copy()
    tint = np.zeros_like(rgb); tint[:] = colour
    a = (m > 0)[..., None]
    out = np.where(a, (0.55 * out + 0.45 * tint).astype(np.uint8), out)
    cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, colour, 2)
    return out


def md_table(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def main():
    S = sc.splits()
    cfg = json.load(open(os.path.join(sc.D_MODELS, "segformer_rgb_s1_config.json")))
    lines = ["# SHREC 2022 (Pothole Mix): ADIP pipeline results" + (" [SMOKE TEST]" if sc.SMOKE else ""), ""]
    cnt = pd.crosstab(S.role, S.has_pothole.map({True: "with pothole", False: "no pothole"}), margins=True)
    sc.write_csv(cnt, os.path.join(TAB, "split_counts.csv"))
    lines += ["## Data", "", "Official SHREC split; 20% of the official train split ('calib') is held out from SegFormer "
              "training to fit CatBoost.", "", md_table(cnt.reset_index()), "",
              f"SegFormer: RGB, {cfg.get('epochs_run')} epochs run of a {cfg.get('epochs_budget')}-epoch budget "
              f"(same number of optimisation steps as the PothRGBD run), threshold {cfg.get('threshold')}, "
              f"min area {cfg.get('min_area')} px (both chosen on val).", ""]

    # ---------------- segmentation
    tr = sc.ids("seg_train")
    prior = np.mean([sc.pothole_gt(i) for i in tr], axis=0)
    va = sc.ids("val"); gva = sc.gt_masks(va)
    tb = max(np.arange(0.05, 0.9, 0.05), key=lambda t: sc.dc.mean_dice({i: prior > t for i in va}, gva))
    seg_tab, per_src, per_img = [], [], {}
    for split in ("val", "test"):
        ids_ = sc.ids(split)
        gts = sc.gt_masks(ids_)
        pot = [i for i in ids_ if gts[i].any()]
        neg = [i for i in ids_ if not gts[i].any()]
        M = sc.load_masks(sc.mask_file(split, "final"))
        R = seg_rows("SegFormer RGB", M, pot, gts)
        per_img[split] = R.assign(source=S.set_index("image_id").loc[R.image_id, "source"].values)
        row = seg_summary("SegFormer RGB", R)
        row["false_pothole_on_pothole_free_images"] = float(np.mean([M[i].any() for i in neg])) if neg else np.nan
        row["n_pothole_free_images"] = len(neg)
        Rb = seg_rows("prior-mask baseline", {i: (prior > tb).astype(np.uint8) for i in ids_}, pot, gts)
        rb = seg_summary("prior-mask baseline", Rb)
        for r in (row, rb):
            r["split"] = split
            seg_tab.append(r)
        for src, g in per_img[split].groupby("source"):
            per_src.append(dict(split=split, source=src, n=len(g), dice=g.dice.mean(), iou=g.iou.mean()))
    T = pd.DataFrame(seg_tab)
    T = T[["split", "method", "n", "dice", "dice_ci", "iou", "pixel_precision", "pixel_recall", "boundary_f1",
           "inst_precision_iou50", "inst_recall_iou50", "inst_f1_iou50", "hit_iou50",
           "false_pothole_on_pothole_free_images", "n_pothole_free_images"]]
    sc.write_csv(T.round(4), os.path.join(TAB, "segmentation.csv"), index=False)
    PS = pd.DataFrame(per_src)
    sc.write_csv(PS.round(4), os.path.join(TAB, "segmentation_by_source.csv"), index=False)
    lines += ["## Segmentation (images that contain potholes)", "", md_table(T.round(3)), "",
              "### Dice by source", "", md_table(PS.round(3)), ""]

    # ---------------- presence (CatBoost)
    pres = os.path.join(sc.D_PRES, "results.csv")
    if os.path.exists(pres):
        P = pd.read_csv(pres)
        main_t = P[P.subset.isin(["all", "DNIT only"])]
        sc.write_csv(main_t, os.path.join(TAB, "presence.csv"), index=False)
        sc.write_csv(P[P.subset.str.startswith("source")], os.path.join(TAB, "presence_by_source.csv"), index=False)
        lines += ["## Pothole present? (image level)", "",
                  "'DNIT only' = cracks-and-potholes-in-road: one camera, with and without potholes (no source shortcut).",
                  "", md_table(main_t.round(3)), ""]

    # ---------------- severity
    a, b = os.path.join(sc.D_SEV, "pothrgbd_full_vs_rgb.csv"), os.path.join(sc.D_SEV, "shrec_consistency.csv")
    if os.path.exists(a):
        A, B = pd.read_csv(a), pd.read_csv(b)
        sc.write_csv(A, os.path.join(TAB, "severity_pothrgbd_full_vs_rgb.csv"), index=False)
        sc.write_csv(B, os.path.join(TAB, "severity_shrec_consistency.csv"), index=False)
        lines += ["## Severity", "", "### PothRGBD: all features vs RGB-only features (human labels)", "", md_table(A.round(3)),
                  "", "### SHREC: severity from the true outline vs from the SegFormer outline (RGB-only model, no labels)",
                  "", md_table(B.round(3)), ""]

    # ---------------- figures
    log_p = os.path.join(sc.D_MODELS, "segformer_rgb_s1_train_log.csv")
    if os.path.exists(log_p):
        L = pd.read_csv(log_p)
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        ax.plot(L.epoch, L.val_dice, marker="o", ms=3, label="val Dice (thr 0.5)")
        ax2 = ax.twinx(); ax2.plot(L.epoch, L.loss, color="0.6", lw=1, label="train loss")
        ax.set_xlabel("epoch"); ax.set_ylabel("val Dice"); ax2.set_ylabel("train loss", color="0.4")
        ax2.spines["right"].set_visible(True)
        save_fig(fig, "fig_training_curve")

    R = per_img["test"].sort_values("dice").reset_index(drop=True)
    if len(R):
        pick = [R.image_id.iloc[-1], R.image_id.iloc[int(0.75 * (len(R) - 1))], R.image_id.iloc[(len(R) - 1) // 2], R.image_id.iloc[0]]
        M = sc.load_masks(sc.mask_file("test", "final"))
        fig, axes = plt.subplots(len(pick), 3, figsize=(6.6, 1.75 * len(pick)))
        for r, (i, rn) in enumerate(zip(pick, ["Best", "Good", "Typical", "Failure"])):
            rgb = cv2.cvtColor(sc.read_rgb(i), cv2.COLOR_BGR2RGB)
            dd = float(R.dice[R.image_id == i].iloc[0])
            src = R.source[R.image_id == i].iloc[0]
            for c, (img, t) in enumerate([(rgb, f"RGB ({src})"), (overlay(rgb, sc.pothole_gt(i), (0, 255, 0)), "Ground truth"),
                                          (overlay(rgb, M[i], (255, 60, 60)), f"SegFormer  Dice {dd:.2f}")]):
                ax = axes[r, c]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                if r == 0:
                    ax.set_title(["RGB", "Ground truth", "SegFormer (RGB)"][c], fontsize=8)
                if c == 0:
                    ax.text(6, 22, src, color="w", fontsize=5.5, bbox=dict(fc="k", alpha=0.5, lw=0, pad=1))
                if c == 2:
                    ax.text(6, 22, f"Dice {dd:.2f}", color="w", fontsize=6, bbox=dict(fc="k", alpha=0.5, lw=0, pad=1))
                if c == 0:
                    ax.set_ylabel(rn, fontsize=8)
        fig.tight_layout(pad=0.3)
        save_fig(fig, "fig_segmentation_examples")

    sp = os.path.join(sc.D_PRES, "scores.csv")
    if os.path.exists(sp):
        Sc = pd.read_csv(sp)
        Sc = Sc[Sc.split == "test"]
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
        names = {"catboost_full": "SegFormer + CatBoost", "catboost_step3": "CatBoost (Step-3 features only)",
                 "segformer_only": "SegFormer alone", "logistic_full": "Logistic regression"}
        for ax, (title, sel) in zip(axes, [("All test images", Sc.source.notna()), ("DNIT source only", Sc.source == sc.DNIT)]):
            for m, lab in names.items():
                g = Sc[sel & (Sc.method == m)]
                if g.y.nunique() < 2:
                    continue
                fpr, tpr, _ = roc_curve(g.y, g.score)
                ax.plot(fpr, tpr, lw=1.2, label=f"{lab} (AUC {roc_auc_score(g.y, g.score):.3f})")
            ax.plot([0, 1], [0, 1], ls=":", color="0.6", lw=0.8)
            ax.set_title(title); ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
            ax.legend(fontsize=5.5, loc="lower right")
        fig.tight_layout()
        save_fig(fig, "fig_presence_roc")
    ip = os.path.join(sc.D_PRES, "importance_test.csv")
    if os.path.exists(ip):
        imp = pd.read_csv(ip, index_col=0).iloc[:, 0].sort_values(ascending=False).head(15)[::-1]
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.barh(imp.index, imp.values, color="#3B6EA8")
        ax.set_xlabel(imp.name.replace("_", " "))
        save_fig(fig, "fig_presence_importance")
    ss = os.path.join(sc.D_SEV, "shrec_severity_scores.csv")
    if os.path.exists(ss):
        V = pd.read_csv(ss)
        V = V[V.split == "test"]
        fig, ax = plt.subplots(figsize=(3.4, 3.0))
        for src, g in V.groupby("source"):
            ax.scatter(g.score_true_outline, g.score_segformer, s=8, alpha=0.7, label=src)
        lo, hi = np.nanmin(V[["score_true_outline", "score_segformer"]].values), np.nanmax(V[["score_true_outline", "score_segformer"]].values)
        ax.plot([lo, hi], [lo, hi], ls=":", color="0.5", lw=0.8)
        ax.set_xlabel("severity score, true outline"); ax.set_ylabel("severity score, SegFormer outline")
        ax.legend(fontsize=5.5)
        save_fig(fig, "fig_severity_consistency")

    sc.write_text("\n".join(lines), os.path.join(sc.D_FINAL, "report.md"))
    print("\n".join(lines))
    print(f"\n[ok] report: {os.path.join(sc.D_FINAL, 'report.md')}\n     figures: {sc.D_FIG}")


if __name__ == "__main__":
    main()
