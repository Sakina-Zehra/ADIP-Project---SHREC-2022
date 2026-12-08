"""
s2_features.py  --  ADIP Step 3 features on SHREC (CPU).

Uses step3_features.compute_features UNCHANGED. SHREC has no depth, so the depth map passed in is all-NaN:
every depth- and cm-based feature (depth_*, z_cm, area_cm2, length/width/diam_cm, stones) comes out NaN, and the
RGB/shape features (area, diameter in pixels, roughness, smoothness, colour, darkness, water cue) are computed
exactly as on PothRGBD.

Per split (calib / val / test):
    features/feat_pred_<split>.csv   features of the SegFormer region given to CatBoost (every image)
    features/feat_gt_<split>.csv     features of the TRUE pothole outline (images that contain potholes)

    python s2_features.py [--workers 2]
"""
import argparse, os, warnings
import numpy as np, pandas as pd, cv2
from concurrent.futures import ProcessPoolExecutor
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
import shrec_common as sc
import step3_features as s3            # original ADIP feature code

NAN_DEPTH = np.full((sc.H, sc.W), np.nan, np.float32)


def job(args):
    iid, packed = args
    cv2.setNumThreads(1)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    try:
        rgb = sc.read_rgb(iid)
        m = sc.pothole_gt(iid) if packed is None else np.unpackbits(packed)[:sc.H * sc.W].reshape(sc.H, sc.W)
        f = s3.compute_features(rgb, NAN_DEPTH, m)
        f["image_id"] = iid
        return f
    except Exception as ex:
        return dict(image_id=iid, error=repr(ex))


def run(jobs, workers):
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(job, jobs, chunksize=8))
    else:
        res = [job(j) for j in jobs]
    err = [r for r in res if "error" in r]
    if err:
        print(f"!! {len(err)} images failed, e.g. {err[:2]}")
    F = pd.DataFrame([r for r in res if "error" not in r])
    return s3.add_water_cue(F) if len(F) else F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    S = sc.splits().set_index("image_id")
    for split in ("calib", "val", "test"):
        fp = os.path.join(sc.D_FEAT, f"feat_pred_{split}.csv")
        fg = os.path.join(sc.D_FEAT, f"feat_gt_{split}.csv")
        if sc.done(fp, fg):
            print(f"[skip] features for {split} exist")
            continue
        cf = sc.mask_file(split, "cand")
        if not os.path.exists(cf):
            raise SystemExit(f"{cf} not found -- run  python s1_segformer.py predict  first")
        z = np.load(cf)
        P = run([(str(i), pk) for i, pk in zip(z["ids"], z["packed"])], a.workers)
        ids_pot = [i for i in z["ids"].astype(str) if bool(S.at[i, "has_pothole"])]
        G = run([(i, None) for i in ids_pot], a.workers)
        sc.write_csv(P.round(5), fp, index=False)
        sc.write_csv(G.round(5), fg, index=False)
        print(f"[ok] {split}: predicted-region features {len(P)} images, true-outline features {len(G)} images")


if __name__ == "__main__":
    main()
