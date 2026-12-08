"""
shrec_common.py  --  shared helpers for running the ADIP pipeline (SegFormer -> step3 features -> CatBoost)
on SHREC 2022 / Pothole Mix.

The ORIGINAL ADIP code (Sakina-Zehra/ADIP-Project, pinned commit) is imported, not copied:
    pothole_common, dl_common, step2c_segformer, step3_features, step4_severity, step4b_severity_ml
so the model, loss, augmentation, test-time augmentation, mask clean-up, features and CatBoost set-up are
literally the same functions that produced the PothRGBD results.

Environment variables (set by the Colab notebook):
    SHREC_DATA    folder of the prepared dataset (images/, masks/, index.csv)   default /content/shrec_prepared
    SHREC_OUT     folder for ALL outputs (Google Drive)                          default /content/drive/MyDrive/shrec2022/run
    ADIP_DIR      folder of the pinned ADIP-Project checkout                      default /content/ADIP-Project
    ADIP_OUTPUTS  optional: your old Drive outputs folder (for PothRGBD test features)
    SHREC_SMOKE   "1" = tiny smoke test (a few images, 1 epoch) written to a separate folder

Mask values in the prepared dataset: 0 background, 1 crack, 2 pothole.
"""
import os, sys, json, tempfile
import numpy as np, pandas as pd, cv2

DATA = os.environ.get("SHREC_DATA", "/content/shrec_prepared")
OUT = os.environ.get("SHREC_OUT", "/content/drive/MyDrive/shrec2022/run")
ADIP_DIR = os.environ.get("ADIP_DIR", "/content/ADIP-Project")
ADIP_OUTPUTS = os.environ.get("ADIP_OUTPUTS", "")
SMOKE = os.environ.get("SHREC_SMOKE", "0") == "1"
if SMOKE:
    OUT = OUT.rstrip("/") + "_smoke"

if ADIP_DIR not in sys.path:
    sys.path.insert(0, ADIP_DIR)
import pothole_common as pc          # noqa: E402  (original ADIP code)
import dl_common as dc               # noqa: E402

W, H = pc.W, pc.H                     # 640 x 480, same as PothRGBD
SEED = 42
CALIB_FRAC = 0.20                     # share of the official TRAIN split held out to fit CatBoost
DNIT = "cracks-and-potholes-in-road"  # the one source with pothole AND pothole-free images from the same camera

# ---------------------------------------------------------------- output layout (all on Drive)
D_MODELS = os.path.join(OUT, "models")
D_MASKS = os.path.join(OUT, "masks")
D_FEAT = os.path.join(OUT, "features")
D_PRES = os.path.join(OUT, "presence")
D_SEV = os.path.join(OUT, "severity")
D_FINAL = os.path.join(OUT, "final")
D_FIG = os.path.join(D_FINAL, "figures")
SPLITS = os.path.join(OUT, "splits_with_calib.csv")
for _d in (OUT, D_MODELS, D_MASKS, D_FEAT, D_PRES, D_SEV, D_FINAL, D_FIG):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------- atomic writes (a disconnect never leaves half a file)
def _atomic(path, write_fn, suffix):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=suffix)
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_csv(df, path, **kw):
    _atomic(path, lambda t: df.to_csv(t, **kw), ".csv")


def write_json(obj, path):
    def w(t):
        with open(t, "w") as f:
            json.dump(obj, f, indent=2, default=float)
    _atomic(path, w, ".json")


def write_text(s, path):
    def w(t):
        with open(t, "w", encoding="utf-8") as f:
            f.write(s)
    _atomic(path, w, ".txt")


def save_masks(path, ids, masks):
    _atomic(path, lambda t: dc.save_masks(t, ids, masks), ".npz")


def load_masks(path):
    return dc.load_masks(path)


def done(*paths):
    return all(os.path.exists(p) for p in paths)


def banner(s):
    print("\n" + "=" * 100 + f"\n{s}" + ("   [SMOKE TEST]" if SMOKE else "") + "\n" + "=" * 100, flush=True)


# ---------------------------------------------------------------- dataset
def load_index():
    p = os.path.join(DATA, "index.csv")
    if not os.path.exists(p):
        sys.exit(f"{p} not found -- extract shrec_prepared_640x480_v2.tar first (notebook cell 'data').")
    I = pd.read_csv(p)
    I["has_pothole"] = I["has_pothole"].astype(str).str.lower().isin(["true", "1"])
    return I.set_index("image_id", drop=False)


def make_splits(I):
    """Official SHREC split kept as is. Inside the official TRAIN split, a stratified CALIB part (20%, by
    source x pothole-present) is held out from SegFormer training: SegFormer predicts it like unseen data and
    CatBoost is fitted on those predictions (fitting it on SegFormer's own training images would be biased)."""
    rng = np.random.default_rng(SEED)
    role = I["split"].copy()
    tr = I[I.split == "train"]
    for _, g in tr.groupby([tr.source, tr.has_pothole]):
        ids = g.image_id.to_numpy()
        rng.shuffle(ids)
        k = int(round(CALIB_FRAC * len(ids)))
        role.loc[ids[:k]] = "calib"
        role.loc[ids[k:]] = "seg_train"
    S = pd.DataFrame(dict(image_id=I.image_id, split=I.split, role=role.values, source=I.source,
                          has_pothole=I.has_pothole))
    if SMOKE:                                     # tiny, but with potholes AND pothole-free images in every role
        keep = []
        for r, n in (("seg_train", 24), ("calib", 16), ("val", 16), ("test", 16)):
            g = S[S.role == r]
            pos, neg = g[g.has_pothole], g[~g.has_pothole]
            keep += list(pos.sample(n=min(n // 2, len(pos)), random_state=0).image_id)
            keep += list(neg.sample(n=min(n - n // 2, len(neg)), random_state=0).image_id)
        S = S[S.image_id.isin(keep)]
    return S.reset_index(drop=True)


def splits():
    """Frozen: created once, then always read back (identical across sessions)."""
    if os.path.exists(SPLITS):
        return pd.read_csv(SPLITS)
    S = make_splits(load_index())
    write_csv(S, SPLITS, index=False)
    return S


def ids(role):
    S = splits()
    return list(S.image_id[S.role == role])


def read_rgb(iid):
    img = cv2.imread(os.path.join(DATA, "images", f"{iid}.jpg"), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"missing image {iid}")
    return img                                    # BGR 480x640, like pc.load_rgb


def read_cls(iid):
    m = cv2.imread(os.path.join(DATA, "masks", f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"missing mask {iid}")
    return m


def pothole_gt(iid):
    return (read_cls(iid) == 2).astype(np.uint8)


def gt_masks(id_list):
    return {i: pothole_gt(i) for i in id_list}


def mask_file(split, kind="final"):
    """kind: final = SegFormer mask (val-tuned threshold + clean-up), cand = region given to CatBoost."""
    return os.path.join(D_MASKS, f"segformer_rgb_s1_{split}_{kind}.npz")


def seg_stats_file(split):
    return os.path.join(D_MASKS, f"segformer_rgb_s1_{split}_stats.csv")


def summary():
    S = splits()
    print(pd.crosstab(S.role, S.has_pothole.map({True: "pothole", False: "no pothole"}), margins=True))
