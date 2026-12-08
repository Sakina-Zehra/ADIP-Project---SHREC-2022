"""
s1_segformer.py  --  SegFormer pothole segmentation on SHREC 2022 (GPU).  Resumable.

IDENTICAL to ADIP step2c_segformer.py (imported, not copied): SegFormer-B2 (ADE-pretrained), BCE + Dice loss,
AdamW (lr 6e-5, decoder x10), warm-up + poly schedule, batch 8, same augmentations, early stopping on val Dice,
flip test-time augmentation, threshold + minimum area chosen on VAL, same mask clean-up.
Differences (forced by the data):
  * input = RGB (SHREC has no depth) -> this is the RGB variant of step2c
  * target = pothole pixels (mask value 2); cracks and background = 0
  * training budget = the SAME number of optimisation steps and the same early-stopping patience (in steps) as
    the PothRGBD run (80 epochs x 646 images); SHREC's train set is ~4x larger, so this is ~20 epochs
  * SegFormer trains on 'seg_train' (official train minus the 20% 'calib' part used to fit CatBoost)

Resume: a checkpoint is written to Drive after EVERY epoch; if Colab disconnects, re-running continues from the
last finished epoch. Prediction writes one file per split and skips splits already done.

    python s1_segformer.py train
    python s1_segformer.py predict
"""
import argparse, os, sys, time, math, json
import numpy as np, pandas as pd, cv2
import shrec_common as sc

try:
    import torch
    from torch.utils.data import DataLoader
except ImportError:
    sys.exit("PyTorch is required (Colab GPU runtime).")
import step2c_segformer as s2c        # original ADIP code: model, loss, augmentation, TTA, thresholding

TAG = "segformer_rgb_s1"
W_BEST = os.path.join(sc.D_MODELS, f"{TAG}.pt")
W_CKPT = os.path.join(sc.D_MODELS, f"{TAG}_checkpoint.pt")
CFG = os.path.join(sc.D_MODELS, f"{TAG}_config.json")
LOG = os.path.join(sc.D_MODELS, f"{TAG}_train_log.csv")
REF_EPOCHS, REF_PATIENCE = 80, 15     # step2c defaults used for PothRGBD


class ShrecSet(s2c.PotholeSet):
    """Only the file reading differs from step2c.PotholeSet; augmentation and normalisation are inherited."""
    def __init__(self, ids, augment):
        super().__init__(ids, None, False, augment)

    def load(self, iid):
        rgb = cv2.cvtColor(sc.read_rgb(iid), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb, None, sc.pothole_gt(iid).astype(np.float32)


def budget(n_train, bs):
    ref_n = int((pd.read_csv(os.path.join(sc.ADIP_DIR, "splits.csv")).split == "train").sum())   # 646
    ref_steps_epoch = ref_n // bs
    steps_epoch = max(n_train // bs, 1)
    epochs = math.ceil(REF_EPOCHS * ref_steps_epoch / steps_epoch)
    patience = max(2, math.ceil(REF_PATIENCE * ref_steps_epoch / steps_epoch))
    return epochs, patience, dict(ref_train_images=ref_n, ref_epochs=REF_EPOCHS, ref_patience_epochs=REF_PATIENCE,
                                  ref_total_steps=REF_EPOCHS * ref_steps_epoch, steps_per_epoch=steps_epoch)


def tsave(obj, path):
    sc._atomic(path, lambda t: torch.save(obj, t), ".pt")


def cmd_train(a):
    cfg = json.load(open(CFG)) if os.path.exists(CFG) else {}
    if cfg.get("training_finished"):
        print(f"[skip] training already finished (best val Dice {cfg.get('best_val_dice_thr05'):.4f}) -> {W_BEST}")
        return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        print("!! no GPU: Runtime > Change runtime type > T4 GPU")
    tr, va = sc.ids("seg_train"), sc.ids("val")
    dl_tr = DataLoader(ShrecSet(tr, True), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                       persistent_workers=a.workers > 0)
    dl_va = DataLoader(ShrecSet(va, False), batch_size=a.bs, shuffle=False, num_workers=a.workers)
    gts_va = sc.gt_masks(va)
    epochs, patience, ref = budget(len(tr), a.bs)
    if sc.SMOKE:
        epochs, patience = 1, 1
    print(f"train {len(tr)} images, val {len(va)} | budget: {epochs} epochs (= {ref['ref_total_steps']} steps of the "
          f"PothRGBD run), early-stop patience {patience} epochs")
    model = s2c.build_model(a.backbone, 3).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.segformer.parameters(), "lr": a.lr},
        {"params": model.decode_head.parameters(), "lr": a.lr * 10},
    ], weight_decay=0.01)
    total = epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * (1 - s / total) ** 0.9)   # = step2c
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    start, best, bad = 1, -1.0, 0
    if os.path.exists(W_CKPT):
        ck = torch.load(W_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_cpu"])
        if dev.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"[resume] continuing after epoch {ck['epoch']} (best val Dice so far {best:.4f}, {bad} epochs without gain)")
    log = pd.read_csv(LOG).to_dict("records") if os.path.exists(LOG) and start > 1 else []
    ep = start - 1
    for ep in range(start, epochs + 1):
        if bad >= patience:
            break
        model.train(); t0 = time.time(); run = 0.0
        for x, y, _ in dl_tr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(device_type="cuda", enabled=dev.type == "cuda"):
                loss = s2c.loss_fn(s2c.forward(model, x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        probs = s2c.predict_probs(model, dl_va, dev, tta=False)
        dv = s2c.dice_at(probs, gts_va, 0.5)
        del probs
        flag = ""
        if dv > best:
            best, bad, flag = dv, 0, "  <- best, saved"
            tsave(model.state_dict(), W_BEST)
        else:
            bad += 1
        dt = time.time() - t0
        log.append(dict(epoch=ep, loss=run / len(dl_tr), val_dice=dv, seconds=dt))
        sc.write_csv(pd.DataFrame(log), LOG, index=False)
        tsave(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                   epoch=ep, best=best, bad=bad, rng_cpu=torch.get_rng_state(),
                   rng_cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None), W_CKPT)
        print(f"epoch {ep:3d}/{epochs}  loss {run / len(dl_tr):.4f}  val Dice {dv:.4f}  ({dt:.0f}s){flag}", flush=True)
        if bad >= patience:
            print(f"early stop: no val improvement for {patience} epochs")
    cfg.update(tag=TAG, input="rgb", backbone=a.backbone, seed=a.seed, bs=a.bs, lr=a.lr, epochs_budget=epochs,
               patience=patience, epochs_run=int(ep), best_val_dice_thr05=float(best), n_train=len(tr), n_val=len(va),
               budget_reference=ref, training_finished=True)
    sc.write_json(cfg, CFG)
    if os.path.exists(W_CKPT) and not a.keep_checkpoint:
        os.remove(W_CKPT)                 # ~300 MB; the best weights are kept
    print(f"[ok] best val Dice {best:.4f} -> {W_BEST}")


def candidate(prob, final):
    """Region handed to CatBoost. If SegFormer kept a mask -> that mask. If not, the connected region around the
    most-confident pixel (prob >= half its maximum), so CatBoost scores every image (a 'no' is learnt, not assumed)."""
    if final.any():
        return final.astype(np.uint8), False
    mx = float(prob.max())
    reg = (prob >= 0.5 * mx).astype(np.uint8)
    n, lab = cv2.connectedComponents(reg)
    py, px = np.unravel_index(int(np.argmax(prob)), prob.shape)
    comp = (lab == lab[py, px]).astype(np.uint8)
    return comp, True


def stats_row(iid, prob, final, cand, fb):
    return dict(image_id=iid, seg_max_prob=float(prob.max()), seg_mean_prob_cand=float(prob[cand > 0].mean()),
                seg_cand_area_frac=float(cand.mean()), seg_final_area_frac=float(final.mean()),
                seg_n_regions=int(cv2.connectedComponents(final.astype(np.uint8))[0] - 1) if final.any() else 0,
                seg_found=bool(final.any()), cand_is_fallback=bool(fb))


def cmd_predict(a):
    splits = ["val", "test", "calib"]
    todo = [s for s in splits if not sc.done(sc.mask_file(s, "final"), sc.mask_file(s, "cand"), sc.seg_stats_file(s))]
    if not todo:
        print("[skip] predictions for val/test/calib already exist")
        return
    cfg = json.load(open(CFG)) if os.path.exists(CFG) else {}
    if not os.path.exists(W_BEST):
        sys.exit(f"{W_BEST} not found -- run  python s1_segformer.py train  first")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = s2c.build_model(cfg.get("backbone", a.backbone), 3)
    model.load_state_dict(torch.load(W_BEST, map_location="cpu"))
    model.to(dev)
    loader = lambda ids_: DataLoader(ShrecSet(ids_, False), batch_size=a.bs, shuffle=False, num_workers=a.workers)
    va = sc.ids("val")
    probs_va = None
    if "threshold" not in cfg:                    # threshold + min area chosen on VAL only (as step2c)
        probs_va = s2c.predict_probs(model, loader(va), dev, tta=True)
        gts = sc.gt_masks(va)
        grid = [(t, m) for t in (0.3, 0.4, 0.5, 0.6, 0.7) for m in (100, 300, 800)]
        scores = {g: dc_mean(s2c.probs_to_masks(probs_va, g[0], g[1]), gts) for g in grid}
        (thr, mina), dv = max(scores.items(), key=lambda kv: kv[1])
        pot = [i for i in va if gts[i].any()]
        dpot = dc_mean(s2c.probs_to_masks({i: probs_va[i] for i in pot}, thr, mina), {i: gts[i] for i in pot})
        cfg.update(threshold=thr, min_area=mina, val_dice_all=dv, val_dice_pothole_images=dpot, tta=True)
        sc.write_json(cfg, CFG)
        print(f"val: threshold {thr}, min area {mina} -> mean Dice {dv:.4f} (all val images), "
              f"{dpot:.4f} (val images that contain potholes)")
    thr, mina = cfg["threshold"], cfg["min_area"]
    for split in todo:
        ids_ = sc.ids(split)
        probs = probs_va if (split == "val" and probs_va is not None) else s2c.predict_probs(model, loader(ids_), dev, tta=True)
        final = s2c.probs_to_masks(probs, thr, mina)
        F, C, rows = [], [], []
        for i in ids_:
            c, fb = candidate(probs[i], final[i])
            F.append(final[i]); C.append(c)
            rows.append(stats_row(i, probs[i], final[i], c, fb))
        sc.save_masks(sc.mask_file(split, "final"), ids_, F)
        sc.save_masks(sc.mask_file(split, "cand"), ids_, C)
        sc.write_csv(pd.DataFrame(rows), sc.seg_stats_file(split), index=False)
        print(f"[ok] {split}: {len(ids_)} images, SegFormer found a pothole in {sum(r['seg_found'] for r in rows)}")
        del probs
        if split == "val":
            probs_va = None


def dc_mean(pred, gts):
    return sc.dc.mean_dice(pred, gts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--backbone", default="nvidia/segformer-b2-finetuned-ade-512-512")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep-checkpoint", action="store_true")
    a = ap.parse_args()
    (cmd_train if a.cmd == "train" else cmd_predict)(a)


if __name__ == "__main__":
    main()
