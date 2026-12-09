"""The laboratory's scenario: a run ends, reads come back rejected, can we add them?

The freeze-depth ladder answered how much retraining a new barcode design
needs, but it handed the update 200 reads per new barcode with correct labels
attached. A laboratory finishing a run does not have that. It has a pile of
reads the index rejected, with no labels and no count of how many distinct
barcodes are hiding in there.

This closes that gap. The index holds only the eighteen barcodes the encoder
trained on. Reads from the reference run are scored against it, the ones it
rejects are clustered with no labels used, and the clusters are then used two
ways: as index entries on their own, and as pseudo-labels for the same
last_stage update the ladder found best. Scoring happens on a different
sequencing run throughout.

The comparison that matters is against the labelled ladder, which ran on the
same two runs with the same budget:

  enrol with true labels, nothing trains        0.3389
  last_stage + replay with true labels          0.7415
  a model that trained on all 24 from the start 0.7768

Anything lost between those and the numbers here is the price of not knowing
which read is which.

Labels are used in three places and nowhere else: calibrating the rejection
threshold on reads whose barcode is in the index, naming each cluster by
majority vote so accuracy can be reported, and scoring. The update itself never
sees a true label for a new barcode.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from myriaplex.io import Manifest, WindowDataset, make_loader        # noqa: E402
from myriaplex.losses import SubCenterArcFace                        # noqa: E402
from myriaplex.model import (                                        # noqa: E402
    build_encoder, config_from_checkpoint, encoder_state_from_checkpoint)
from myriaplex.train import git_commit, hardware                     # noqa: E402


def embed(enc, man, rows, args, device):
    ds = WindowDataset(man, rows=rows, window=args.window, skip=args.skip)
    dl = make_loader(ds, batch_size=args.batch_size, num_workers=args.workers,
                     shuffle=False)
    E, L, R = [], [], []
    enc.eval()
    with torch.no_grad():
        for b in dl:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                e = enc(b["signal"].to(device), b["mask"].to(device))
            E.append(e.float().cpu()); L.append(b["barcode_label"]); R.append(b["row"])
    return torch.cat(E), torch.cat(L), torch.cat(R)


def spherical_kmeans(X, k, rng, iters=60):
    """k-means on unit vectors, cosine as the similarity. X is already L2 normal."""
    n = X.shape[0]
    # k-means++ seeding on cosine distance
    idx = [int(rng.integers(n))]
    d = 1.0 - X @ X[idx[0]]
    for _ in range(1, k):
        p = np.clip(d, 0, None)
        p = p / p.sum() if p.sum() > 0 else np.full(n, 1.0 / n)
        j = int(rng.choice(n, p=p))
        idx.append(j)
        d = np.minimum(d, 1.0 - X @ X[j])
    C = X[idx].copy()
    lab = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        new = (X @ C.T).argmax(1)
        if np.array_equal(new, lab):
            break
        lab = new
        for c in range(k):
            m = lab == c
            if m.any():
                v = X[m].mean(0)
                nv = np.linalg.norm(v)
                if nv > 0:
                    C[c] = v / nv
            else:
                C[c] = X[int(rng.integers(n))]
    return lab, C


def silhouette_cosine(X, lab, rng, cap=3000):
    """Mean silhouette on cosine distance, subsampled so this stays cheap."""
    n = X.shape[0]
    if n > cap:
        s = rng.choice(n, cap, replace=False)
        X, lab = X[s], lab[s]
    uniq = np.unique(lab)
    if len(uniq) < 2:
        return float("nan")
    D = 1.0 - X @ X.T
    out = []
    for i in range(len(X)):
        same = lab == lab[i]
        same[i] = False
        if not same.any():
            out.append(0.0); continue
        a = D[i][same].mean()
        b = min(D[i][lab == u].mean() for u in uniq if u != lab[i])
        out.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(out))


def purity_and_ari(lab, truth):
    """Cluster purity, and the adjusted Rand index, both written out directly."""
    n = len(lab)
    cl, tr = np.unique(lab), np.unique(truth)
    M = np.zeros((len(cl), len(tr)), dtype=np.int64)
    for i, c in enumerate(cl):
        for j, t in enumerate(tr):
            M[i, j] = int(((lab == c) & (truth == t)).sum())
    purity = float(M.max(1).sum() / n) if n else float("nan")
    # adjusted Rand
    def comb2(x):
        return (x * (x - 1) // 2).sum()
    sij = comb2(M)
    a, b = comb2(M.sum(1)), comb2(M.sum(0))
    tot = n * (n - 1) // 2
    exp = a * b / tot if tot else 0.0
    mx = 0.5 * (a + b)
    ari = float((sij - exp) / (mx - exp)) if mx != exp else 0.0
    # majority name for each cluster
    naming = {int(cl[i]): int(tr[M[i].argmax()]) for i in range(len(cl))}
    return purity, ari, naming


def set_trainable(enc, arm):
    for p in enc.parameters():
        p.requires_grad = False
    groups = []
    if arm in ("proj", "pool_proj", "last_stage", "all"):
        groups += [enc.proj, enc.proj_norm]
    if arm in ("pool_proj", "last_stage", "all"):
        groups += [enc.pool, enc.trunk_norm]
    if arm == "last_stage":
        n = len(enc.trunk)
        groups += [enc.trunk[i] for i in range(n - max(1, n // 3), n)]
    if arm == "all":
        groups += [enc.stem, enc.trunk]
    for g in groups:
        for p in g.parameters():
            p.requires_grad = True
    tot = sum(p.numel() for p in enc.parameters())
    upd = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    return {"arm": arm, "parameters_total": tot, "parameters_updated": upd,
            "fraction_updated": round(upd / tot, 5)}


def score_query(enc, man, ref_rows, ref_assign, q_rows, new_codes, naming,
                args, device):
    """Index from the reference run, score the query run, split new against old.

    ref_assign gives each reference row its index entry: a true barcode code for
    the eighteen, or a negative cluster tag for the discovered ones. A query read
    predicted into cluster c counts correct if its true barcode is that cluster's
    majority barcode.
    """
    entry_of = {int(r): int(a) for r, a in zip(ref_rows, ref_assign)}
    re_, _, rr = embed(enc, man, ref_rows, args, device)
    qe, ql, _ = embed(enc, man, q_rows, args, device)
    ref_assign = np.array([entry_of[int(r)] for r in rr.numpy()])
    entries = sorted(set(int(a) for a in ref_assign))
    cent, keys = [], []
    for e in entries:
        m = ref_assign == e
        if m.sum() == 0:
            continue
        cent.append(F.normalize(torch.as_tensor(re_[m].mean(0)), dim=0))
        keys.append(e)
    cent = torch.stack(cent)
    pick = (qe @ cent.T).argmax(1).numpy()
    pred_entry = np.array([keys[i] for i in pick])
    # translate an entry into the barcode it stands for
    pred_bc = np.array([naming[e] if e < 0 else e for e in pred_entry])
    truth = ql.numpy()
    isnew = np.isin(truth, list(new_codes))
    acc = lambda m: float((pred_bc[m] == truth[m]).mean()) if m.any() else float("nan")
    return {"new": round(acc(isnew), 5), "old": round(acc(~isnew), 5),
            "all": round(acc(np.ones_like(isnew, dtype=bool)), 5),
            "n_new": int(isnew.sum()), "n_old": int((~isnew).sum()),
            "n_entries": len(keys)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-record", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reference-run", required=True)
    ap.add_argument("--query-run", required=True)
    ap.add_argument("--retain", type=float, default=0.95,
                    help="fraction of in-index reads the threshold keeps")
    ap.add_argument("--null-threshold", type=float, default=0.7,
                    help="cosine to the null direction above which a read is "
                         "unscoreable; see benchmarks/p3_index/openset_operating_point.py")
    ap.add_argument("--null-floor", type=float, default=0.05)
    ap.add_argument("--val-per-class", type=int, default=200,
                    help="reads per known barcode used to fit the null direction, "
                         "disjoint from the ones building the index")
    ap.add_argument("--k-min", type=int, default=2)
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--per-cluster", type=int, default=200,
                    help="pseudo-labelled reads per cluster, matching the ladder")
    ap.add_argument("--replay", type=int, default=200)
    ap.add_argument("--ref-per-class", type=int, default=500)
    ap.add_argument("--max-query", type=int, default=40000)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = config_from_checkpoint(ck)
    enc = build_encoder(cfg)
    enc.load_state_dict(encoder_state_from_checkpoint(ck), strict=True)
    enc = enc.to(device)

    man = Manifest.load(args.manifest)
    names = [b.decode() if isinstance(b, bytes) else str(b) for b in man.barcodes]
    held = set(json.load(open(args.train_record))["result"]["holdout_barcodes"])
    new_codes = {i for i, n in enumerate(names) if n in held}
    runs = np.array([r.decode() if isinstance(r, bytes) else str(r) for r in man.runs])
    rc, bc = man.run_code[:], man.barcode_code[:]
    ref_code = int(np.where(runs == args.reference_run)[0][0])
    qry_code = int(np.where(runs == args.query_run)[0][0])
    old_codes = sorted(set(int(c) for c in np.unique(bc[bc >= 0])) - new_codes)
    print(f"  index holds {len(old_codes)} barcodes; {len(new_codes)} are absent "
          f"and unseen by the encoder: {sorted(held)}")

    def pick(run_code, codes, n):
        out = []
        for c in codes:
            idx = np.where((rc == run_code) & (bc == c))[0]
            if len(idx) > n:
                idx = rng.choice(idx, n, replace=False)
            out.append(idx)
        return np.sort(np.concatenate(out)) if out else np.array([], dtype=np.int64)

    # The lab's own run: every read it produced, both known and unknown barcodes.
    run_rows = np.where(rc == ref_code)[0]
    if len(run_rows) > args.max_query:
        run_rows = np.sort(rng.choice(run_rows, args.max_query, replace=False))
    known_rows = pick(ref_code, old_codes, args.ref_per_class)

    ke, kl, krows = embed(enc, man, known_rows, args, device)
    kcent = torch.stack([F.normalize(ke[kl == c].mean(0), dim=0) for c in old_codes])
    re_, rl, rrows = embed(enc, man, run_rows, args, device)
    run_rows = rrows.numpy()
    known_rows = krows.numpy()
    sim = (re_ @ kcent.T).max(1).values.numpy()
    truth_run = rl.numpy()
    in_index = ~np.isin(truth_run, list(new_codes))

    # Two stage, as openset_operating_point.py established. About 7% of reads
    # score near zero against every reference and collapse to a single
    # direction. A lone threshold has to drop to near zero to retain them,
    # which is why a single cut catches almost nothing: measured AUROC is 0.77
    # cross run, but recall at 95% retention is under 5%. Set that population
    # aside first, then threshold what is left.
    val_pool = np.setdiff1d(pick(ref_code, old_codes, args.val_per_class), known_rows)
    ve, _ = embed(enc, man, val_pool, args, device)[:2]
    vsim = (ve @ kcent.T).max(1).values.numpy()
    low = vsim < args.null_floor
    if low.sum() >= 50:
        d = ve.numpy()[low].mean(0)
        null_dir = d / (np.linalg.norm(d) + 1e-9)
        null_hit = (re_.numpy() @ null_dir) > args.null_threshold
    else:
        null_dir, null_hit = None, np.zeros(len(re_), dtype=bool)
    print(f"  null direction fitted on {int(low.sum()):,} of {len(val_pool):,} "
          f"validation reads; it claims {null_hit.mean():.1%} of the run")

    scoreable = ~null_hit
    thr = float(np.quantile(sim[in_index & scoreable], 1.0 - args.retain))
    flagged = (sim < thr) & scoreable
    used = np.isin(run_rows, known_rows)
    if (flagged & used).any():
        print(f"  {int((flagged & used).sum()):,} flagged reads already build the "
              f"index, dropped from the pile")
        flagged &= ~used

    q_rows = np.where(rc == qry_code)[0]
    if len(q_rows) > args.max_query:
        q_rows = np.sort(rng.choice(q_rows, args.max_query, replace=False))
    recall = float(flagged[~in_index].mean())
    precision = float((~in_index)[flagged].mean()) if flagged.any() else float("nan")
    print(f"  threshold {thr:.4f} keeps {args.retain:.0%} of in-index reads")
    print(f"  rejected pile: {int(flagged.sum()):,} reads, "
          f"{recall:.1%} of the unseen-barcode reads caught, "
          f"{precision:.1%} of the pile genuinely new")

    X = F.normalize(re_[torch.as_tensor(flagged)], dim=1).numpy().astype(np.float64)
    tru_f = truth_run[flagged]
    sweep = []
    for k in range(args.k_min, args.k_max + 1):
        lab, _ = spherical_kmeans(X, k, np.random.default_rng(args.seed))
        s = silhouette_cosine(X, lab, np.random.default_rng(args.seed))
        p, a, _ = purity_and_ari(lab, tru_f)
        sweep.append({"k": k, "silhouette": round(s, 5),
                      "purity": round(p, 5), "ari": round(a, 5)})
        print(f"    k={k:<3} silhouette {s:+.4f}  purity {p:.4f}  ARI {a:+.4f}")
    k_hat = max(sweep, key=lambda d: d["silhouette"])["k"]
    print(f"  silhouette picks k={k_hat}; the truth is {len(new_codes)}")

    results = {}
    for tag, k in (("chosen_k", k_hat), ("true_k", len(new_codes))):
        lab, _ = spherical_kmeans(X, k, np.random.default_rng(args.seed))
        p, a, naming_raw = purity_and_ari(lab, tru_f)
        # cluster ids become negative entry tags so they cannot collide with codes
        naming = {-(c + 1): int(b) for c, b in naming_raw.items()}
        flag_rows = run_rows[flagged]
        assign_new = np.array([-(int(c) + 1) for c in lab])

        # Arm A: the clusters become index entries, no weight moves.
        enc.load_state_dict(encoder_state_from_checkpoint(ck), strict=True)
        enc.to(device)
        ref_rows_a = np.concatenate([known_rows, flag_rows])
        assign_a = np.concatenate([kl.numpy(), assign_new])
        o = np.argsort(ref_rows_a)
        assert len(set(ref_rows_a.tolist())) == len(ref_rows_a), "duplicate index row"
        arm_a = score_query(enc, man, ref_rows_a[o], assign_a[o], q_rows,
                            new_codes, naming, args, device)
        print(f"  [{tag}] enrol from cluster centroids: new {arm_a['new']:.4f}  "
              f"old {arm_a['old']:.4f}")

        # Arm B: the clusters become pseudo-labels for a last_stage update.
        frozen = set_trainable(enc, "last_stage")
        keep = []
        for c in range(k):
            idx = np.where(lab == c)[0]
            if len(idx) > args.per_cluster:
                idx = rng.choice(idx, args.per_cluster, replace=False)
            keep.append(idx)
        keep = np.concatenate(keep)
        upd_rows = flag_rows[keep]
        pseudo = lab[keep]
        replay_rows = pick(ref_code, old_codes, args.replay)
        n_old_cls = int(bc.max()) + 1
        # pseudo classes are appended after the real ones
        row_to_cls = {int(r): n_old_cls + int(c) for r, c in zip(upd_rows, pseudo)}
        for r in replay_rows:
            row_to_cls[int(r)] = int(bc[r])
        all_rows = np.sort(np.concatenate([upd_rows, replay_rows]))
        arc = SubCenterArcFace(cfg.get("embed_dim", 192), n_old_cls + k).to(device)
        params = [p for p in enc.parameters() if p.requires_grad] + list(arc.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        ds = WindowDataset(man, rows=all_rows, window=args.window, skip=args.skip)
        dl = make_loader(ds, batch_size=args.batch_size, num_workers=args.workers,
                         shuffle=True)
        hist = []
        for ep in range(args.epochs):
            enc.train(); t0 = time.time(); tot = seen = 0.0
            for b in dl:
                rows_b = b["row"].numpy()
                lab_b = torch.tensor([row_to_cls.get(int(r), -1) for r in rows_b])
                m = lab_b >= 0
                if m.sum() < 2:
                    continue
                sig = b["signal"][m].to(device, non_blocking=True)
                msk = b["mask"][m].to(device, non_blocking=True)
                y = lab_b[m].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    e = enc(sig, msk)
                    loss, _ = arc(e.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                scaler.step(opt); scaler.update()
                tot += float(loss) * int(m.sum()); seen += int(m.sum())
            hist.append({"epoch": ep, "loss": tot / max(seen, 1),
                         "seconds": round(time.time() - t0, 1)})
            print(f"      epoch {ep}  loss {hist[-1]['loss']:.4f}  {hist[-1]['seconds']}s")
        arm_b = score_query(enc, man, ref_rows_a[o], assign_a[o], q_rows,
                            new_codes, naming, args, device)
        print(f"  [{tag}] last_stage on pseudo-labels: new {arm_b['new']:.4f}  "
              f"old {arm_b['old']:.4f}")

        results[tag] = {"k": k, "purity": round(p, 5), "ari": round(a, 5),
                        "cluster_to_barcode": {str(kk): vv for kk, vv in naming.items()},
                        "enrol_from_clusters": arm_a,
                        "last_stage_on_pseudo_labels": arm_b,
                        "freeze": frozen, "train_history": hist,
                        "n_update_reads": int(len(upd_rows)),
                        "update_seconds": round(sum(h["seconds"] for h in hist), 1)}

    rec = {
        "experiment": "retrain_from_rejected",
        "question": ("After a run leaves a pile of rejected reads with no labels, "
                     "can those barcodes be added? The ladder assumed correct "
                     "labels for the new barcodes; this does not."),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "hardware": hardware(device),
        "config": vars(args), "seed": args.seed,
        "new_barcodes": sorted(held), "n_index_barcodes": len(old_codes),
        "rejection": {"threshold": round(thr, 5), "retain_target": args.retain,
                      "rule": "two stage: null cluster set aside, then threshold",
                      "null_threshold": args.null_threshold,
                      "n_null_flagged": int(null_hit.sum()),
                      "null_share_of_run": round(float(null_hit.mean()), 5),
                      "n_flagged": int(flagged.sum()),
                      "recall_on_unseen": round(recall, 5),
                      "precision_of_pile": round(precision, 5),
                      "n_run_reads": int(len(run_rows))},
        "k_sweep": sweep, "k_chosen_by_silhouette": k_hat, "k_true": len(new_codes),
        "results": results,
        "labelled_ladder_for_comparison": {
            "enrol_with_true_labels": 0.3389,
            "last_stage_replay_with_true_labels": 0.7415,
            "trained_on_all_24_from_the_start": 0.7768},
        "note": ("Labels are used to calibrate the rejection threshold, to name "
                 "each cluster by majority vote, and to score. The update never "
                 "sees a true label for a new barcode. Cross-run: clustering and "
                 "updating on the reference run, scoring on a run neither the "
                 "original training nor the update touched."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=2, default=str))
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
