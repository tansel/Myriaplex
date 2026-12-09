"""Where does the barcode sit in a DNA read, and how much window does it need?

This is the experiment the DNA extension turns on, not a preliminary. RNA004
runs near 130 bases per second sampled at 4 kHz, about 31 samples per base, and
its barcode core is 36 nt, so roughly 1,100 samples carry the identity and a
window of 8,192 covers it with room to spare. R10.4.1 runs at 400 bases per
second sampled at 5 kHz, 12.5 samples per base, over a 24 nt barcode: about 300
samples. The window and skip tuned for RNA are therefore wrong here, and whether
96 classes separate from roughly a quarter of the signal is the open question.

Each arm trains a short run at one (window, skip) and reports retrieval accuracy
on a sequencing run the model never saw. Arms are deliberately cheap: the point
is to find where the barcode is and how much of it is needed, then train
properly at the winner. Every arm writes its own record.
"""
from __future__ import annotations

import argparse, glob, json, os, subprocess, sys
from datetime import datetime, timezone
import pathlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--train-runs", required=True,
                    help="comma separated, e.g. FBC27737_rep1,FBC27807_rep1")
    ap.add_argument("--val-run", required=True,
                    help="the window is chosen on this run, never on test")
    ap.add_argument("--test-run", required=True)
    ap.add_argument("--windows", default="1024,2048,4096,8192")
    ap.add_argument("--skips", default="0,500")
    ap.add_argument("--epochs", type=int, default=4,
                    help="short on purpose; this locates the barcode, it does "
                         "not produce the reported number")
    ap.add_argument("--max-train-reads", type=int, default=120000)
    ap.add_argument("--n-barcodes", type=int, required=True,
                    help="REQUIRED. The config default is 4, and leaving it "
                         "unset has silently trained on 4 classes twice in this "
                         "project. There is no sensible default here.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/dna_window_sweep.json")
    ap.add_argument("--tag", default="dnasweep")
    a = ap.parse_args()

    arms = []
    for w in [int(x) for x in a.windows.split(",")]:
        for s in [int(x) for x in a.skips.split(",")]:
            if s >= w:
                continue
            tag = f"{a.tag}_w{w}_s{s}_seed{a.seed}"

            def find_record(tg=tag):
                # train_encoder stamps a timestamp into the filename, so the
                # record cannot be addressed by tag alone. Globbing for it also
                # lets a rerun reuse arms that already trained.
                hits = sorted(glob.glob(str(ROOT / "results" / f"p2_train_*_{tg}.json")))
                return pathlib.Path(hits[-1]) if hits else None

            rec = find_record()
            if rec is not None:
                print(f"  == window {w}, skip {s}: reusing {rec.name}")
                d = json.loads(rec.read_text())
                res = d.get("result", {})
                val = res.get("val") or {}
                hist = res.get("history") or [{}]
                arms.append({"window": w, "skip": s,
                             "val_retrieval_accuracy": val.get("retrieval_accuracy"),
                             "val_eer": (val.get("verification") or {}).get(
                                 "eer", hist[-1].get("val_eer")),
                             "n_classes": res.get("n_classes"),
                             "train_seconds": res.get("train_seconds"),
                             "record": str(rec.relative_to(ROOT))})
                continue
            cmd = [sys.executable, str(ROOT / "benchmarks/p2_encoder/train_encoder.py"),
                   "--manifest", a.manifest, "--seed", str(a.seed),
                   "--epochs", str(a.epochs), "--window", str(w), "--skip", str(s),
                   "--protocol", "named_runs",
                   "--runs-train", a.train_runs, "--runs-val", a.val_run,
                   "--runs-test", a.test_run,
                   "--max-train-reads", str(a.max_train_reads),
                   "--n-barcodes", str(a.n_barcodes), "--tag", tag]
            print(f"  == window {w}, skip {s}")
            r = subprocess.run(cmd, cwd=ROOT)
            rec = find_record()
            if r.returncode != 0 or rec is None:
                print(f"     FAILED (exit {r.returncode})")
                arms.append({"window": w, "skip": s, "failed": True})
                continue
            d = json.loads(rec.read_text())
            res = d.get("result", {})
            val = res.get("val") or {}
            hist = res.get("history") or [{}]
            arms.append({"window": w, "skip": s,
                         "val_retrieval_accuracy": val.get("retrieval_accuracy"),
                         "val_eer": (val.get("verification") or {}).get(
                             "eer", hist[-1].get("val_eer")),
                         "n_classes": res.get("n_classes"),
                         "train_seconds": res.get("train_seconds"),
                         "record": str(rec.relative_to(ROOT))})
            print(f"     val accuracy {arms[-1]['val_retrieval_accuracy']}  "
                  f"val EER {arms[-1]['val_eer']}")

    # rank on validation accuracy, falling back to validation EER if the
    # runner records only that
    ok = [x for x in arms if x.get("val_retrieval_accuracy") is not None]
    if ok:
        best = max(ok, key=lambda x: x["val_retrieval_accuracy"])
    else:
        ok = [x for x in arms if x.get("val_eer") is not None]
        best = min(ok, key=lambda x: x["val_eer"]) if ok else None
    chance = 1.0 / (ok[0]["n_classes"] or 96) if ok and ok[0].get("n_classes") else None
    out = {"experiment": "dna_window_sweep",
           "question": ("Where does the RBK114 barcode sit in the signal, and how "
                        "much window does it need? The RNA settings do not carry "
                        "over: DNA gives about 300 samples per barcode against "
                        "RNA004's 1,100."),
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "manifest": a.manifest, "train_runs": a.train_runs,
           "val_run": a.val_run, "test_run": a.test_run,
           "epochs_per_arm": a.epochs, "max_train_reads": a.max_train_reads,
           "seed": a.seed, "n_barcodes": a.n_barcodes,
           "chance": chance, "arms": arms, "best": best,
           "note": ("Short runs, one seed, runs named explicitly. The winner is "
                    "chosen on validation and the test run is never used for "
                    "selection. The reported figure comes from a full run at the "
                    "winning setting over three seeds.")}
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=2, default=str))
    print(f"\n  best: {best}")
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
