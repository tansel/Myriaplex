#!/usr/bin/env python3
"""Did the encoder need the barcode, or would the transcript have done?

Compares the normal analysis window against windows that begin after the
barcode has ended. The comparison is the point: a low EER on a post-barcode
window means the classes are separable without the barcode, and every number
from the normal window is then a mixture of barcode signal and whatever else
distinguishes those libraries.
"""

from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def arms(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", pattern))):
        d = json.load(open(f))
        name = os.path.basename(f)
        m = re.search(r"s(\d+)_w(\d+)", name)
        hist = (d.get("result") or {}).get("history") or []
        if not m or not hist:
            continue
        eers = [h.get("val_eer") for h in hist if h.get("val_eer") is not None]
        out.append({"skip": int(m.group(1)), "window": int(m.group(2)),
                    "train_acc": hist[-1].get("train_acc"),
                    "val_eer": min(eers) if eers else None,
                    "kind": ("post_bc" if "post_bc" in name else
                             "far_bc" if "far_bc" in name else "normal"),
                    "file": name})
    return out


def report(label, normal_pat, ctrl_pat, bc_end):
    print(f"\n=== {label} ===")
    print(f"  barcode region ends near sample {bc_end:,}")
    rows = arms(normal_pat) + arms(ctrl_pat)
    if not rows:
        print("  no records")
        return None
    best_normal = min((r for r in rows if r["kind"] == "normal"
                       and r["val_eer"] is not None),
                      key=lambda r: r["val_eer"], default=None)
    print(f"  {'kind':<9}{'skip':>7}{'window':>8}{'train acc':>11}{'val EER':>10}")
    for r in sorted(rows, key=lambda r: (r["kind"], r["skip"])):
        print(f"  {r['kind']:<9}{r['skip']:>7}{r['window']:>8}"
              f"{r['train_acc'] or 0:>11.4f}{r['val_eer'] or 0:>10.4f}")

    ctrls = [r for r in rows if r["kind"] != "normal" and r["val_eer"] is not None]
    if not (best_normal and ctrls):
        return {"rows": rows}
    worst_ctrl = min(ctrls, key=lambda r: r["val_eer"])
    ratio = worst_ctrl["val_eer"] / best_normal["val_eer"] if best_normal["val_eer"] else 0
    print(f"\n  best normal window: EER {best_normal['val_eer']:.4f}")
    print(f"  best post-barcode:  EER {worst_ctrl['val_eer']:.4f} "
          f"(starts at sample {worst_ctrl['skip']:,})")
    if worst_ctrl["val_eer"] < 0.15:
        print("  ** The classes separate without the barcode. Whatever the")
        print("  ** encoder is using, it is present after the barcode has ended,")
        print("  ** so accuracy on the normal window cannot be attributed to")
        print("  ** barcode signal alone. This has to be reported.")
        verdict = "separable_without_barcode"
    elif ratio > 5:
        print("  Post-barcode windows separate far worse than the normal one,")
        print("  which is what it looks like when the barcode is doing the work.")
        verdict = "barcode_appears_necessary"
    else:
        print("  Inconclusive: the control is worse but not decisively so.")
        verdict = "inconclusive"
    return {"rows": rows, "best_normal_eer": best_normal["val_eer"],
            "best_control_eer": worst_ctrl["val_eer"],
            "control_over_normal": round(ratio, 2), "verdict": verdict}


def main():
    rec = {"experiment": "content_leakage_control",
           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
           "question": ("Does the encoder identify the barcode, or the library "
                        "behind it? A window starting after the barcode should "
                        "not separate the classes if the barcode is what is "
                        "being read.")}
    rec["rna004"] = report("RNA004, DRB004-24",
                           "p2_train_*rna004_scan_*.json",
                           "p2_train_*rna004_ctrl_*.json", 3500)
    rec["rna002"] = report("RNA002, SCBC-96",
                           "p2_train_*hailoenv_baseline_seed0.json",
                           "p2_train_*rna002_ctrl_*.json", 8000)
    rec["note_rna002"] = ("Sharper for SCBC-96 than for DRB004: each SCBC "
                          "barcode is ligated to a different curlcake construct, "
                          "so transcript content genuinely differs by barcode by "
                          "design. That is what makes ground truth possible and "
                          "it is exactly what an encoder could learn instead.")
    rec["note_rna004"] = ("On DRB004 all four barcodes carry the same biological "
                          "sample, so transcript identity cannot separate them. "
                          "What could is a library-specific artefact, and since "
                          "the same barcoded libraries were loaded on both flow "
                          "cells such an artefact survives the cross-run split.")
    out = os.path.join(ROOT, "results", "content_leakage_control.json")
    json.dump(rec, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
