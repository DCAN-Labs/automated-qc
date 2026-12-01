#!/usr/bin/env python3
"""Does the model distinguish the volumes within a scan?

A 4D field map holds two volumes a rater often scores differently -- per-frame
disagreement runs ~53% on QU_line. Training per-frame is only worth its cost if
the model's per-volume predictions track those per-volume label differences.

Pooled correlation cannot answer that. Most of a scan's two rows share a
subject, a scanner and a session, so a model that predicted one number per scan
and copied it to both frames would still score a high pooled r. The question is
whether the WITHIN-SCAN difference carries signal:

    d_label = label(frame 1) - label(frame 0)
    d_pred  = pred(frame 1)  - pred(frame 0)

r(d_label, d_pred) is zero for any scan-constant predictor, by construction. So
whatever it measures is per-frame signal and nothing else.

Usage:
    python frame_separation.py --csv-pattern 'doc/models/m/m_fold_*.csv'
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

TRUTH = "QU_motion"
PRED = "predicted_qu_motion_score"
FRAME = "frame_index"
SCAN = "scan"


def fold_id(path):
    m = re.search(r"fold_(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def fisher_ci(r, n, alpha=0.05):
    """95% CI for a correlation via Fisher z. Returns (lo, hi, two-sided p)."""
    if n < 4 or not np.isfinite(r) or abs(r) >= 1:
        return (float("nan"), float("nan"), float("nan"))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    crit = 1.959963984540054  # normal quantile at alpha=0.05
    lo, hi = np.tanh(z - crit * se), np.tanh(z + crit * se)
    # two-sided p from the normal approximation to z/se
    from math import erfc, sqrt
    p = erfc(abs(z / se) / sqrt(2.0))
    return (lo, hi, p)


def load(pattern):
    frames = []
    for path in sorted(glob.glob(pattern), key=fold_id):
        df = pd.read_csv(path)
        missing = [c for c in (TRUTH, PRED, FRAME, SCAN) if c not in df.columns]
        if missing:
            print(f"  skipping {os.path.basename(path)}: missing {missing}")
            continue
        df = df[df[PRED].notna() & df[TRUTH].notna() & df[FRAME].notna()].copy()
        if df.empty:
            continue
        df["fold"] = fold_id(path)
        frames.append(df)
    if not frames:
        raise SystemExit(
            f"No usable per-frame prediction CSVs matched {pattern!r}.\n"
            f"Needs columns {TRUTH}, {PRED}, {FRAME}, {SCAN} -- a run with "
            f"PREDICTION_SCOPE=scan has no {FRAME} to difference."
        )
    return pd.concat(frames, ignore_index=True)


def pair_differences(df):
    """One row per scan: the within-scan label and prediction differences."""
    rows, skipped = [], {}
    for (fold, scan), g in df.groupby(["fold", SCAN], sort=False):
        if len(g) != 2:
            skipped[len(g)] = skipped.get(len(g), 0) + 1
            continue
        g = g.sort_values(FRAME)
        a, b = g.iloc[0], g.iloc[1]
        rows.append({
            "fold": fold,
            "scan": scan,
            "d_label": b[TRUTH] - a[TRUTH],
            "d_pred": b[PRED] - a[PRED],
            "mean_label": (a[TRUTH] + b[TRUTH]) / 2.0,
            "mean_pred": (a[PRED] + b[PRED]) / 2.0,
        })
    return pd.DataFrame(rows), skipped


def block(name, d):
    """Metrics for one set of scan pairs."""
    n = len(d)
    disc = d[d["d_label"] != 0]
    out = {"name": name, "n": n, "n_discordant": len(disc)}
    if n >= 4 and d["d_label"].std() > 0 and d["d_pred"].std() > 0:
        r = float(np.corrcoef(d["d_label"], d["d_pred"])[0, 1])
        lo, hi, p = fisher_ci(r, n)
        out.update(r=r, lo=lo, hi=hi, p=p)
    else:
        out.update(r=float("nan"), lo=float("nan"), hi=float("nan"),
                   p=float("nan"))
    out["sd_d_label"] = float(d["d_label"].std())
    out["sd_d_pred"] = float(d["d_pred"].std())
    if len(disc):
        agree = float((np.sign(disc["d_pred"]) == np.sign(disc["d_label"])).mean())
        out["sign_agreement"] = agree
        out["mae"] = float((disc["d_pred"] - disc["d_label"]).abs().mean())
    else:
        out["sign_agreement"] = float("nan")
        out["mae"] = float("nan")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv-pattern", required=True,
                   help="Glob for the per-fold prediction CSVs")
    p.add_argument("--out", default=None, help="Write the report here too")
    a = p.parse_args()

    df = load(a.csv_pattern)
    pairs, skipped = pair_differences(df)
    if pairs.empty:
        raise SystemExit("No scans had exactly two frames; nothing to compare.")

    md = ["# Within-scan frame separation", ""]
    md.append(f"- **{len(pairs)} two-frame scans** across {pairs['fold'].nunique()} folds")
    if skipped:
        detail = ", ".join(f"{v} scan(s) with {k} frame(s)"
                           for k, v in sorted(skipped.items()))
        md.append(f"- excluded: {detail}")

    overall = block("all scans", pairs)
    frac_disc = overall["n_discordant"] / overall["n"] if overall["n"] else 0
    md.append(f"- **{overall['n_discordant']} scans ({frac_disc:.1%}) are rated "
              f"differently across their two volumes**")
    md.append("")
    md.append("## The test")
    md.append("")
    md.append("A predictor that gives one score per scan scores exactly r = 0 here, "
              "so any departure from zero is per-frame signal.")
    md.append("")
    md.append(f"- **r(d_label, d_pred) = {overall['r']:+.4f}** "
              f"(95% CI {overall['lo']:+.4f} to {overall['hi']:+.4f}, p = {overall['p']:.2e})")
    md.append(f"- within-scan label differences sd = {overall['sd_d_label']:.4f}; "
              f"prediction differences sd = {overall['sd_d_pred']:.4f} "
              f"({overall['sd_d_pred'] / overall['sd_d_label']:.1%} of the label spread)"
              if overall["sd_d_label"] else "")
    if np.isfinite(overall["sign_agreement"]):
        md.append(f"- on the {overall['n_discordant']} discordant scans, the "
                  f"prediction difference has the right sign "
                  f"**{overall['sign_agreement']:.1%}** of the time (50% = chance)")
        md.append(f"- mean absolute error of the difference: {overall['mae']:.4f}")
    md.append("")

    md.append("## Per fold")
    md.append("")
    md.append("| fold | n | discordant | r | 95% CI | sign agree | sd d_pred / sd d_label |")
    md.append("|-----:|--:|-----------:|--:|:-------|-----------:|----------------------:|")
    for fold, g in pairs.groupby("fold"):
        b = block(f"fold {fold}", g)
        ratio = (b["sd_d_pred"] / b["sd_d_label"]) if b["sd_d_label"] else float("nan")
        md.append(f"| {fold} | {b['n']} | {b['n_discordant']} | {b['r']:+.4f} | "
                  f"{b['lo']:+.3f} to {b['hi']:+.3f} | "
                  f"{b['sign_agreement']:.1%} | {ratio:.1%} |")
    md.append("")

    # Scan-level reference: what averaging the two frames buys.
    if len(pairs) >= 4:
        r_scan = float(np.corrcoef(pairs["mean_label"], pairs["mean_pred"])[0, 1])
        md.append("## For reference")
        md.append("")
        md.append(f"- averaging each scan's two volumes gives scan-level "
                  f"r = **{r_scan:+.4f}** over {len(pairs)} scans")
        md.append("- that is the number comparable with a scan-level model; the "
                  "per-frame pooled r is computed over twice as many rows and is "
                  "not on the same scale")
        md.append("")

    text = "\n".join(l for l in md if l is not None)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            f.write(text + "\n")
        print(f"\nWrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
