#!/usr/bin/env python3
"""Turn a second-round review export into a per-frame training CSV.

The review exports in hbcd_scored_artifacts are not plain label files. They are
model outputs sent back for re-review, so they carry `predicted`, `fold` and
`dev` columns alongside the new ratings, and the ratings themselves are WIDE --
`frame1` and `frame2` as separate columns rather than one row per volume.

They also have no filename column, so merge_qc_labels.py cannot join them.
This joins on (subject_id, session_id, run_id, dir) against the manifest
instead, which is exact rather than reconstructed from string parts.

Two things worth knowing about the data this produces:

  * The scans were SELECTED by model error -- `dev` is (manual - predicted).
    A model evaluated on them is being tested on an earlier model's failures,
    so the result does not transfer to the full cohort in either direction.
  * Where the export carries a second rater, --second-rater reports agreement
    between them. That is the ceiling: no model can beat the labels.

Usage:
    python reshape_review_tsv.py MANIFEST.csv REVIEW.tsv OUT.csv \\
        --source-label line_artifacts.tsv --second-rater manual
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

KEYS = ["subject_id", "session_id", "run_id", "dir"]
OUT_COLS = ["subject_id", "session_id", "run_id", "suffix", "dir", "acq",
            "scan", "QU_motion", "scanner_manufacturer", "nrev",
            "QU_motion_source", "frame_index"]


def norm_keys(df):
    """Make the join keys comparable across the two files."""
    d = df.copy()
    for c in KEYS:
        if c not in d.columns:
            sys.exit(f"ERROR: join key {c!r} missing; have: {', '.join(d.columns)}")
        d[c] = d[c].astype(str).str.strip()
    # run_id is an integer in both but may arrive as '2' or '2.0'
    d["run_id"] = (pd.to_numeric(d["run_id"], errors="coerce")
                     .astype("Int64").astype(str))
    d["dir"] = d["dir"].str.upper()
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", help="CSV from build_fmap_csv.py")
    p.add_argument("review", help="Review export .tsv")
    p.add_argument("output", help="Per-frame CSV to write")
    p.add_argument("--frame-columns", default="frame1,frame2",
                   help="Wide rating columns, in volume order")
    p.add_argument("--second-rater", default=None,
                   help="Column holding another rater's scan-level score, "
                        "e.g. 'manual' or \"Don's manual score\"")
    p.add_argument("--source-label", default=None,
                   help="Value for QU_motion_source (default: review filename)")
    p.add_argument("--keep-unmatched", action="store_true",
                   help="Write rows that did not join (normally an error)")
    a = p.parse_args()

    man = pd.read_csv(a.manifest)
    rev = pd.read_csv(a.review, sep="\t")
    # Duplicate column names (two fold/metric/dev triplets) become fold.1 etc.
    print(f"manifest: {len(man)} rows | review: {len(rev)} rows")
    print(f"review columns: {', '.join(map(str, rev.columns))}")

    frame_cols = [c.strip() for c in a.frame_columns.split(",")]
    missing = [c for c in frame_cols if c not in rev.columns]
    if missing:
        sys.exit(f"ERROR: frame column(s) {missing} not in the review file")

    man_n, rev_n = norm_keys(man), norm_keys(rev)

    dup = int(rev_n.duplicated(subset=KEYS).sum())
    if dup:
        ex = rev_n[rev_n.duplicated(subset=KEYS, keep=False)][KEYS].head(3)
        sys.exit(f"ERROR: {dup} duplicate {KEYS} in the review file. One row "
                 f"per scan is expected since frames are columns.\n{ex}")

    keep_man = [c for c in ["suffix", "acq", "scan"] if c in man_n.columns]
    merged = rev_n.merge(man_n[KEYS + keep_man], on=KEYS, how="left")

    unmatched = merged["scan"].isna().sum() if "scan" in merged else len(merged)
    print(f"joined on {KEYS}: {len(merged) - unmatched} matched, "
          f"{unmatched} unmatched")
    if unmatched and not a.keep_unmatched:
        ex = merged[merged["scan"].isna()][KEYS].head(5)
        sys.exit(f"ERROR: {unmatched} review rows have no manifest match. "
                 f"Pass --keep-unmatched to write anyway.\n{ex}")
    if not a.keep_unmatched:
        merged = merged[merged["scan"].notna()].copy()

    # Wide -> long: one row per (scan, frame).
    rows = []
    source = a.source_label or os.path.basename(a.review)
    for rec in merged.to_dict("records"):
        for idx, col in enumerate(frame_cols):
            val = pd.to_numeric(rec.get(col), errors="coerce")
            if pd.isna(val):
                continue
            rows.append({
                "subject_id": rec["subject_id"],
                "session_id": rec["session_id"],
                "run_id": rec["run_id"],
                "suffix": rec.get("suffix", "epi"),
                "dir": rec["dir"],
                "acq": rec.get("acq", ""),
                "scan": rec["scan"],
                "QU_motion": float(val),
                "scanner_manufacturer": rec.get("scanner_manufacturer", ""),
                "nrev": rec.get("nrev", ""),
                "QU_motion_source": f"{source}:{col}",
                "frame_index": idx,
            })
    out = pd.DataFrame(rows)
    if out.empty:
        sys.exit("ERROR: no rated frames survived; check --frame-columns")

    out = out[OUT_COLS]
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"\nwrote {a.output}: {len(out)} frame rows, "
          f"{out['scan'].nunique()} scans, {out['subject_id'].nunique()} subjects")

    # ---- what the labels look like -------------------------------------
    per_scan = out.groupby("scan")["QU_motion"].agg(["count", "min", "max", "mean"])
    two = per_scan[per_scan["count"] == 2]
    disc = int((two["min"] != two["max"]).sum())
    print(f"label mean {out['QU_motion'].mean():.4f}  sd {out['QU_motion'].std():.4f}")
    if len(two):
        print(f"two-frame scans: {len(two)}; rated differently across volumes: "
              f"{disc} ({disc / len(two):.1%})")
        if disc == 0:
            print("  NOTE: no scan is rated differently across its volumes, so "
                  "per-frame training cannot help. Use LABEL_SCOPE=scan.")

    # ---- inter-rater ceiling -------------------------------------------
    if a.second_rater:
        if a.second_rater not in merged.columns:
            print(f"\n--second-rater {a.second_rater!r} not found; columns: "
                  f"{', '.join(map(str, merged.columns))}")
        else:
            other = pd.to_numeric(merged[a.second_rater], errors="coerce")
            mine = merged[frame_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            ok = other.notna() & mine.notna()
            n = int(ok.sum())
            if n >= 4 and other[ok].std() > 0 and mine[ok].std() > 0:
                r = float(np.corrcoef(other[ok], mine[ok])[0, 1])
                exact = float((other[ok] == mine[ok]).mean())
                mae = float((other[ok] - mine[ok]).abs().mean())
                print(f"\ninter-rater ({a.second_rater} vs mean of "
                      f"{'/'.join(frame_cols)}), n = {n}")
                print(f"  r = {r:+.4f}   exact agreement = {exact:.1%}   "
                      f"MAE = {mae:.4f}")
                print(f"  A model cannot meaningfully exceed r = {r:.3f} "
                      f"against these labels.")
            else:
                print(f"\ninter-rater: not computable (n={n})")

    # ---- selection warning ---------------------------------------------
    devcols = [c for c in merged.columns if str(c).startswith("dev")]
    if devcols:
        print("\nNOTE: this export carries", ", ".join(map(str, devcols)) +
              " -- the scans were selected by model error, so metrics computed")
        print("      on them do not transfer to the full cohort.")


if __name__ == "__main__":
    main()
