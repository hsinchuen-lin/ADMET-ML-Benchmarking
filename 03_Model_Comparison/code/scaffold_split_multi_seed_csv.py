#!/usr/bin/env python3
# Split CSV data into train, validation, and test sets by Murcko scaffold.
# Keep each scaffold group in one split and optionally balance label counts.
# Generate one split per seed, preserving all input columns.
# Save train.csv, val.csv, test.csv, and split_report.json for each seed.
# Example: python scaffold_split_multi_seed_csv.py --csv my.csv --seeds 7,17,27,37,47
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import pandas as pd

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem.Scaffolds import MurckoScaffold
except ImportError as exc:  # pragma: no cover
    raise SystemExit("RDKit is required: conda install -c conda-forge rdkit") from exc

SMILES_CANDIDATES = ["SMILES", "smiles", "Drug", "Canonical_SMILES", "canonical_smiles", "mol", "Molecule"]


# Cache scaffold keys, using canonical SMILES for acyclic molecules.
@lru_cache(maxsize=None)
def scaffold_key(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return f"invalid::{smiles}"
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        try:
            mol = Chem.Mol(mol)
            Chem.RemoveStereochemistry(mol)
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            try:
                return f"fallback::{Chem.MolToSmiles(mol, isomericSmiles=False)}"
            except Exception:
                return f"invalid::{smiles}"
    return scaffold or f"empty::{Chem.MolToSmiles(mol, isomericSmiles=False)}"


def scaffold_buckets(smiles: Sequence[str], *, seed: int) -> list[list[int]]:
    # Group rows by scaffold, shuffle by seed, then sort largest groups first.
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles):
        buckets[scaffold_key(smi)].append(idx)
    rng = random.Random(seed)
    items = list(buckets.values())
    rng.shuffle(items)
    items.sort(key=len, reverse=True)
    return items


# Assign whole scaffold groups to the requested split sizes.
def scaffold_split(smiles, *, ratios, seed) -> dict[str, list[int]]:
    n = len(smiles)
    n_train, n_val = int(round(n * ratios[0])), int(round(n * ratios[1]))
    splits = {"train": [], "val": [], "test": []}
    for bucket in scaffold_buckets(smiles, seed=seed):
        if len(splits["train"]) + len(bucket) <= n_train:
            tgt = "train"
        elif len(splits["val"]) + len(bucket) <= n_val:
            tgt = "val"
        else:
            tgt = "test"
        splits[tgt].extend(bucket)
    return {k: sorted(v) for k, v in splits.items()}


# Count samples and available labels for each scaffold group.
def _bucket_feature(indices, values, mask, task_types) -> list[float]:
    feat = [float(len(indices))]
    for j, ttype in enumerate(task_types):
        valid = [i for i in indices if mask[i][j]]
        vc = float(len(valid))
        if ttype == "cls":
            pos = float(sum(1 for i in valid if values[i][j] >= 0.5))
            feat.extend([vc, pos, vc - pos])
        else:
            feat.append(vc)
    return feat


# Score size and label count deviations, penalizing oversized splits.
def _score(counts, targets, *, size_slack) -> float:
    s = 0.0
    for c, t in zip(counts, targets):
        denom = t if t > 1.0 else 1.0
        s += ((c - t) / denom) ** 2
    size_t = targets[0] if targets[0] > 1.0 else 1.0
    excess = max(0.0, counts[0] - targets[0] * (1.0 + size_slack)) / size_t
    return s + 1000.0 * (excess ** 2)


# Assign scaffold groups to balance split sizes and task label counts.
def task_aware_split(smiles, *, values, mask, task_types, ratios, seed, size_slack) -> dict[str, list[int]]:
    names = ("train", "val", "test")
    total = _bucket_feature(list(range(len(smiles))), values, mask, task_types)
    targets = {name: [r * t for t in total] for name, r in zip(names, ratios)}
    counts = {name: [0.0] * len(total) for name in names}
    splits = {name: [] for name in names}
    for bucket in scaffold_buckets(smiles, seed=seed):
        feat = _bucket_feature(bucket, values, mask, task_types)
        best_name, best = names[0], math.inf
        for name in names:
            cand = [c + f for c, f in zip(counts[name], feat)]
            sc = _score(cand, targets[name], size_slack=size_slack)
            if sc < best:
                best, best_name = sc, name
        counts[best_name] = [c + f for c, f in zip(counts[best_name], feat)]
        splits[best_name].extend(bucket)
    return {k: sorted(v) for k, v in splits.items()}


# Select the requested SMILES column or detect a supported column name.
def _pick_smiles_col(df, override):
    if override:
        if override not in df.columns:
            raise SystemExit(f"SMILES column '{override}' was not found; available columns: {list(df.columns)}")
        return override
    for c in SMILES_CANDIDATES:
        if c in df.columns:
            return c
    raise SystemExit(f"No SMILES column detected; use --smiles-col. Available columns: {list(df.columns)}")


# Select label columns or detect numeric columns automatically.
def _resolve_label_cols(df, smiles_col, arg):
    if arg and arg.lower() == "none":
        return []
    if arg:
        cols = [c.strip() for c in arg.split(",")]
        bad = [c for c in cols if c not in df.columns]
        if bad:
            raise SystemExit(f"Label columns not found: {bad}; available columns: {list(df.columns)}")
        return cols
    # Exclude SMILES and identifier columns during automatic detection.
    auto = []
    for c in df.columns:
        if c == smiles_col or any(t in c.lower() for t in ("id", "name", "index", "unnamed")):
            continue
        if pd.to_numeric(df[c], errors="coerce").notna().any():
            auto.append(c)
    return auto


# Treat binary labels as classification and other labels as regression.
def _infer_type(series) -> str:
    v = pd.to_numeric(series, errors="coerce").dropna().unique()
    return "cls" if set(v).issubset({0.0, 1.0}) else "reg"


# Parse options and generate a split for each seed.
def main():
    ap = argparse.ArgumentParser(description="Split CSV data by Murcko scaffold for one or more seeds.")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--smiles-col", default=None, help="SMILES column name; auto-detect when omitted.")
    ap.add_argument("--label-cols", default=None, help="Comma-separated label columns; auto-detect numeric columns when omitted. Use 'none' to disable label balancing.")
    ap.add_argument("--out-dir", default=None, help="Output directory; defaults to <CSV directory>/scaffold_split.")
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size-slack", type=float, default=0.03)
    ap.add_argument("--seeds", default=None,
                    help="Comma-separated split seeds, e.g. 7,17,27,37,47; save each split in seed_<s>/. Omit to use --seed. "
                         "Each seed generates a split, unlike model_seed_ensemble, which changes model seeds on a fixed split.")
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SystemExit(f"Split ratios must sum to 1; received {ratios}")

    csv_path = Path(args.csv)
    df = pd.read_csv(csv_path)
    smiles_col = _pick_smiles_col(df, args.smiles_col)
    label_cols = _resolve_label_cols(df, smiles_col, args.label_cols)
    smiles = df[smiles_col].astype(str).tolist()

    # Precompute label features and cache scaffold keys for all seeds.
    if label_cols:
        task_types = [_infer_type(df[c]) for c in label_cols]
        cols = [pd.to_numeric(df[c], errors="coerce") for c in label_cols]
        mask = [[bool(cols[j].notna().iloc[i]) for j in range(len(label_cols))] for i in range(len(df))]
        values = [[float(cols[j].iloc[i]) if mask[i][j] else 0.0 for j in range(len(label_cols))] for i in range(len(df))]
        method = "task_aware_scaffold"
    else:
        task_types, values, mask, method = [], None, None, "scaffold"
    keys = [scaffold_key(s) for s in smiles]

    # Save one seed's CSV splits and scaffold overlap report.
    def emit(seed: int, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if label_cols:
            splits = task_aware_split(smiles, values=values, mask=mask, task_types=task_types,
                                      ratios=ratios, seed=seed, size_slack=args.size_slack)
        else:
            splits = scaffold_split(smiles, ratios=ratios, seed=seed)
        for name in ("train", "val", "test"):
            df.iloc[splits[name]].to_csv(out_dir / f"{name}.csv", index=False)
        key_of = {name: {keys[i] for i in idx} for name, idx in splits.items()}
        report = {
            "csv": str(csv_path), "method": method, "smiles_col": smiles_col,
            "label_cols": label_cols, "task_types": task_types,
            "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
            "seed": seed, "n_total": len(df),
            "sizes": {name: len(idx) for name, idx in splits.items()},
            "n_unique_scaffolds": {name: len(key_of[name]) for name in splits},
            "scaffold_overlap": {
                "train_test": len(key_of["train"] & key_of["test"]),
                "train_val": len(key_of["train"] & key_of["val"]),
                "val_test": len(key_of["val"] & key_of["test"]),
            },
        }
        for j, c in enumerate(label_cols):
            dist = {}
            for name, idx in splits.items():
                vals = [values[i][j] for i in idx if mask[i][j]]
                if not vals:
                    dist[name] = None
                elif task_types[j] == "cls":
                    dist[name] = {"n": len(vals), "pos_rate": round(sum(vals) / len(vals), 4)}
                else:
                    dist[name] = {"n": len(vals), "mean": round(sum(vals) / len(vals), 4)}
            report[f"label_dist::{c}"] = dist
        (out_dir / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        ov = report["scaffold_overlap"]
        ok = "disjoint" if ov["train_test"] == ov["train_val"] == ov["val_test"] == 0 else "overlap detected"
        print(f"[seed {seed}] train={report['sizes']['train']} val={report['sizes']['val']} "
              f"test={report['sizes']['test']} | scaffold {ok} | output: {out_dir}/")

    base_out = Path(args.out_dir) if args.out_dir else csv_path.parent / "scaffold_split"
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    print(f"[method] {method}  smiles_col={smiles_col}  label_cols={label_cols or '(none)'}  seeds={seeds}  ({len(df)} molecules)")
    for seed in seeds:
        emit(seed, base_out / f"seed_{seed}" if len(seeds) > 1 else base_out)


if __name__ == "__main__":
    main()
