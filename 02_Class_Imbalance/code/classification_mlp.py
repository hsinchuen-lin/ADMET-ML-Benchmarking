import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


optuna.logging.set_verbosity(optuna.logging.WARNING)
RDLogger.DisableLog("rdApp.*")

SMILES_COL = "SMILES"
DEFAULT_SEEDS = [7, 17, 27, 37, 47]

META_COLS = {
    "SMILES",
    "raw_smiles",
    "canonical_isomeric_smiles",
    "canonical_nonisomeric_smiles",
    "valid_flag",
    "stereo_specified_flag",
    "error_msg",
    "duplicate_iso_flag",
    "duplicate_noniso_flag",
}

# Parse command-line arguments.
def parse_args():
    parser = argparse.ArgumentParser(
        description="MLPClassifier classification using pre-generated scaffold splits."
    )
    parser.add_argument(
        "--split-root",
        default="splits/admetsar3_multi_seed",
        help="Directory containing seed_<seed>/train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated split seeds to run.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=10,
        help="Number of Optuna trials per task and seed.",
    )
    parser.add_argument(
        "--output-prefix",
        default="mlp_classifier_classification",
        help="Output prefix for *_seed_details.csv and *_seed_summary.csv.",
    )
    return parser.parse_args()


# Parse the comma-separated split seeds.
def parse_seeds(seed_text):
    seeds = [int(seed.strip()) for seed in seed_text.split(",") if seed.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer seed.")
    return seeds


# Generate ECFP4 fingerprints from SMILES.
def smiles_to_morgan(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=n_bits,
        useChirality=True,
    )
    arr = np.zeros((n_bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


rdkit_desc_names = [name for name, func in Descriptors.descList]
print("Number of RDKit descriptors:", len(rdkit_desc_names))


# Calculate RDKit descriptors and replace invalid values with NaN.
def smiles_to_rdkit_descriptors(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None

    desc_values = []
    for name, func in Descriptors.descList:
        try:
            value = func(mol)
        except Exception:
            value = np.nan
        desc_values.append(value)

    arr = np.array(desc_values, dtype=float)
    arr[~np.isfinite(arr)] = np.nan
    return arr


# Load train, validation, and test splits for one seed.
def load_split(split_root, seed):
    seed_dir = split_root / f"seed_{seed}"
    split_paths = {
        "train": seed_dir / "train.csv",
        "val": seed_dir / "val.csv",
        "test": seed_dir / "test.csv",
    }
    missing = [str(path) for path in split_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing split file(s) for seed {seed}: " + ", ".join(missing)
        )

    split_dfs = {name: pd.read_csv(path, low_memory=False) for name, path in split_paths.items()}
    for name, split_df in split_dfs.items():
        if SMILES_COL not in split_df.columns:
            raise ValueError(f"{split_paths[name]} is missing required column '{SMILES_COL}'.")
    return split_dfs


# Identify binary classification tasks across all splits.
def infer_classification_tasks(split_dfs_by_seed):
    task_cols = set()
    for split_dfs in split_dfs_by_seed.values():
        for split_df in split_dfs.values():
            task_cols.update(c for c in split_df.columns if c not in META_COLS)

    classification_tasks = []
    for col in sorted(task_cols):
        values = []
        for split_dfs in split_dfs_by_seed.values():
            for split_df in split_dfs.values():
                if col in split_df.columns:
                    numeric = pd.to_numeric(split_df[col], errors="coerce").dropna()
                    values.extend(numeric.unique().tolist())
        unique_values = set(values)
        if unique_values and unique_values.issubset({0, 1, 0.0, 1.0}):
            classification_tasks.append(col)

    return classification_tasks


# Precompute ECFP4 fingerprints and RDKit descriptors for all seeds.
def precompute_features(split_dfs_by_seed):
    print("Precomputing ECFP4 and RDKit descriptors...")
    all_smiles = pd.concat(
        [
            split_df[SMILES_COL].dropna().astype(str)
            for split_dfs in split_dfs_by_seed.values()
            for split_df in split_dfs.values()
        ],
        ignore_index=True,
    ).unique()

    fp_dict = {}
    desc_dict = {}
    for smiles in all_smiles:
        fp_dict[smiles] = smiles_to_morgan(smiles)
        desc_dict[smiles] = smiles_to_rdkit_descriptors(smiles)

    print("Precompute done.")
    return fp_dict, desc_dict


# Build feature arrays and labels for one task and split.
def build_xy(split_df, task, fp_dict, desc_dict):
    data = split_df[[SMILES_COL, task]].dropna(subset=[SMILES_COL, task]).copy()
    data[SMILES_COL] = data[SMILES_COL].astype(str)
    data[task] = pd.to_numeric(data[task], errors="coerce")
    data = data.dropna(subset=[task]).copy()
    data[task] = data[task].astype(int)

    data["ecfp4"] = data[SMILES_COL].map(fp_dict)
    data["rdkit_desc"] = data[SMILES_COL].map(desc_dict)
    valid_features = data["ecfp4"].map(lambda value: value is not None) & data[
        "rdkit_desc"
    ].map(lambda value: value is not None)
    data = data[valid_features].copy()

    if data.empty:
        return None, None

    x_ecfp4 = np.stack(data["ecfp4"].values)
    x_desc = np.stack(data["rdkit_desc"].values).astype(float)
    x_desc[~np.isfinite(x_desc)] = np.nan
    x = np.concatenate([x_ecfp4, x_desc], axis=1)
    y = data[task].values
    return x, y


# Return NaN when labels contain fewer than two classes.
def safe_binary_metric(metric_func, y_true, values):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return metric_func(y_true, values)


# Fit an MLP pipeline with balanced sample weights.
def fit_model(params, x_train, y_train):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(**params),
    )
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    model.fit(x_train, y_train, mlpclassifier__sample_weight=sample_weight)
    return model


# Tune on validation data, refit on train and validation, then evaluate on test.
def run_task_seed(task, seed, split_dfs, fp_dict, desc_dict, n_trials):
    print("=" * 50)
    print(f"TASK: {task} | seed: {seed}")

    x_train, y_train = build_xy(split_dfs["train"], task, fp_dict, desc_dict)
    x_val, y_val = build_xy(split_dfs["val"], task, fp_dict, desc_dict)
    x_test, y_test = build_xy(split_dfs["test"], task, fp_dict, desc_dict)

    if x_train is None or x_val is None or x_test is None:
        print("Skipped: no labeled rows after feature generation.")
        return None

    if len(np.unique(y_train)) < 2:
        print("Skipped: train split has fewer than two classes.")
        return None

    print("train shape:", x_train.shape, "label counts:", np.bincount(y_train, minlength=2))
    print("val shape:", x_val.shape, "label counts:", np.bincount(y_val, minlength=2))
    print("test shape:", x_test.shape, "label counts:", np.bincount(y_test, minlength=2))

    # Tune hyperparameters using validation ROC-AUC.
    def objective(trial):
        hidden_layer_sizes = trial.suggest_categorical(
            "hidden_layer_sizes",
            ["64", "128", "256", "128,64", "256,128"],
        )
        params = {
            "hidden_layer_sizes": tuple(int(size) for size in hidden_layer_sizes.split(",")),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float(
                "learning_rate_init",
                1e-5,
                1e-2,
                log=True,
            ),
            "activation": "relu",
            "solver": "adam",
            "batch_size": 128,
            "max_iter": 500,
            "random_state": seed,
            "early_stopping": False,
        }

        model = fit_model(params, x_train, y_train)
        y_val_prob = model.predict_proba(x_val)[:, 1]
        auc = safe_binary_metric(roc_auc_score, y_val, y_val_prob)
        return 0.5 if np.isnan(auc) else auc

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params.copy()
    best_params["hidden_layer_sizes"] = tuple(
        int(size) for size in best_params["hidden_layer_sizes"].split(",")
    )
    best_params.update(
        {
            "activation": "relu",
            "solver": "adam",
            "batch_size": 128,
            "max_iter": 500,
            "random_state": seed,
            "early_stopping": False,
        }
    )

    x_train_val = np.concatenate([x_train, x_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)
    model = fit_model(best_params, x_train_val, y_train_val)

    y_prob = model.predict_proba(x_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    roc_auc = safe_binary_metric(roc_auc_score, y_test, y_prob)
    pr_auc = safe_binary_metric(average_precision_score, y_test, y_prob)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_test, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    print(
        f"Test: ROC-AUC={roc_auc:.4f}, PR-AUC={pr_auc:.4f}, "
        f"Precision={precision:.4f}, Recall={recall:.4f}, "
        f"F1={f1:.4f}, MCC={mcc:.4f}"
    )
    print("Confusion Matrix:")
    print(np.array([[tn, fp], [fn, tp]]))

    return {
        "task": task,
        "seed": seed,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "train_positive": int(np.sum(y_train == 1)),
        "train_negative": int(np.sum(y_train == 0)),
        "val_positive": int(np.sum(y_val == 1)),
        "val_negative": int(np.sum(y_val == 0)),
        "test_positive": int(np.sum(y_test == 1)),
        "test_negative": int(np.sum(y_test == 0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "optuna_best_roc_auc": study.best_value,
        "best_params": json.dumps(study.best_params, sort_keys=True),
    }


# Summarize task metrics across seeds.
def summarize_results(details_df):
    metric_cols = ["roc_auc", "pr_auc", "precision", "recall", "f1", "mcc"]
    summary_rows = []

    for task, task_df in details_df.groupby("task", sort=True):
        row = {
            "task": task,
            "n_seeds": int(task_df["seed"].nunique()),
            "tn_total": int(task_df["tn"].sum()),
            "fp_total": int(task_df["fp"].sum()),
            "fn_total": int(task_df["fn"].sum()),
            "tp_total": int(task_df["tp"].sum()),
        }
        for metric in metric_cols:
            row[f"{metric}_mean"] = task_df[metric].mean()
            row[f"{metric}_std"] = task_df[metric].std(ddof=1)
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


# Run all tasks and seeds, then save detailed and summary results.
def main():
    args = parse_args()
    split_root = Path(args.split_root)
    seeds = parse_seeds(args.seeds)
    output_prefix = args.output_prefix
    if "_sample_weight" not in output_prefix:
        output_prefix = f"{output_prefix}_sample_weight"

    split_dfs_by_seed = {seed: load_split(split_root, seed) for seed in seeds}
    classification_tasks = infer_classification_tasks(split_dfs_by_seed)

    print("Classification tasks:", classification_tasks)
    fp_dict, desc_dict = precompute_features(split_dfs_by_seed)

    details_path = Path(f"{output_prefix}_seed_details.csv")
    summary_path = Path(f"{output_prefix}_seed_summary.csv")

    detail_rows = []
    for task in classification_tasks:
        for seed in seeds:
            result = run_task_seed(
                task,
                seed,
                split_dfs_by_seed[seed],
                fp_dict,
                desc_dict,
                args.n_trials,
            )
            if result is not None:
                detail_rows.append(result)
                pd.DataFrame(detail_rows).to_csv(details_path, index=False)
                print(f"Saved partial details: {details_path}")

    details_df = pd.DataFrame(detail_rows)
    if details_df.empty:
        raise RuntimeError("No classification results were produced.")

    summary_df = summarize_results(details_df)
    details_path = Path(f"{output_prefix}_seed_details.csv")
    summary_path = Path(f"{output_prefix}_seed_summary.csv")

    details_df.to_csv(details_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved details: {details_path}")
    print(f"Saved summary: {summary_path}")
    print(summary_df)


if __name__ == "__main__":
    main()
