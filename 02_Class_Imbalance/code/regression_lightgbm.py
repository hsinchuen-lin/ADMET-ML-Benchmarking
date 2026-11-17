import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lightgbm import LGBMRegressor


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
        description="LightGBM regression using pre-generated scaffold splits."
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
        default="lightgbm_regression",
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

    split_dfs = {
        name: pd.read_csv(path, low_memory=False) for name, path in split_paths.items()
    }
    for name, split_df in split_dfs.items():
        if SMILES_COL not in split_df.columns:
            raise ValueError(f"{split_paths[name]} is missing required column '{SMILES_COL}'.")
    return split_dfs


# Identify regression tasks across all splits.
def infer_regression_tasks(split_dfs_by_seed):
    task_cols = set()
    for split_dfs in split_dfs_by_seed.values():
        for split_df in split_dfs.values():
            task_cols.update(c for c in split_df.columns if c not in META_COLS)

    regression_tasks = []
    for col in sorted(task_cols):
        values = []
        for split_dfs in split_dfs_by_seed.values():
            for split_df in split_dfs.values():
                if col in split_df.columns:
                    numeric = pd.to_numeric(split_df[col], errors="coerce").dropna()
                    values.extend(numeric.unique().tolist())

        unique_values = set(values)
        if not unique_values:
            continue
        if unique_values.issubset({0, 1, 0.0, 1.0}):
            continue
        regression_tasks.append(col)

    return regression_tasks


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
        fp_dict[smiles] = smiles_to_morgan(smiles, radius=2, n_bits=2048)
        desc_dict[smiles] = smiles_to_rdkit_descriptors(smiles)

    print("Precompute done.")
    return fp_dict, desc_dict


# Build feature arrays and labels for one task and split.
def build_xy(split_df, task, fp_dict, desc_dict):
    if task not in split_df.columns:
        return None, None

    data = split_df[[SMILES_COL, task]].dropna(subset=[SMILES_COL, task]).copy()
    data[SMILES_COL] = data[SMILES_COL].astype(str)
    data[task] = pd.to_numeric(data[task], errors="coerce")
    data = data.dropna(subset=[task]).copy()

    data["ecfp4"] = data[SMILES_COL].map(fp_dict)
    data["rdkit_desc"] = data[SMILES_COL].map(desc_dict)
    valid_features = data["ecfp4"].map(lambda value: value is not None) & data[
        "rdkit_desc"
    ].map(lambda value: value is not None)
    data = data[valid_features].copy()

    if data.empty:
        return None, None

    x_ecfp = np.stack(data["ecfp4"].values).astype(float)
    x_desc = np.stack(data["rdkit_desc"].values).astype(float)
    x_desc[~np.isfinite(x_desc)] = np.nan
    x = np.concatenate([x_ecfp, x_desc], axis=1)
    y = data[task].values.astype(float)
    return x, y


# Choose log transforms using train and validation labels across all seeds.
def determine_task_log_transforms(regression_tasks, split_dfs_by_seed, fp_dict, desc_dict):
    use_log_by_task = {}

    for task in regression_tasks:
        y_parts = []
        for split_dfs in split_dfs_by_seed.values():
            for split_name in ("train", "val"):
                _, y = build_xy(split_dfs[split_name], task, fp_dict, desc_dict)
                if y is not None:
                    y_parts.append(y)

        if not y_parts:
            print(f"{task}: no train/val labels after feature generation, use original target without log transform")
            use_log_by_task[task] = False
            continue

        y_all_train_val = np.concatenate(y_parts, axis=0)
        if np.any(y_all_train_val <= 0):
            print(f"{task}: all-seed train/val contains non-positive values, use original target without log transform")
            use_log_by_task[task] = False
        else:
            print(f"{task}: all-seed train/val is positive, use log transform")
            use_log_by_task[task] = True

    return use_log_by_task


# Fit LightGBM on the selected target scale.
def fit_model(params, x_train, y_train):
    model = LGBMRegressor(**params)
    model.fit(x_train, y_train)
    return model


# Convert predictions back to the original target scale.
def predict_original_scale(model, x, use_log_transform):
    y_pred_model = model.predict(x)
    if use_log_transform:
        return np.exp(y_pred_model)
    return y_pred_model


# Calculate regression metrics on the original target scale.
def calculate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    spearman = spearmanr(y_true, y_pred).correlation
    if np.isnan(spearman):
        spearman = 0.0

    return rmse, mae, r2, spearman


# Tune on validation data, refit on train and validation, then evaluate on test.
def run_task_seed(task, seed, split_dfs, fp_dict, desc_dict, n_trials, use_log_transform):
    print("=" * 50)
    print(f"Regression TASK: {task} | seed: {seed}")

    x_train, y_train = build_xy(split_dfs["train"], task, fp_dict, desc_dict)
    x_val, y_val = build_xy(split_dfs["val"], task, fp_dict, desc_dict)
    x_test, y_test = build_xy(split_dfs["test"], task, fp_dict, desc_dict)

    if x_train is None or x_val is None or x_test is None:
        print("Skipped: no labeled rows after feature generation.")
        return None

    y_train_val = np.concatenate([y_train, y_val], axis=0)
    print(f"{task}: target transform for all seeds is {'log' if use_log_transform else 'none'}")

    y_train_model = np.log(y_train) if use_log_transform else y_train

    print("train shape:", x_train.shape)
    print("val shape:", x_val.shape)
    print("test shape:", x_test.shape)
    print("train/val target min:", np.min(y_train_val))
    print("train/val target max:", np.max(y_train_val))
    print("train/val target mean:", np.mean(y_train_val))
    print("train/val target std:", np.std(y_train_val))

    # Tune hyperparameters using validation RMSE.
    def objective(trial):
        max_depth = trial.suggest_int("max_depth", 3, 10)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": max_depth,
            "num_leaves": trial.suggest_int("num_leaves", 2, min(256, 2**max_depth)),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "min_child_weight": trial.suggest_float("min_child_weight", 1e-3, 10, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "objective": "regression",
            "metric": "rmse",
            "random_state": seed,
            "n_jobs": 8,
            "verbose": -1,
        }

        model = fit_model(params, x_train, y_train_model)
        y_val_pred = predict_original_scale(model, x_val, use_log_transform)
        rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        return rmse

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    print("Best Optuna RMSE:", study.best_value)

    best_params = study.best_params.copy()
    best_params.update(
        {
            "objective": "regression",
            "metric": "rmse",
            "random_state": seed,
            "n_jobs": 8,
            "subsample_freq": 1,
            "verbose": -1,
        }
    )

    x_train_val = np.concatenate([x_train, x_val], axis=0)
    y_train_val_model = np.log(y_train_val) if use_log_transform else y_train_val

    model = fit_model(best_params, x_train_val, y_train_val_model)
    y_test_pred = predict_original_scale(model, x_test, use_log_transform)

    rmse, mae, r2, spearman = calculate_metrics(y_test, y_test_pred)

    print(
        f"Test: RMSE={rmse:.4f}, MAE={mae:.4f}, "
        f"R2={r2:.4f}, Spearman={spearman:.4f}"
    )

    return {
        "task": task,
        "seed": seed,
        "target_transform": "log" if use_log_transform else "none",
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "spearman": spearman,
        "optuna_best_rmse": study.best_value,
        "best_params": json.dumps(study.best_params, sort_keys=True),
    }


# Summarize task metrics across seeds.
def summarize_results(details_df):
    metric_cols = ["rmse", "mae", "r2", "spearman"]
    summary_rows = []

    for task, task_df in details_df.groupby("task", sort=True):
        row = {
            "task": task,
            "n_seeds": int(task_df["seed"].nunique()),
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

    split_dfs_by_seed = {seed: load_split(split_root, seed) for seed in seeds}
    regression_tasks = infer_regression_tasks(split_dfs_by_seed)

    print("Regression tasks:", regression_tasks)
    fp_dict, desc_dict = precompute_features(split_dfs_by_seed)
    use_log_by_task = determine_task_log_transforms(
        regression_tasks,
        split_dfs_by_seed,
        fp_dict,
        desc_dict,
    )

    details_path = Path(f"{args.output_prefix}_seed_details.csv")
    summary_path = Path(f"{args.output_prefix}_seed_summary.csv")

    detail_rows = []
    for task in regression_tasks:
        for seed in seeds:
            result = run_task_seed(
                task,
                seed,
                split_dfs_by_seed[seed],
                fp_dict,
                desc_dict,
                args.n_trials,
                use_log_by_task[task],
            )
            if result is not None:
                detail_rows.append(result)
                pd.DataFrame(detail_rows).to_csv(details_path, index=False)
                print(f"Saved partial details: {details_path}")

    details_df = pd.DataFrame(detail_rows)
    if details_df.empty:
        raise RuntimeError("No regression results were produced.")

    summary_df = summarize_results(details_df)

    details_df.to_csv(details_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"Saved details: {details_path}")
    print(f"Saved summary: {summary_path}")
    print(summary_df)


if __name__ == "__main__":
    main()
