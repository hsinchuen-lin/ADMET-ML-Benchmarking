import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import DataStructs, MACCSkeys, Descriptors
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
from rdkit.Chem.Scaffolds import MurckoScaffold
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
import time

# Load valid, non-duplicate rows with SMILES.
df = pd.read_csv("tdc_admet_all.csv", low_memory=False)

SMILES_COL = "canonical_isomeric_smiles"

df = df[df["valid_flag"] == 1].copy()
df = df.dropna(subset=[SMILES_COL]).copy()
df = df[df["duplicate_iso_flag"] == 0].copy()

# print(df.shape)
# Separate task columns from metadata.
meta_cols = [
    "SMILES",
    "raw_smiles",
    "canonical_isomeric_smiles",
    "canonical_nonisomeric_smiles",
    "valid_flag",
    "stereo_specified_flag",
    "error_msg",
    "duplicate_iso_flag",
    "duplicate_noniso_flag" 
]

task_cols = [c for c in df.columns if c not in meta_cols]

# Identify classification and regression tasks.
classification_tasks = []
regression_tasks = []

for col in task_cols:
    vals = set(df[col].dropna().unique())

    if vals.issubset({0, 1, 0.0, 1.0}):
        classification_tasks.append(col)
    else:
        regression_tasks.append(col)

# print("Classification tasks:")
# print(classification_tasks)

# print("Regression tasks:")
# print(regression_tasks)

# Generate MACCS fingerprints, RDKit descriptors, and scaffolds from SMILES.
def generate_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol,
        includeChirality=False
    )

def smiles_to_maccs(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = MACCSkeys.GenMACCSKeys(mol)

    arr = np.zeros((fp.GetNumBits(),), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

rdkit_desc_names = [name for name, func in Descriptors.descList]
print("Number of RDKit descriptors:", len(rdkit_desc_names))

def smiles_to_rdkit_descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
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

# Precompute MACCS fingerprints, RDKit descriptors, and scaffolds for all tasks.
print("Precomputing MACCS, RDKit descriptors, and scaffolds...")

maccs_dict = {}
desc_dict = {}
scaffold_dict = {}

unique_smiles = df[SMILES_COL].dropna().unique()

for smiles in unique_smiles:
    maccs_dict[smiles] = smiles_to_maccs(smiles)
    desc_dict[smiles] = smiles_to_rdkit_descriptors(smiles)
    scaffold_dict[smiles] = generate_scaffold(smiles)

df["maccs"] = df[SMILES_COL].map(maccs_dict)
df["rdkit_desc"] = df[SMILES_COL].map(desc_dict)
df["scaffold"] = df[SMILES_COL].map(scaffold_dict)

df = df.dropna(subset=["maccs", "rdkit_desc", "scaffold"]).copy()

print("Precompute done.")

# Run XGBoost regression with Optuna and 5-fold scaffold CV.
def run_regression_task(TASK, n_trials=10):

    print("=" * 50)
    print("Regression TASK:", TASK)

    data = df[[SMILES_COL, TASK,"maccs", "rdkit_desc", "scaffold"]].dropna().copy()

    X_maccs = np.stack(data["maccs"].values).astype(float)
    X_desc = np.stack(data["rdkit_desc"].values).astype(float)
    X_desc[~np.isfinite(X_desc)] = np.nan
    X = np.concatenate([X_maccs, X_desc], axis=1)

    y = data[TASK].values.astype(float)
    scaffolds = data["scaffold"].values

    print("data shape:", data.shape)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    
    print("target min:", np.min(y))
    print("target max:", np.max(y))
    print("target mean:", np.mean(y))
    print("target std:", np.std(y))

    # Split scaffold groups into balanced folds.
    def scaffold_split_indices(scaffolds, n_splits=5, seed=42):
        scaffold_to_indices = {}

        for idx, scaffold in enumerate(scaffolds):
            scaffold_to_indices.setdefault(scaffold, []).append(idx)

        scaffold_groups = list(scaffold_to_indices.values())

        rng = np.random.RandomState(seed)
        rng.shuffle(scaffold_groups)

        folds = [[] for _ in range(n_splits)]

        for group in scaffold_groups:
            fold_sizes = [len(fold) for fold in folds]
            smallest_fold = np.argmin(fold_sizes)
            folds[smallest_fold].extend(group)

        for i in range(n_splits):
            val_idx = np.array(folds[i])
            train_idx = np.array([
                idx for j in range(n_splits) if j != i
                for idx in folds[j]
            ])
            yield train_idx, val_idx

    # Log-transform targets only when all values are positive.
    # if np.any(y <= 0):
    #     print(f"Skip {TASK}: contains non-positive values")
    #     return None
    # y_log = np.log(y)
    if np.any(y <= 0):
        print(f"{TASK}: contains non-positive values, use original target without log transform")
        use_log_transform = False
        y_model = y
    else:
        print(f"{TASK}: use log transform")
        use_log_transform = True
        y_model = np.log(y)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "random_state": 42,
            "n_jobs": 4,
            "verbosity": 0
        }

        # Calculate mean RMSE across scaffold folds.
        rmse_scores = []

        for train_idx, val_idx in scaffold_split_indices(scaffolds, n_splits=5, seed=42):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y_model[train_idx]
            # Keep validation targets on the original scale.
            y_val_orig = y[val_idx]

            model = XGBRegressor(**params)
            model.fit(X_train, y_train)

            # y_pred_log = model.predict(X_val)
            # y_pred = np.exp(y_pred_log)
            
            y_pred_model = model.predict(X_val)

            if use_log_transform:
                y_pred = np.exp(y_pred_model)
            else:
                y_pred = y_pred_model

            rmse = np.sqrt(mean_squared_error(y_val_orig, y_pred))
            rmse_scores.append(rmse)

        return np.mean(rmse_scores)
    
        
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    print("Best Optuna RMSE:", study.best_value)

    best_params = study.best_params.copy()
    best_params.update({
        "random_state": 42,
        "n_jobs": 4,
        "verbosity": 0
    })

    rmse_scores = []
    mae_scores = []
    r2_scores = []
    spearman_scores = []

    for fold, (train_idx, val_idx) in enumerate(
    scaffold_split_indices(scaffolds, n_splits=5, seed=42),
    start=1
    ):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train = y_model[train_idx]
        y_val_orig = y[val_idx]

        model = XGBRegressor(**best_params)
        model.fit(X_train, y_train)

        # y_pred_log = model.predict(X_val)
        # y_pred = np.exp(y_pred_log)
        y_pred_model = model.predict(X_val)
        if use_log_transform:
            y_pred = np.exp(y_pred_model)
        else:
            y_pred = y_pred_model

        rmse = np.sqrt(mean_squared_error(y_val_orig, y_pred))
        mae = mean_absolute_error(y_val_orig, y_pred)
        r2 = r2_score(y_val_orig, y_pred)

        spearman = spearmanr(y_val_orig, y_pred).correlation
        if np.isnan(spearman):
            spearman = 0.0

        rmse_scores.append(rmse)
        mae_scores.append(mae)
        r2_scores.append(r2)
        spearman_scores.append(spearman)


        print(f"Fold {fold}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

    result = {
        "task": TASK,
        "target_transform": "log" if use_log_transform else "none",
        "model": "XGBoostRegressor",
        "feature": "MACCS+RDKITdesc",
        "smiles_col": SMILES_COL,
        "cv": "5-fold scaffold split",
        "n_samples": len(y),
        "rmse_mean": np.mean(rmse_scores),
        "rmse_std": np.std(rmse_scores),
        "mae_mean": np.mean(mae_scores),
        "mae_std": np.std(mae_scores),
        "r2_mean": np.mean(r2_scores),
        "r2_std": np.std(r2_scores),
        "spearman_mean": np.mean(spearman_scores),
        "spearman_std": np.std(spearman_scores),
        "n_rdkit_descriptors": len(rdkit_desc_names),
        "n_features_total": X.shape[1],
        "optuna_best_rmse": study.best_value,
        "best_params": study.best_params
    }

    print(f"RMSE mean: {np.mean(rmse_scores):.4f} ± {np.std(rmse_scores):.4f}")
    print(f"MAE mean: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")

    return result

# Run all regression tasks and save results.

regression_results = []

for task in regression_tasks:
    result = run_regression_task(task, n_trials=10)

    if result is not None:
        regression_results.append(result)

regression_df = pd.DataFrame(regression_results)

regression_df.to_csv(
    "xgboost_optuna_regression_results_scaffold_maccs_rdkit_desc.csv",
    index=False
)

print(regression_df[[
    "task",
    "n_samples",
    "rmse_mean",
    "rmse_std",
    "mae_mean",
    "mae_std",
    "r2_mean",
    "r2_std",
    "spearman_mean",
    "spearman_std"
]])