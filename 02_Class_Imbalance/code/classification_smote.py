# Classify TDC tasks using ECFP4 fingerprints and RDKit descriptors.
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors
from xgboost import XGBClassifier
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import KFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)

from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# Load valid, non-duplicate rows with SMILES.
df = pd.read_csv("tdc_admet_all.csv", low_memory=False)

SMILES_COL = "canonical_isomeric_smiles"

df = df[df["valid_flag"] == 1].copy()
df = df.dropna(subset=[SMILES_COL]).copy()
df = df[df["duplicate_iso_flag"] == 0].copy()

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


# Generate ECFP4 fingerprints, RDKit descriptors, and scaffolds from SMILES.
def generate_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=mol,
        includeChirality=False
    )

def smiles_to_morgan(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=n_bits,
        useChirality=True
    )
    arr = np.zeros((n_bits,), dtype=np.int8)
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

# Precompute ECFP4 fingerprints, RDKit descriptors, and scaffolds for all tasks.
print("Precomputing ECFP4, rdkit desc and scaffolds...")

fp_dict = {}
desc_dict = {}
scaffold_dict = {}

unique_smiles = df[SMILES_COL].dropna().unique()

for smiles in unique_smiles:
    fp_dict[smiles] = smiles_to_morgan(smiles)
    desc_dict[smiles] = smiles_to_rdkit_descriptors(smiles)
    scaffold_dict[smiles] = generate_scaffold(smiles)

df["ecfp4"] = df[SMILES_COL].map(fp_dict)
df["rdkit_desc"] = df[SMILES_COL].map(desc_dict)
df["scaffold"] = df[SMILES_COL].map(scaffold_dict)

df = df.dropna(subset=["ecfp4", "rdkit_desc", "scaffold"]).copy()

print("Precompute done.")

# Run XGBoost classification with Optuna and 5-fold scaffold CV.
def run_classification_task(TASK, n_trials=10):

    print("=" * 50)
    print("TASK:", TASK)

    # Select labeled rows for this task.
    data = df[[SMILES_COL, TASK,"ecfp4","rdkit_desc","scaffold"]].dropna().copy()
    data[TASK] = data[TASK].astype(int)

    # Build feature arrays and labels from precomputed data.
    X_ecfp4 = np.stack(data["ecfp4"].values)
    X_desc = np.stack(data["rdkit_desc"].values).astype(float)
    X_desc[~np.isfinite(X_desc)] = np.nan
    X = np.concatenate([X_ecfp4, X_desc], axis=1)

    y = data[TASK].values
    scaffolds = data["scaffold"].values

    print("data shape:", data.shape)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print(data[TASK].value_counts())

    # Balance fold sizes while keeping scaffold groups together.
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
    # Apply SMOTE only to eligible training folds.
    def apply_smote_to_training_fold(X_train, y_train, seed=42):
        n_pos = np.sum(y_train == 1)
        n_neg = np.sum(y_train == 0)

        # Skip SMOTE when the training fold contains only one class.
        if n_pos == 0 or n_neg == 0:
            return X_train, y_train, False, None

        n_minority = min(n_pos, n_neg)

        # Skip SMOTE when the minority class has fewer than two samples.
        if n_minority < 2:
            return X_train, y_train, False, None

        # Keep k_neighbors below the minority sample count.
        k_neighbors = min(5, n_minority - 1)

        smote = SMOTE(
            sampling_strategy="auto",
            k_neighbors=k_neighbors,
            random_state=seed
        )

        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

        return X_resampled, y_resampled, True, k_neighbors

    # Evaluate each Optuna trial with 5-fold scaffold CV.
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
            "eval_metric": "logloss",
            "random_state": 42,
            "n_jobs": 4,
            "verbosity": 0,
            "use_label_encoder": False
        }

        # Calculate mean ROC-AUC across scaffold folds.
        auc_scores = []

        for train_idx, val_idx in scaffold_split_indices(scaffolds, n_splits=5, seed=42):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            fold_params = params.copy()
            # Fit median imputation on training data and apply it to validation data.
            imputer = SimpleImputer(strategy="median")
            X_train_imp = imputer.fit_transform(X_train)
            X_val_imp = imputer.transform(X_val)

            # Apply SMOTE to training data only.
            X_train_res, y_train_res, smote_applied, k_neighbors = apply_smote_to_training_fold(
                X_train_imp,
                y_train,
                seed=42
            )

            model = XGBClassifier(**fold_params)
            model.fit(X_train_res, y_train_res)

            y_prob = model.predict_proba(X_val_imp)[:, 1]
            auc = roc_auc_score(y_val, y_prob)

            auc_scores.append(auc)

        return np.mean(auc_scores)

    # Find the best hyperparameters with Optuna.
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    print("Best Optuna ROC-AUC:", study.best_value)
    # print("Best params:", study.best_params)

    # Evaluate the best hyperparameters across scaffold folds.
    best_params = study.best_params.copy()
    best_params.update({
        "eval_metric": "logloss",
        "random_state": 42,
        "n_jobs": 4,
        "verbosity": 0,
        "use_label_encoder": False
    })

    auc_scores = []
    pr_auc_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []
    mcc_scores = []
    all_confusion_matrices = []
    smote_applied_values = []
    smote_k_neighbors_values = []
    n_train_before_values = []
    n_train_after_values = []
    n_pos_before_values = []
    n_neg_before_values = []
    n_pos_after_values = []
    n_neg_after_values = []

    for fold, (train_idx, val_idx) in enumerate(
    scaffold_split_indices(scaffolds, n_splits=5, seed=42),
    start=1
    ):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        fold_best_params = best_params.copy()

        n_pos_before = np.sum(y_train == 1)
        n_neg_before = np.sum(y_train == 0)
        n_train_before = len(y_train)

        # Fit median imputation on training data and apply it to validation data.
        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        # Apply SMOTE to training data only.
        X_train_res, y_train_res, smote_applied, k_neighbors = apply_smote_to_training_fold(
            X_train_imp,
            y_train,
            seed=42
        )

        n_pos_after = np.sum(y_train_res == 1)
        n_neg_after = np.sum(y_train_res == 0)
        n_train_after = len(y_train_res)

        model = XGBClassifier(**fold_best_params)
        model.fit(X_train_res, y_train_res)

        y_prob = model.predict_proba(X_val_imp)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc = roc_auc_score(y_val, y_prob)
        pr_auc = average_precision_score(y_val, y_prob)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred)    
        mcc = matthews_corrcoef(y_val, y_pred)
        cm = confusion_matrix(y_val, y_pred)

        auc_scores.append(auc)
        pr_auc_scores.append(pr_auc)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
        mcc_scores.append(mcc)
        all_confusion_matrices.append(cm)
        smote_applied_values.append(smote_applied)
        smote_k_neighbors_values.append(k_neighbors if k_neighbors is not None else np.nan)

        n_train_before_values.append(n_train_before)
        n_train_after_values.append(n_train_after)
        n_pos_before_values.append(n_pos_before)
        n_neg_before_values.append(n_neg_before)
        n_pos_after_values.append(n_pos_after)
        n_neg_after_values.append(n_neg_after)

        print(
            f"Fold {fold}: "
            f"ROC-AUC={auc:.4f}, "
            f"PR-AUC={pr_auc:.4f}, "
            f"Precision={precision:.4f}, "
            f"Recall={recall:.4f}, "
            f"F1={f1:.4f}, "
            f"MCC={mcc:.4f}"
        )
        print(f"Confusion Matrix:")
        print(cm)

    # Sum confusion matrices across all folds.
    total_cm = np.sum(all_confusion_matrices, axis=0)

    tn = int(total_cm[0, 0])
    fp = int(total_cm[0, 1])
    fn = int(total_cm[1, 0])
    tp = int(total_cm[1, 1])

    print("Total Confusion Matrix:")
    print(total_cm)

    result = {
        "task": TASK,
        "n_samples": len(y),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
        "positive_ratio": float(np.mean(y == 1)),
        "negative_ratio": float(np.mean(y == 0)),
        "majority_minority_ratio": float(
            max(np.sum(y == 1), np.sum(y == 0)) / min(np.sum(y == 1), np.sum(y == 0))
        ),
        "smote_applied_folds": int(np.sum(smote_applied_values)),
        "smote_k_neighbors_mean": np.nanmean(smote_k_neighbors_values),
        "n_train_before_mean": np.mean(n_train_before_values),
        "n_train_after_mean": np.mean(n_train_after_values),
        "n_pos_before_mean": np.mean(n_pos_before_values),
        "n_neg_before_mean": np.mean(n_neg_before_values),
        "n_pos_after_mean": np.mean(n_pos_after_values),
        "n_neg_after_mean": np.mean(n_neg_after_values),
        "tn_total": tn,
        "fp_total": fp,
        "fn_total": fn,
        "tp_total": tp,
        "roc_auc_mean": np.mean(auc_scores),
        "roc_auc_std": np.std(auc_scores),
        "pr_auc_mean": np.mean(pr_auc_scores),
        "pr_auc_std": np.std(pr_auc_scores),
        "precision_mean": np.mean(precision_scores),
        "precision_std": np.std(precision_scores),
        "recall_mean": np.mean(recall_scores),
        "recall_std": np.std(recall_scores),
        "f1_mean": np.mean(f1_scores),
        "f1_std": np.std(f1_scores),
        "mcc_mean": np.mean(mcc_scores),
        "mcc_std": np.std(mcc_scores),
        "optuna_best_auc": study.best_value,
        "best_params": study.best_params
    }


    print(f"ROC-AUC mean: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")
    print(f"PR-AUC mean: {np.mean(pr_auc_scores):.4f} ± {np.std(pr_auc_scores):.4f}")
    print(f"Precision mean: {np.mean(precision_scores):.4f} ± {np.std(precision_scores):.4f}")
    print(f"Recall mean: {np.mean(recall_scores):.4f} ± {np.std(recall_scores):.4f}")
    print(f"F1 mean: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"MCC mean: {np.mean(mcc_scores):.4f} ± {np.std(mcc_scores):.4f}")

    return result


# Run all classification tasks and save results.

all_results = []

for task in classification_tasks:

    result = run_classification_task(task, n_trials=10)

    if result is not None:
        all_results.append(result)

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "xgboost_c_results_ecfp4_rdkit_smote.csv",
    index=False
)

print(results_df[[
    "task",
    "tn_total",
    "fp_total",
    "fn_total",
    "tp_total",
    "roc_auc_mean",
    "roc_auc_std",
    "pr_auc_mean",
    "pr_auc_std",
    "precision_mean",
    "precision_std",
    "recall_mean",
    "recall_std",
    "f1_mean",
    "f1_std",
    "mcc_mean",
    "mcc_std"
]])

