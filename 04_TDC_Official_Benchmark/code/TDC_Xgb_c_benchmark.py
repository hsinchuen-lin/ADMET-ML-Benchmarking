import json
import numpy as np
import pandas as pd
import optuna

from tdc.benchmark_group import admet_group
from tdc.metadata import admet_metrics

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors

from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score


# Configure logging and benchmark settings.

RDLogger.DisableLog("rdApp.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEEDS = [1, 2, 3, 4, 5]
N_TRIALS = 10

RADIUS = 2
N_BITS = 2048


# Generate ECFP4 fingerprints from SMILES.

def smiles_to_morgan(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        # Keep a feature row for each molecule to align predictions with test labels.
        return np.zeros(n_bits, dtype=np.float32)

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=n_bits,
        useChirality=True
    )

    arr = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)

    return arr


# Calculate RDKit descriptors and replace invalid values with NaN.

RDKIT_DESCRIPTOR_LIST = Descriptors.descList
RDKIT_DESCRIPTOR_NAMES = [
    name for name, function in RDKIT_DESCRIPTOR_LIST
]

print(
    "Number of RDKit descriptors:",
    len(RDKIT_DESCRIPTOR_NAMES)
)


def smiles_to_rdkit_descriptors(smiles):
    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        return np.full(
            len(RDKIT_DESCRIPTOR_LIST),
            np.nan,
            dtype=np.float32
        )

    descriptor_values = []

    for name, function in RDKIT_DESCRIPTOR_LIST:
        try:
            value = function(mol)
        except Exception:
            value = np.nan

        descriptor_values.append(value)

    arr = np.asarray(descriptor_values, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan

    return arr


# Reuse features for repeated SMILES across benchmarks and seeds.

feature_cache = {}


def smiles_to_combined_feature(smiles):
    smiles = str(smiles)

    if smiles not in feature_cache:
        ecfp4 = smiles_to_morgan(
            smiles,
            radius=RADIUS,
            n_bits=N_BITS
        )

        rdkit_desc = smiles_to_rdkit_descriptors(smiles)

        combined = np.concatenate(
            [ecfp4, rdkit_desc]
        ).astype(np.float32)

        feature_cache[smiles] = combined

    return feature_cache[smiles]


def build_feature_matrix(smiles_series):
    features = [
        smiles_to_combined_feature(smiles)
        for smiles in smiles_series
    ]

    return np.stack(features).astype(np.float32)


# Define classification metrics, sample weights, and probability helpers.

def normalize_metric_name(metric):
    metric_text = str(metric).lower()
    metric_text = metric_text.replace("_", "-")
    metric_text = metric_text.replace(" ", "-")

    if (
        "auprc" in metric_text
        or "pr-auc" in metric_text
        or "average-precision" in metric_text
    ):
        return "auprc"

    if (
        "auroc" in metric_text
        or "roc-auc" in metric_text
        or metric_text == "auc"
    ):
        return "auroc"

    return metric_text


def compute_sample_weight(y_train):
    n_pos = np.sum(y_train == 1)
    n_neg = np.sum(y_train == 0)
    n_total = len(y_train)

    if n_pos == 0 or n_neg == 0:
        return np.ones_like(y_train, dtype=float)

    w_pos = n_total / (2 * n_pos)
    w_neg = n_total / (2 * n_neg)

    return np.where(y_train == 1, w_pos, w_neg)


def safe_roc_auc_score(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return 0.5

    return roc_auc_score(y_true, y_prob)


def safe_average_precision_score(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return float(np.mean(y_true == 1))

    return average_precision_score(y_true, y_prob)


def score_predictions(y_true, y_prob, metric):
    if metric == "auroc":
        return safe_roc_auc_score(y_true, y_prob)

    if metric == "auprc":
        return safe_average_precision_score(y_true, y_prob)

    raise ValueError(f"Unsupported classification metric: {metric}")


def predict_positive_probability(model, X):
    positive_class_index = np.where(model.classes_ == 1)[0]

    if len(positive_class_index) == 0:
        return np.zeros(X.shape[0], dtype=float)

    y_prob = model.predict_proba(X)[:, positive_class_index[0]]

    return np.asarray(y_prob, dtype=float)


# Load the TDC ADMET classification benchmarks.

print("\nLoading TDC ADMET benchmark group...")

group = admet_group(path="data/")

print("\nAvailable ADMET benchmarks:")
print(group.dataset_names)

metric_lookup = {
    str(dataset_name).lower(): normalize_metric_name(metric)
    for dataset_name, metric in admet_metrics.items()
}

CLASSIFICATION_BENCHMARKS = [
    dataset_name
    for dataset_name in group.dataset_names
    if metric_lookup.get(str(dataset_name).lower()) in {
        "auroc",
        "auprc"
    }
]

print("\nClassification benchmarks to run:")
for dataset_name in CLASSIFICATION_BENCHMARKS:
    metric_name = metric_lookup.get(str(dataset_name).lower())
    print(f"{dataset_name}: {metric_name}")

if len(CLASSIFICATION_BENCHMARKS) == 0:
    raise ValueError(
        "No classification benchmarks were found. "
        "Check group.dataset_names and admet_metrics."
    )


all_seed_records = []
all_official_records = []


def run_classification_benchmark(benchmark_name):
    print("\n" + "#" * 80)
    print(f"Starting benchmark: {benchmark_name}")
    print("#" * 80)

    benchmark = group.get(benchmark_name)

    name = benchmark["name"]
    train_val = benchmark["train_val"]
    test = benchmark["test"]

    official_metric = metric_lookup.get(str(name).lower())

    if official_metric not in {"auroc", "auprc"}:
        raise ValueError(
            f"Unsupported classification metric for {name}: "
            f"{official_metric}"
        )

    print(
        f"Benchmark: {name}, "
        f"official metric: {official_metric}"
    )
    print("\nBenchmark name:", name)

    print("\nBenchmark keys:")
    print(benchmark.keys())

    print("\nTrain_val columns:")
    print(train_val.columns)

    print("\nTest columns:")
    print(test.columns)

    print("\nTrain_val first rows:")
    print(train_val.head())

    print("\nTest first rows:")
    print(test.head())

    print("\nTrain_val shape:", train_val.shape)
    print("Test shape:", test.shape)

    # Precompute features for the official test set shared by all seeds.

    print("\nPrecomputing official test features...")

    X_test = build_feature_matrix(test["Drug"])

    print("X_test shape:", X_test.shape)
    print("Total feature number:", X_test.shape[1])

    # Run the benchmark independently for each seed.

    predictions_list = []
    seed_records = []

    for seed in SEEDS:
        print("\n" + "=" * 70)
        print(f"Benchmark: {name}")
        print(f"Seed: {seed}")
        print("=" * 70)

        train, valid = group.get_train_valid_split(
            benchmark=name,
            split_type="default",
            seed=seed
        )

        print("Train shape:", train.shape)
        print("Valid shape:", valid.shape)
        print("Test shape:", test.shape)

        print("\nTrain columns:", train.columns.tolist())
        print("Valid columns:", valid.columns.tolist())

        # Build features for the training and validation splits.

        print("\nBuilding train and valid features...")

        X_train = build_feature_matrix(train["Drug"])
        X_valid = build_feature_matrix(valid["Drug"])

        y_train = train["Y"].to_numpy(dtype=int)
        y_valid = valid["Y"].to_numpy(dtype=int)

        print("X_train shape:", X_train.shape)
        print("X_valid shape:", X_valid.shape)

        print(
            "Train labels:",
            pd.Series(y_train).value_counts().sort_index().to_dict()
        )
        print(
            "Valid labels:",
            pd.Series(y_valid).value_counts().sort_index().to_dict()
        )

        sample_weight = compute_sample_weight(y_train)
        pos_weight = (
            float(sample_weight[y_train == 1][0])
            if np.any(y_train == 1)
            else 1.0
        )
        neg_weight = (
            float(sample_weight[y_train == 0][0])
            if np.any(y_train == 0)
            else 1.0
        )

        print(f"Sample weight positive: {pos_weight:.6f}")
        print(f"Sample weight negative: {neg_weight:.6f}")

        # Train each Optuna trial on the training split and score it on validation.

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int(
                    "n_estimators",
                    100,
                    800
                ),
                "max_depth": trial.suggest_int(
                    "max_depth",
                    3,
                    10
                ),
                "learning_rate": trial.suggest_float(
                    "learning_rate",
                    0.01,
                    0.3,
                    log=True
                ),
                "subsample": trial.suggest_float(
                    "subsample",
                    0.6,
                    1.0
                ),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree",
                    0.6,
                    1.0
                ),
                "min_child_weight": trial.suggest_int(
                    "min_child_weight",
                    1,
                    10
                ),
                "gamma": trial.suggest_float(
                    "gamma",
                    0.0,
                    5.0
                ),
                "reg_alpha": trial.suggest_float(
                    "reg_alpha",
                    1e-3,
                    10.0,
                    log=True
                ),
                "reg_lambda": trial.suggest_float(
                    "reg_lambda",
                    1e-3,
                    10.0,
                    log=True
                ),
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "random_state": seed,
                "n_jobs": 4,
                "verbosity": 0,
                "use_label_encoder": False
            }

            model = XGBClassifier(**params)

            model.fit(
                X_train,
                y_train,
                sample_weight=sample_weight
            )

            y_valid_prob = predict_positive_probability(
                model,
                X_valid
            )

            score = score_predictions(
                y_valid,
                y_valid_prob,
                official_metric
            )

            return score

        sampler = optuna.samplers.TPESampler(seed=seed)

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler
        )

        study.optimize(
            objective,
            n_trials=N_TRIALS
        )

        print(
            f"\nBest validation {official_metric.upper()}: "
            f"{study.best_value}"
        )
        print("Best parameters:", study.best_params)

        # Report validation AUROC and AUPRC with the best parameters.

        validation_params = study.best_params.copy()
        validation_params.update({
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": 4,
            "verbosity": 0,
            "use_label_encoder": False
        })

        validation_model = XGBClassifier(
            **validation_params
        )

        validation_model.fit(
            X_train,
            y_train,
            sample_weight=sample_weight
        )

        y_valid_prob = predict_positive_probability(
            validation_model,
            X_valid
        )

        valid_auroc = safe_roc_auc_score(
            y_valid,
            y_valid_prob
        )

        valid_auprc = safe_average_precision_score(
            y_valid,
            y_valid_prob
        )

        print(f"Validation AUROC: {valid_auroc:.6f}")
        print(f"Validation AUPRC: {valid_auprc:.6f}")

        # Refit with the best parameters on the combined training and validation data.

        X_train_final = np.concatenate(
            [X_train, X_valid],
            axis=0
        )

        y_train_final = np.concatenate(
            [y_train, y_valid],
            axis=0
        )

        final_sample_weight = compute_sample_weight(
            y_train_final
        )

        final_params = study.best_params.copy()
        final_params.update({
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": 4,
            "verbosity": 0,
            "use_label_encoder": False
        })

        final_model = XGBClassifier(
            **final_params
        )

        final_model.fit(
            X_train_final,
            y_train_final,
            sample_weight=final_sample_weight
        )

        # Predict positive-class probabilities on the official test set.

        y_pred_test = predict_positive_probability(
            final_model,
            X_test
        )

        y_pred_test = np.asarray(
            y_pred_test,
            dtype=float
        )

        print("Test prediction shape:", y_pred_test.shape)
        print("Expected test size:", len(test))

        if len(y_pred_test) != len(test):
            raise ValueError(
                "Prediction length does not match test size: "
                f"{len(y_pred_test)} != {len(test)}"
            )

        if not np.all(np.isfinite(y_pred_test)):
            raise ValueError(
                "Test predictions contain NaN or infinity."
            )

        predictions = {
            name: y_pred_test
        }

        predictions_list.append(predictions)

        seed_records.append({
            "benchmark": name,
            "seed": seed,
            "n_train": len(train),
            "n_valid": len(valid),
            "n_test": len(test),
            "n_train_positive": int(np.sum(y_train == 1)),
            "n_train_negative": int(np.sum(y_train == 0)),
            "n_valid_positive": int(np.sum(y_valid == 1)),
            "n_valid_negative": int(np.sum(y_valid == 0)),
            "sample_weight_pos": pos_weight,
            "sample_weight_neg": neg_weight,
            "validation_auroc": valid_auroc,
            "validation_auprc": valid_auprc,
            "optuna_metric": official_metric,
            "optuna_best_value": study.best_value,
            "best_params": json.dumps(
                study.best_params
            )
        })

    # Summarize official test scores across seeds.

    print("\n" + "=" * 70)
    print("Official TDC evaluation")
    print("=" * 70)

    results = group.evaluate_many(predictions_list)

    print("\nTDC benchmark result:")
    print(results)

    official_mean = results[name][0]
    official_std = results[name][1]

    print(
        f"\nOfficial TDC test score: "
        f"{official_mean:.6f} +/- {official_std:.6f}"
    )

    official_record = {
        "benchmark": name,
        "official_metric": official_metric,
        "official_test_mean": official_mean,
        "official_test_std": official_std
    }

    return seed_records, official_record


# Run all benchmarks and save per-seed details and official summaries.

for benchmark_name in CLASSIFICATION_BENCHMARKS:
    task_seed_records, task_official_record = (
        run_classification_benchmark(benchmark_name)
    )

    all_seed_records.extend(task_seed_records)

    all_official_records.append(task_official_record)

    pd.DataFrame(all_seed_records).to_csv(
        "tdc_all_classification_seed_details.csv",
        index=False
    )

    pd.DataFrame(all_official_records).to_csv(
        "tdc_all_classification_official_summary.csv",
        index=False
    )

print("\nSaved files:")
print("tdc_all_classification_seed_details.csv")
print("tdc_all_classification_official_summary.csv")
