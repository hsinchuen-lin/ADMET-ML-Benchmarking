import json
import numpy as np
import pandas as pd
import optuna

from tdc.benchmark_group import admet_group
from tdc.metadata import admet_metrics

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import spearmanr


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
        # Keep the row and fill its descriptors with NaN.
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


# Load the TDC ADMET benchmark group.


print("\nLoading TDC ADMET benchmark group...")

group = admet_group(path="data/")

print("\nAvailable ADMET benchmarks:")
print(group.dataset_names)

# Normalize dataset names and metrics to lowercase.
metric_lookup = {
    str(dataset_name).lower(): str(metric).lower()
    for dataset_name, metric in admet_metrics.items()
}

# Select regression benchmarks scored by MAE or Spearman correlation.
REGRESSION_BENCHMARKS = [
    dataset_name
    for dataset_name in group.dataset_names
    if (
        "mae" in metric_lookup.get(
            str(dataset_name).lower(),
            ""
        )
        or
        "spearman" in metric_lookup.get(
            str(dataset_name).lower(),
            ""
        )
    )
]

print("\nRegression benchmarks to run:")
for dataset_name in REGRESSION_BENCHMARKS:
    print(dataset_name)

if len(REGRESSION_BENCHMARKS) == 0:
    raise ValueError(
        "No regression benchmarks were found. "
        "Check group.dataset_names and admet_metrics."
    )

all_seed_records = []
all_official_records = []

def run_regression_benchmark(benchmark_name):

    print("\n" + "#" * 80)
    print(f"Starting benchmark: {benchmark_name}")
    print("#" * 80)
    benchmark = group.get(benchmark_name)

    name = benchmark["name"]
    train_val = benchmark["train_val"]
    test = benchmark["test"]

    raw_metric = metric_lookup.get(
        str(name).lower()
    )

    if raw_metric is None:
        raise ValueError(
            f"Metric not found for benchmark: {name}"
        )

    if "mae" in raw_metric:
        official_metric = "mae"

    elif "spearman" in raw_metric:
        official_metric = "spearman"

    else:
        raise ValueError(
            f"Unsupported regression metric for {name}: {raw_metric}"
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

        # Get a training and validation split from TDC for this seed.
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

        y_train_original = train["Y"].to_numpy(dtype=float)
        y_valid_original = valid["Y"].to_numpy(dtype=float)

        print("X_train shape:", X_train.shape)
        print("X_valid shape:", X_valid.shape)

        print(
            "Train target range:",
            np.min(y_train_original),
            "to",
            np.max(y_train_original)
        )

        print(
            "Valid target range:",
            np.min(y_valid_original),
            "to",
            np.max(y_valid_original)
        )

        # Use a log transform when all training and validation targets are positive.

        train_valid_y = np.concatenate(
            [y_train_original, y_valid_original]
        )

        if np.all(train_valid_y > 0):
            use_log_transform = True
            y_train_model = np.log(y_train_original)

            print("Target transform: log")
        else:
            use_log_transform = False
            y_train_model = y_train_original

            print(
                "Target transform: none "
                "(non-positive values are present)"
            )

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
                "random_state": seed,
                "n_jobs": 4,
                "verbosity": 0
            }

            model = XGBRegressor(**params)

            model.fit(
                X_train,
                y_train_model
            )

            y_valid_pred_model = model.predict(X_valid)

            if use_log_transform:
                y_valid_pred = np.exp(y_valid_pred_model)
            else:
                y_valid_pred = y_valid_pred_model

            if official_metric == "mae":
                score = mean_absolute_error(
                    y_valid_original,
                    y_valid_pred
                )

            elif official_metric == "spearman":
                score = spearmanr(
                    y_valid_original,
                    y_valid_pred
                ).correlation

                if np.isnan(score):
                    score = 0.0

            else:
                raise ValueError(
                    f"Unsupported metric: {official_metric}"
                )

            return score

        sampler = optuna.samplers.TPESampler(seed=seed)
        if official_metric == "mae":
            direction = "minimize"

        elif official_metric == "spearman":
            direction = "maximize"

        else:
            raise ValueError(
                f"Unsupported regression metric: {official_metric}"
            )
        
        study = optuna.create_study(
            direction=direction,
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

        # Report validation metrics on the original target scale.

        validation_params = study.best_params.copy()
        validation_params.update({
            "random_state": seed,
            "n_jobs": 4,
            "verbosity": 0
        })

        validation_model = XGBRegressor(
            **validation_params
        )

        validation_model.fit(
            X_train,
            y_train_model
        )

        y_valid_pred_model = validation_model.predict(
            X_valid
        )

        if use_log_transform:
            y_valid_pred = np.exp(y_valid_pred_model)
        else:
            y_valid_pred = y_valid_pred_model

        valid_mae = mean_absolute_error(
            y_valid_original,
            y_valid_pred
        )

        valid_rmse = np.sqrt(
            mean_squared_error(
                y_valid_original,
                y_valid_pred
            )
        )

        valid_spearman = spearmanr(
            y_valid_original,
            y_valid_pred
        ).correlation

        if np.isnan(valid_spearman):
            valid_spearman = 0.0

        print(f"Validation MAE: {valid_mae:.6f}")
        print(f"Validation RMSE: {valid_rmse:.6f}")
        print(f"Validation Spearman: {valid_spearman:.6f}")

        # Refit with the best parameters on the combined training and validation data.

        X_train_final = np.concatenate(
            [X_train, X_valid],
            axis=0
        )

        y_train_final_original = np.concatenate(
            [y_train_original, y_valid_original],
            axis=0
        )

        if use_log_transform:
            y_train_final_model = np.log(
                y_train_final_original
            )
        else:
            y_train_final_model = y_train_final_original

        final_params = study.best_params.copy()
        final_params.update({
            "random_state": seed,
            "n_jobs": 4,
            "verbosity": 0
        })

        final_model = XGBRegressor(
            **final_params
        )

        final_model.fit(
            X_train_final,
            y_train_final_model
        )

        # Predict official test targets on their original scale.

        y_pred_test_model = final_model.predict(X_test)

        if use_log_transform:
            y_pred_test = np.exp(y_pred_test_model)
        else:
            y_pred_test = y_pred_test_model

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

        # Collect test predictions for this seed.
        predictions = {
            name: y_pred_test
        }

        predictions_list.append(predictions)

        # Save per-seed test predictions when enabled.
        # prediction_df = pd.DataFrame({
        #     "test_index": np.arange(len(test)),
        #     "prediction": y_pred_test
        # })

        # prediction_df.to_csv(
        #     f"tdc_{name}_seed_{seed}_predictions.csv",
        #     index=False
        # )

        seed_records.append({
            "benchmark": name,
            "seed": seed,
            "n_train": len(train),
            "n_valid": len(valid),
            "n_test": len(test),
            "target_transform": (
                "log" if use_log_transform else "none"
            ),
            "validation_mae": valid_mae,
            "validation_rmse": valid_rmse,
            "validation_spearman": valid_spearman,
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
        f"{official_mean:.6f} ± {official_std:.6f}"
    )

    official_record = {
        "benchmark": name,
        "official_metric": official_metric,
        "official_test_mean": official_mean,
        "official_test_std": official_std
    }

    return seed_records, official_record

# Run all benchmarks and save per-seed details and official summaries.
for benchmark_name in REGRESSION_BENCHMARKS:

    task_seed_records, task_official_record = (
        run_regression_benchmark(benchmark_name)
    )

    all_seed_records.extend(task_seed_records)

    all_official_records.append(task_official_record)

    # Update the output CSVs after each benchmark.
    pd.DataFrame(all_seed_records).to_csv(
        "tdc_all_regression_seed_details.csv",
        index=False
    )

    pd.DataFrame(all_official_records).to_csv(
        "tdc_all_regression_official_summary.csv",
        index=False
    )

print("\nSaved files:")
print("tdc_all_regression_seed_details.csv")
print("tdc_all_regression_official_summary.csv")