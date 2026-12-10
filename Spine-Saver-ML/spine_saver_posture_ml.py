"""
Spine-Saver posture classification pipeline.

This script:
1) Downloads two source CSVs (via Kaggle API or direct URLs)
2) Loads and standardizes sensor columns
3) Merges datasets and handles missing values
4) Builds rolling-window mean/variance features
5) Trains SVM and KNN models
6) Evaluates both models with accuracy, classification report, confusion matrix

Usage examples:

# Option A: Download from Kaggle datasets (requires Kaggle API configured)
python spine_saver_posture_ml.py \
    --kaggle-dataset-1 "owner1/dataset_slug_1" \
    --kaggle-dataset-2 "owner2/dataset_slug_2"

# Option B: Download from direct CSV links
python spine_saver_posture_ml.py \
    --url-1 "https://.../wisdm.csv" \
    --url-2 "https://.../mpu6050.csv"

# Option C: Skip download and use local CSVs
python spine_saver_posture_ml.py \
    --csv-1 "data/raw/wisdm.csv" \
    --csv-2 "data/raw/mpu6050.csv"
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC


STANDARD_COLUMNS: List[str] = [
    "Accel_X",
    "Accel_Y",
    "Accel_Z",
    "Gyro_X",
    "Gyro_Y",
    "Gyro_Z",
    "Posture_Label",
]

NUMERIC_COLUMNS: List[str] = [
    "Accel_X",
    "Accel_Y",
    "Accel_Z",
    "Gyro_X",
    "Gyro_Y",
    "Gyro_Z",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train posture models for Spine-Saver")

    parser.add_argument("--csv-1", type=str, default=None, help="Path to first CSV")
    parser.add_argument("--csv-2", type=str, default=None, help="Path to second CSV")
    parser.add_argument(
        "--mpu-dir",
        type=str,
        default=None,
        help="Directory containing MPU CSV files (e.g., drinking_2.csv)",
    )
    parser.add_argument(
        "--wisdm-raw",
        type=str,
        default=None,
        help="Path to WISDM raw TXT file (WISDM_ar_v1.1_raw.txt)",
    )

    parser.add_argument("--url-1", type=str, default=None, help="Direct URL for first CSV")
    parser.add_argument("--url-2", type=str, default=None, help="Direct URL for second CSV")

    parser.add_argument(
        "--kaggle-dataset-1",
        type=str,
        default=None,
        help='Kaggle dataset slug for first source, e.g. "owner/dataset-name"',
    )
    parser.add_argument(
        "--kaggle-dataset-2",
        type=str,
        default=None,
        help='Kaggle dataset slug for second source, e.g. "owner/dataset-name"',
    )

    parser.add_argument(
        "--window-size",
        type=int,
        default=50,
        help="Rolling window size in rows/samples",
    )
    parser.add_argument(
        "--step-size",
        type=int,
        default=25,
        help="Step size between windows",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for test split",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--label-mode",
        type=str,
        default="derive_posture",
        choices=["derive_posture", "use_existing"],
        help=(
            "derive_posture: create Upright/Slouched/Asymmetric Leaning from tilt; "
            "use_existing: use source labels directly"
        ),
    )

    parser.add_argument(
        "--plot-dir",
        type=str,
        default=None,
        help="Directory where evaluation charts will be saved",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Disable chart generation",
    )

    parser.add_argument(
        "--augment-noise",
        type=float,
        default=0.0,
        help="Standard deviation multiplier for Gaussian noise augmentation (0 disables)",
    )
    parser.add_argument(
        "--augment-multiplier",
        type=int,
        default=1,
        help="How many augmented copies to create per original sample (1 = no duplication)",
    )
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=0,
        help="If >0, limit the number of rolling-window samples per class to this value (speeds up training)",
    )
    parser.add_argument(
        "--save-model-path",
        type=str,
        default=None,
        help="Path to save trained models (pickle). If omitted, models are not saved.",
    )

    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_with_kaggle(dataset_slug: str, output_dir: Path) -> List[Path]:
    """Download and unzip files from a Kaggle dataset using Kaggle CLI."""
    ensure_dir(output_dir)

    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(output_dir),
        "--unzip",
        "-q",
    ]
    subprocess.run(cmd, check=True)

    csv_files = sorted(output_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found after downloading Kaggle dataset: {dataset_slug}"
        )
    return csv_files


def download_from_url(url: str, output_path: Path) -> Path:
    """Download a CSV file from a direct URL."""
    ensure_dir(output_path.parent)
    # pandas handles HTTP(S) sources directly and writes to local file.
    df = pd.read_csv(url)
    df.to_csv(output_path, index=False)
    return output_path


def normalize_col_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower())
    return cleaned.strip("_")


def build_alias_map(df_columns: Iterable[str]) -> Dict[str, str]:
    normalized = {normalize_col_name(c): c for c in df_columns}

    # Candidate aliases seen in common IMU datasets.
    alias_candidates: Dict[str, Sequence[str]] = {
        "Accel_X": [
            "accel_x",
            "acc_x",
            "x_accel",
            "x_acceleration",
            "acceleration_x",
            "linear_acceleration_x",
            "ax",
            "x",
        ],
        "Accel_Y": [
            "accel_y",
            "acc_y",
            "y_accel",
            "y_acceleration",
            "acceleration_y",
            "linear_acceleration_y",
            "ay",
            "y",
        ],
        "Accel_Z": [
            "accel_z",
            "acc_z",
            "z_accel",
            "z_acceleration",
            "acceleration_z",
            "linear_acceleration_z",
            "az",
            "z",
        ],
        "Gyro_X": [
            "gyro_x",
            "gyroscope_x",
            "angular_velocity_x",
            "gx",
            "x_gyro",
        ],
        "Gyro_Y": [
            "gyro_y",
            "gyroscope_y",
            "angular_velocity_y",
            "gy",
            "y_gyro",
        ],
        "Gyro_Z": [
            "gyro_z",
            "gyroscope_z",
            "angular_velocity_z",
            "gz",
            "z_gyro",
        ],
        "Posture_Label": [
            "posture_label",
            "posture",
            "label",
            "activity",
            "class",
            "target",
            "state",
        ],
    }

    mapped: Dict[str, str] = {}
    for standard_col, candidates in alias_candidates.items():
        for cand in candidates:
            if cand in normalized:
                mapped[standard_col] = normalized[cand]
                break

    return mapped


def standardize_columns(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """
    Standardize input dataframe to the required schema.

    Missing gyro columns are created and filled later during missing-value handling.
    A posture label column is mandatory for supervised training.
    """
    mapped = build_alias_map(df.columns)

    output = pd.DataFrame()

    for col in NUMERIC_COLUMNS:
        src = mapped.get(col)
        if src is None:
            output[col] = np.nan
        else:
            output[col] = pd.to_numeric(df[src], errors="coerce")

    label_src = mapped.get("Posture_Label")
    if label_src is None:
        raise ValueError(
            f"{source_name}: Could not find a label column. "
            "Expected one of posture/label/activity/class/target/state."
        )

    output["Posture_Label"] = (
        df[label_src].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
    )

    # Keep provenance so we can optionally group/split by source later.
    output["source"] = source_name

    # Return full frame (includes provenance `source`) to allow later grouping/splitting.
    return output


def load_mpu_directory(mpu_dir: Path) -> pd.DataFrame:
    """Load all MPU CSV files from a directory and standardize to accel-only schema."""
    csv_files = sorted(mpu_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in MPU directory: {mpu_dir}")

    parts: List[pd.DataFrame] = []
    for csv_path in csv_files:
        raw = pd.read_csv(csv_path)
        src_cols = [normalize_col_name(c) for c in raw.columns]

        # Dataset has X,Y,Z. Keep fallback aliases for robustness.
        col_map = {}
        if "x" in src_cols:
            col_map["Accel_X"] = raw.columns[src_cols.index("x")]
        if "y" in src_cols:
            col_map["Accel_Y"] = raw.columns[src_cols.index("y")]
        if "z" in src_cols:
            col_map["Accel_Z"] = raw.columns[src_cols.index("z")]

        out = pd.DataFrame()
        out["Accel_X"] = pd.to_numeric(raw.get(col_map.get("Accel_X")), errors="coerce")
        out["Accel_Y"] = pd.to_numeric(raw.get(col_map.get("Accel_Y")), errors="coerce")
        out["Accel_Z"] = pd.to_numeric(raw.get(col_map.get("Accel_Z")), errors="coerce")
        out["Gyro_X"] = np.nan
        out["Gyro_Y"] = np.nan
        out["Gyro_Z"] = np.nan
        # Keep source activity for optional use_existing mode.
        out["Posture_Label"] = csv_path.stem
        out["source"] = csv_path.name
        parts.append(out)

    return pd.concat(parts, axis=0, ignore_index=True)


def load_wisdm_raw_file(wisdm_raw_path: Path) -> pd.DataFrame:
    """Load WISDM raw TXT and standardize schema."""
    if not wisdm_raw_path.exists():
        raise FileNotFoundError(f"WISDM raw file not found: {wisdm_raw_path}")

    names = ["user", "activity", "timestamp", "Accel_X", "Accel_Y", "Accel_Z"]
    raw = pd.read_csv(
        wisdm_raw_path,
        header=None,
        names=names,
        delimiter=",",
        engine="python",
        on_bad_lines="skip",
    )

    # WISDM raw frequently stores the last column with a trailing semicolon.
    raw["Accel_Z"] = raw["Accel_Z"].astype(str).str.replace(";", "", regex=False)

    out = pd.DataFrame()
    out["Accel_X"] = pd.to_numeric(raw["Accel_X"], errors="coerce")
    out["Accel_Y"] = pd.to_numeric(raw["Accel_Y"], errors="coerce")
    out["Accel_Z"] = pd.to_numeric(raw["Accel_Z"], errors="coerce")
    out["Gyro_X"] = np.nan
    out["Gyro_Y"] = np.nan
    out["Gyro_Z"] = np.nan
    out["Posture_Label"] = raw["activity"].astype(str).str.strip()
    out["source"] = wisdm_raw_path.name

    # Return full frame (includes `source`) to allow provenance-aware splitting.
    return out


def derive_posture_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert generic motion data into posture-like labels using tilt angles.

    Note: Kaggle datasets used here are mostly activity-labeled, not posture-labeled.
    This creates pseudo-labels for a posture-classification prototype.
    """
    out = df.copy()

    ax = out["Accel_X"].astype(float)
    ay = out["Accel_Y"].astype(float)
    az = out["Accel_Z"].astype(float)
    eps = 1e-8

    roll = np.degrees(np.arctan2(ay, np.sqrt(ax * ax + az * az + eps)))
    pitch = np.degrees(np.arctan2(ax, np.sqrt(ay * ay + az * az + eps)))

    labels = np.full(len(out), "Upright", dtype=object)
    labels[pitch > 20.0] = "Slouched"
    labels[np.abs(roll) > 15.0] = "Asymmetric Leaning"
    out["Posture_Label"] = labels

    return out


def load_and_merge(
    csv_paths: Sequence[Path],
    mpu_dir: Path | None = None,
    wisdm_raw: Path | None = None,
    label_mode: str = "derive_posture",
) -> pd.DataFrame:
    standardized_frames: List[pd.DataFrame] = []

    for path in csv_paths:
        df = pd.read_csv(path)
        standardized = standardize_columns(df, source_name=path.name)
        standardized_frames.append(standardized)

    if mpu_dir is not None:
        standardized_frames.append(load_mpu_directory(mpu_dir))

    if wisdm_raw is not None:
        standardized_frames.append(load_wisdm_raw_file(wisdm_raw))

    if not standardized_frames:
        raise ValueError("No input data sources were provided.")

    merged = pd.concat(standardized_frames, axis=0, ignore_index=True)

    # Handle missing values robustly:
    # 1) Numeric columns -> median imputation
    # 2) Missing labels -> dropped (cannot train supervised model without target)
    for col in NUMERIC_COLUMNS:
        if merged[col].isna().all():
            # If a sensor axis is missing in all rows (common for accel-only datasets),
            # fill with zero to preserve fixed model input size.
            merged[col] = 0.0
        else:
            merged[col] = merged[col].fillna(merged[col].median())

    merged = merged.dropna(subset=["Posture_Label"]).reset_index(drop=True)

    if label_mode == "derive_posture":
        merged = derive_posture_labels(merged)

    return merged


def build_rolling_features(
    df: pd.DataFrame, window_size: int = 50, step_size: int = 25
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Convert row-level IMU data to window-level statistical features.

    For each rolling window we extract mean + variance from each sensor axis.
    Windows are generated per class label to avoid mixing classes in one window.
    """
    feature_rows: List[Dict[str, float]] = []
    labels: List[str] = []

    if window_size <= 1:
        raise ValueError("window_size must be > 1")
    if step_size <= 0:
        raise ValueError("step_size must be > 0")

    for label, group in df.groupby("Posture_Label", sort=False):
        sensor = group[NUMERIC_COLUMNS].reset_index(drop=True)
        n = len(sensor)

        if n < window_size:
            continue

        for start in range(0, n - window_size + 1, step_size):
            window = sensor.iloc[start : start + window_size]
            feats: Dict[str, float] = {}
            for axis in NUMERIC_COLUMNS:
                feats[f"{axis}_mean"] = float(window[axis].mean())
                feats[f"{axis}_var"] = float(window[axis].var(ddof=0))
            feature_rows.append(feats)
            labels.append(label)

    if not feature_rows:
        raise ValueError(
            "No rolling windows were created. "
            "Check dataset size, labels, or reduce window_size."
        )

    X = pd.DataFrame(feature_rows)
    y = pd.Series(labels, name="Posture_Label")
    return X, y


def augment_with_noise(
    df: pd.DataFrame, noise_std: float = 0.02, multiplier: int = 1, random_state: int | None = 42
) -> pd.DataFrame:
    """
    Create augmented copies of the dataframe by adding Gaussian noise to numeric columns.

    - `noise_std` is multiplied by the column's standard deviation to scale noise per-axis.
    - `multiplier` controls how many total copies (including original) are returned.
    """
    if multiplier <= 1 or noise_std <= 0.0:
        return df.copy()

    rng = np.random.RandomState(random_state)
    parts: List[pd.DataFrame] = [df.copy()]

    for _ in range(multiplier - 1):
        noisy = df.copy()
        for col in NUMERIC_COLUMNS:
            col_sd = float(df[col].std()) if not df[col].isna().all() else 0.0
            scale = col_sd if col_sd > 0 else 1.0
            noise = rng.normal(0.0, noise_std * scale, size=len(df))
            noisy[col] = noisy[col].values + noise
        parts.append(noisy)

    return pd.concat(parts, axis=0, ignore_index=True)


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {
        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=7, weights="distance")),
            ]
        ),
    }

    for _, model in models.items():
        model.fit(X_train, y_train)

    return models


def safe_filename(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def plot_class_distribution(df: pd.DataFrame, output_path: Path) -> None:
    counts = df["Posture_Label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values, color="#2a9d8f")
    ax.set_title("Class Distribution")
    ax.set_xlabel("Posture Label")
    ax.set_ylabel("Samples")
    ax.tick_params(axis="x", rotation=20)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height)}",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            fontsize=9,
            xytext=(0, 3),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: pd.DataFrame, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)))
    ax.set_yticks(range(len(cm.index)))
    ax.set_xticklabels(cm.columns, rotation=25, ha="right")
    ax.set_yticklabels(cm.index)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm.iat[i, j]}", ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_multiclass_roc(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_labels: Sequence[str],
    title: str,
    output_path: Path,
) -> None:
    y_score = model.predict_proba(X_test)
    y_test_bin = label_binarize(y_test, classes=list(class_labels))

    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, label in enumerate(class_labels):
        fpr, tpr, _ = roc_curve(y_test_bin[:, idx], y_score[:, idx])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC = {roc_auc:.4f})")

    micro_fpr, micro_tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
    micro_auc = auc(micro_fpr, micro_tpr)
    ax.plot(
        micro_fpr,
        micro_tpr,
        color="#111111",
        linestyle="--",
        linewidth=2,
        label=f"micro-average (AUC = {micro_auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_combined_roc_curves(
    models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_labels: Sequence[str],
    output_path: Path,
) -> None:
    y_test_bin = label_binarize(y_test, classes=list(class_labels))
    colors = {"SVM": "#1f77b4", "KNN": "#ff7f0e"}
    linestyles = {"SVM": "-", "KNN": "--"}

    fig, ax = plt.subplots(figsize=(10, 8))

    for model_name, model in models.items():
        y_score = model.predict_proba(X_test)
        micro_fpr, micro_tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        micro_auc = auc(micro_fpr, micro_tpr)
        ax.plot(
            micro_fpr,
            micro_tpr,
            color=colors.get(model_name, "#2ca02c"),
            linestyle=linestyles.get(model_name, "-"),
            linewidth=2.5,
            label=f"{model_name} (AUC = {micro_auc:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Combined ROC Curves: SVM vs KNN", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: List[Dict[str, float]], output_path: Path) -> None:
    names = [item["model"] for item in results]
    accuracies = [item["accuracy"] for item in results]
    macro_f1s = [item["macro_f1"] for item in results]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#457b9d")
    ax.bar(x + width / 2, macro_f1s, width, label="Macro F1", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_correlation(X: pd.DataFrame, output_path: Path) -> None:
    corr_matrix = X.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Dict[str, float], pd.DataFrame]:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=4, output_dict=True)

    print("\n" + "=" * 72)
    print(f"{name} RESULTS")
    print("=" * 72)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    labels_sorted = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    cm_df = pd.DataFrame(cm, index=labels_sorted, columns=labels_sorted)

    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm_df)

    return (
        {
            "model": name,
            "accuracy": float(accuracy),
            "macro_f1": float(report["macro avg"]["f1-score"]),
        },
        cm_df,
    )


def resolve_input_csvs(args: argparse.Namespace, raw_dir: Path) -> Tuple[Path | None, Path | None]:
    """
    Resolve two CSV files either from local paths, Kaggle, or direct URLs.

    Priority:
    1) --csv-1/--csv-2
    2) --url-1/--url-2
    3) --kaggle-dataset-1/--kaggle-dataset-2
    """
    if args.csv_1 and args.csv_2:
        p1, p2 = Path(args.csv_1), Path(args.csv_2)
        if not p1.exists() or not p2.exists():
            raise FileNotFoundError("One or both local CSV paths do not exist.")
        return p1, p2

    if args.mpu_dir and args.wisdm_raw:
        mpu_dir = Path(args.mpu_dir)
        wisdm_raw = Path(args.wisdm_raw)
        if not mpu_dir.exists() or not wisdm_raw.exists():
            raise FileNotFoundError("MPU directory or WISDM raw file does not exist.")
        return None, None

    if args.url_1 and args.url_2:
        p1 = download_from_url(args.url_1, raw_dir / "source_1.csv")
        p2 = download_from_url(args.url_2, raw_dir / "source_2.csv")
        return p1, p2

    if args.kaggle_dataset_1 and args.kaggle_dataset_2:
        d1 = raw_dir / "kaggle_source_1"
        d2 = raw_dir / "kaggle_source_2"

        csvs1 = download_with_kaggle(args.kaggle_dataset_1, d1)
        csvs2 = download_with_kaggle(args.kaggle_dataset_2, d2)

        # Pick first CSV from each downloaded dataset by default.
        return csvs1[0], csvs2[0]

    raise ValueError(
        "Please provide one input mode: "
        "(--csv-1 and --csv-2) OR (--url-1 and --url-2) "
        "OR (--kaggle-dataset-1 and --kaggle-dataset-2)."
    )


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parent
    data_raw = project_root / "data" / "raw"
    ensure_dir(data_raw)

    plot_dir = (
        Path(args.plot_dir)
        if args.plot_dir
        else project_root / "data" / "processed" / "plots"
    )
    if not args.skip_plots:
        ensure_dir(plot_dir)

    csv_1, csv_2 = resolve_input_csvs(args, data_raw)
    if csv_1 is not None and csv_2 is not None:
        print(f"Using CSV 1: {csv_1}")
        print(f"Using CSV 2: {csv_2}")

    mpu_dir = Path(args.mpu_dir) if args.mpu_dir else None
    wisdm_raw = Path(args.wisdm_raw) if args.wisdm_raw else None
    if mpu_dir:
        print(f"Using MPU directory: {mpu_dir}")
    if wisdm_raw:
        print(f"Using WISDM raw file: {wisdm_raw}")

    csv_inputs: List[Path] = []
    if csv_1 is not None and csv_2 is not None:
        csv_inputs = [csv_1, csv_2]

    merged_df = load_and_merge(
        csv_inputs,
        mpu_dir=mpu_dir,
        wisdm_raw=wisdm_raw,
        label_mode=args.label_mode,
    )
    print(f"Merged dataset shape: {merged_df.shape}")
    print(f"Class distribution:\n{merged_df['Posture_Label'].value_counts()}\n")

    # Optional data augmentation: Gaussian noise applied per-axis.
    if getattr(args, "augment_noise", 0.0) and getattr(args, "augment_multiplier", 1) >= 1:
        print(
            f"Applying Gaussian noise augmentation: std_multiplier={args.augment_noise}, copies={args.augment_multiplier}"
        )
        merged_df = augment_with_noise(
            merged_df,
            noise_std=float(args.augment_noise),
            multiplier=int(args.augment_multiplier),
            random_state=args.random_state,
        )
        print(f"Dataset shape after augmentation: {merged_df.shape}")
        if not args.skip_plots:
            plot_class_distribution(merged_df, plot_dir / "class_distribution_augmented.png")

    if not args.skip_plots:
        plot_class_distribution(merged_df, plot_dir / "class_distribution.png")

    X, y = build_rolling_features(
        merged_df,
        window_size=args.window_size,
        step_size=args.step_size,
    )
    print(f"Feature matrix shape after rolling windows: {X.shape}")

    if not args.skip_plots:
        plot_feature_correlation(X, plot_dir / "feature_correlation.png")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    # Optionally cap samples per class to speed up training and reduce overfitting risk.
    max_per_class = int(getattr(args, "max_samples_per_class", 0))
    if max_per_class > 0:
        print(f"Capping samples per class to {max_per_class} (post-split on training set)")
        train_df = X_train.copy()
        train_df["Posture_Label"] = y_train.values
        parts: List[pd.DataFrame] = []
        for label, grp in train_df.groupby("Posture_Label"):
            if len(grp) > max_per_class:
                parts.append(grp.sample(n=max_per_class, random_state=args.random_state))
            else:
                parts.append(grp)

        capped = pd.concat(parts, axis=0).reset_index(drop=True)
        y_train = capped["Posture_Label"].copy()
        X_train = capped.drop(columns=["Posture_Label"]).reset_index(drop=True)
        print(f"Training set shape after capping: {X_train.shape}")

    models = train_models(X_train, y_train)

    evaluation_results: List[Dict[str, float]] = []

    for model_name, model in models.items():
        metrics, cm_df = evaluate_model(model_name, model, X_test, y_test)
        evaluation_results.append(metrics)

        if not args.skip_plots:
            base = safe_filename(model_name)
            plot_confusion_matrix(
                cm_df,
                f"{model_name} Confusion Matrix",
                plot_dir / f"{base}_confusion_matrix.png",
            )

    if not args.skip_plots and evaluation_results:
        class_labels = sorted(y_test.unique())
        plot_combined_roc_curves(models, X_test, y_test, class_labels, plot_dir / "combined_roc_curves.png")
        plot_model_comparison(evaluation_results, plot_dir / "model_comparison.png")
        print(f"\nSaved charts to: {plot_dir}")

    # Optionally save trained models for quick startup in realtime monitoring
    if args.save_model_path:
        save_path = Path(args.save_model_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "models": models,
            "accuracies": {m["model"]: m["accuracy"] for m in evaluation_results},
            "saved_at": pd.Timestamp.now().isoformat(),
        }
        with open(save_path, "wb") as f:
            import pickle

            pickle.dump(payload, f)
        print(f"Saved trained models to: {save_path}")


if __name__ == "__main__":
    main()
