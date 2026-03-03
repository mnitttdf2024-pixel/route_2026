import argparse
import copy
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import seaborn as sns
except ModuleNotFoundError:
    sns = None
import torch
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader

from run_pandora_ciciot2023 import (
    EpisodicDataset,
    SotaIDS_Probabilistic,
    StandardDataset,
    evaluate_known_attacks,
    evaluate_zero_shot_performance,
    fine_tune_for_adaptation,
    plot_auc_roc_curve,
    run_epoch,
    seed_worker,
    set_global_seed,
    split_features,
)

import matplotlib.pyplot as plt


NORMAL_LABELS = {"0", "0.0", "benign", "normal", "none"}
ATTACK_LABELS = {"1", "1.0", "attack", "anomaly", "malicious"}
ROUTE_LABEL_COLUMN = "RouteLabel"


def normalize_column_name(name):
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    return normalized.strip("_")


def sanitize_for_filename(value):
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(value).strip()).strip("_").lower()


def prettify_route_label(value):
    cleaned = normalize_column_name(value)
    label_map = {
        "benign": "Benign",
        "normal": "Benign",
        "blackhole": "Blackhole",
        "dodag": "Dodag",
        "rank": "Rank",
        "flood": "Flooding",
        "flooding": "Flooding",
        "version": "Version",
        "vn": "VN",
        "dr": "DR",
        "hf": "HF",
        "ir": "IR",
        "single_attacker": "SingleAttacker",
        "dual_attackers": "DualAttackers",
    }
    return label_map.get(cleaned, cleaned.title().replace("_", ""))


def detect_route_family(path):
    path_str = str(path)
    if "ROUT-4-2023-Dataset" in path_str:
        return "rout4"
    if "DA_-IoT_-Routing" in path_str:
        return "da"
    if "UOS_IOTSH_2024 Dataset" in path_str:
        return "uos"
    if "IRAD" in path_str:
        return "irad"
    return "unknown"


def infer_attack_label_from_path(path):
    stem = normalize_column_name(path.stem)
    full_path = normalize_column_name(str(path))
    token_source = f"{stem}_{full_path}"
    tokens = [token for token in token_source.split("_") if token]

    if "blackhole" in token_source or any(token.startswith("bh") for token in tokens):
        return "Blackhole"
    if "dodag" in token_source:
        return "Dodag"
    if "flood" in token_source:
        return "Flooding"
    if "rank" in token_source:
        return "Rank"
    if "version" in token_source:
        return "Version"
    if "hello_flood" in token_source or any(token.startswith("hf") for token in tokens):
        return "HF"
    if "decreased_rank" in token_source or any(token.startswith("dr") for token in tokens):
        return "DR"
    if "version_number" in token_source or any(token.startswith("vn") for token in tokens):
        return "VN"
    if "identity" in token_source or any(token == "ir" or token.startswith("ir1") for token in tokens):
        return "IR"
    if "single_attacker" in token_source or "singleattacker" in token_source:
        return "SingleAttacker"
    if "dual_attackers" in token_source or "dualattackers" in token_source:
        return "DualAttackers"

    return prettify_route_label(path.parent.name or path.stem)


def read_route_csv(path):
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        header_line = handle.readline()

    separator = ";" if header_line.count(";") > header_line.count(",") else ","
    df = pd.read_csv(path, sep=separator)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    df.columns = [normalize_column_name(column) for column in df.columns]
    return df


def build_route_labels(df, path):
    attack_label = infer_attack_label_from_path(path)
    normalized_path = normalize_column_name(str(path))

    if "category" in df.columns:
        category_values = df["category"].fillna("").astype(str).str.strip()
        return category_values.apply(
            lambda value: "Benign"
            if value.lower() in NORMAL_LABELS
            else prettify_route_label(value)
        )

    if "label" in df.columns:
        label_values = df["label"].fillna("").astype(str).str.strip()

        def normalize_value(value):
            lower_value = value.lower()
            if lower_value in NORMAL_LABELS:
                return "Benign"
            if lower_value in ATTACK_LABELS:
                return attack_label
            return prettify_route_label(value)

        return label_values.apply(normalize_value)

    if "normal_traffic" in normalized_path or "benign" in normalized_path:
        return pd.Series(["Benign"] * len(df), index=df.index)

    return pd.Series([attack_label] * len(df), index=df.index)


def standardize_route_frame(df, path):
    if df.empty:
        return None

    df = df.copy()
    df[ROUTE_LABEL_COLUMN] = build_route_labels(df, path)
    df["route_family"] = detect_route_family(path)
    df["route_source_file"] = str(path)
    return df


def encode_feature_columns(df, feature_columns):
    encoded_df = df.copy()

    for column in feature_columns:
        series = encoded_df[column]
        if pd.api.types.is_numeric_dtype(series):
            encoded_df[column] = pd.to_numeric(series, errors="coerce").fillna(0)
            continue

        as_string = series.fillna("").astype(str).str.strip()
        numeric_candidate = pd.to_numeric(as_string, errors="coerce")
        if numeric_candidate.notna().mean() >= 0.95:
            encoded_df[column] = numeric_candidate.fillna(0)
        else:
            encoded_df[column] = pd.factorize(as_string, sort=True)[0]

    encoded_df[feature_columns] = encoded_df[feature_columns].replace([np.inf, -np.inf], 0).fillna(0)
    return encoded_df


def load_and_prepare_route_dataset(route_root, dataset_family="all", max_files=None, max_rows_per_file=None, quantile_n=1000):
    route_root = Path(route_root)
    all_csv_files = sorted(
        path for path in route_root.rglob("*.csv")
        if not path.name.startswith("._") and ".ipynb_checkpoints" not in str(path)
    )
    candidate_files = [path for path in all_csv_files if dataset_family == "all" or detect_route_family(path) == dataset_family]
    print(f"Discovered {len(candidate_files)} route CSV files for dataset_family='{dataset_family}'.")

    frames = []
    skipped_files = []
    loaded_files = []

    for index, csv_file in enumerate(candidate_files, start=1):
        detected_family = detect_route_family(csv_file)
        print(f"[RouteLoader] ({index}/{len(candidate_files)}) Reading {csv_file} [family={detected_family}]")

        try:
            frame = read_route_csv(csv_file)
        except (pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
            skipped_files.append((str(csv_file), str(exc)))
            print(f"[RouteLoader] Skipped {csv_file}: {exc}")
            continue

        if frame.empty:
            skipped_files.append((str(csv_file), "empty dataframe"))
            print(f"[RouteLoader] Skipped {csv_file}: empty dataframe")
            continue

        if max_rows_per_file and len(frame) > max_rows_per_file:
            frame = frame.sample(n=max_rows_per_file, random_state=42)

        standardized = standardize_route_frame(frame, csv_file)
        if standardized is None or standardized.empty:
            skipped_files.append((str(csv_file), "no usable rows"))
            print(f"[RouteLoader] Skipped {csv_file}: no usable rows after standardization")
            continue

        frames.append(standardized)
        loaded_files.append(str(csv_file))
        print(f"[RouteLoader] Loaded {len(standardized)} rows with labels: {sorted(standardized[ROUTE_LABEL_COLUMN].astype(str).unique().tolist())[:8]}")

        if max_files and len(loaded_files) >= max_files:
            break

    if not frames:
        return pd.DataFrame(), [], loaded_files, skipped_files

    combined_df = pd.concat(frames, ignore_index=True, sort=False)
    combined_df = combined_df.dropna(subset=[ROUTE_LABEL_COLUMN])
    combined_df[ROUTE_LABEL_COLUMN] = combined_df[ROUTE_LABEL_COLUMN].astype(str).str.strip()
    combined_df = combined_df[combined_df[ROUTE_LABEL_COLUMN] != ""]

    excluded_columns = {
        ROUTE_LABEL_COLUMN,
        "label",
        "category",
        "route_family",
        "route_source_file",
    }
    feature_columns = [column for column in combined_df.columns if column not in excluded_columns]

    combined_df = encode_feature_columns(combined_df, feature_columns)

    if feature_columns:
        n_quantiles = max(1, min(quantile_n, len(combined_df)))
        scaler = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            random_state=42,
        )
        combined_df[feature_columns] = scaler.fit_transform(combined_df[feature_columns])

    combined_df = combined_df[feature_columns + [ROUTE_LABEL_COLUMN]].copy()
    return combined_df, feature_columns, loaded_files, skipped_files


def maybe_export_prepared_dataset(df, output_path):
    if not output_path:
        return
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Prepared route dataset exported to {output}")


def plot_feature_importance(feature_df, title, save_path):
    plt.figure(figsize=(12, 8))
    top_features = feature_df.head(15).sort_values("importance", ascending=True)
    if sns is not None:
        sns.barplot(x="importance", y="feature", data=top_features)
    else:
        plt.barh(top_features["feature"], top_features["importance"])
    plt.title(title)
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Feature importance plot saved to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run PANDORA on routing attack datasets.")
    parser.add_argument("--dataset_root", type=str, default="data/route_datasets", help="Root folder containing route CSV datasets.")
    parser.add_argument("--dataset_family", type=str, default="all", choices=["all", "rout4", "irad", "da", "uos"], help="Subset of route datasets to load.")
    parser.add_argument("--unseen_class", type=str, default="", help="Optional attack class to hide instead of random selection.")
    parser.add_argument("--max_files", type=int, default=0, help="Optional cap on the number of CSV files to load.")
    parser.add_argument("--max_rows_per_file", type=int, default=0, help="Optional cap on sampled rows per CSV.")
    parser.add_argument("--prepared_dataset_out", type=str, default="", help="Optional path to export the normalized route dataset CSV.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--train_episodes", type=int, default=500)
    parser.add_argument("--val_episodes", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--eval_batch_size", type=int, default=256)
    parser.add_argument("--save_dir", type=str, default="results/pandora_route", help="Directory to save models and artifacts.")
    parser.add_argument("--quantile_n", type=int, default=1000, help="n_quantiles for QuantileTransformer.")
    parser.add_argument("--min_samples_per_class", type=int, default=10, help="Drop classes that have fewer rows than this threshold.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--num_blocks", type=int, default=1)
    parser.add_argument("--num_experts", type=int, default=2)
    parser.add_argument("--dropout_rate", type=float, default=0.5)
    parser.add_argument("--n_heads", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--triplet_loss_weight", type=float, default=0.75)
    args = parser.parse_args()

    set_global_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    max_files = args.max_files or None
    max_rows_per_file = args.max_rows_per_file or None

    final_df, all_features, loaded_files, skipped_files = load_and_prepare_route_dataset(
        route_root=args.dataset_root,
        dataset_family=args.dataset_family,
        max_files=max_files,
        max_rows_per_file=max_rows_per_file,
        quantile_n=args.quantile_n,
    )

    if final_df.empty:
        print("No route dataset rows were loaded. Exiting.")
        if skipped_files:
            print("Skipped files:")
            for file_name, reason in skipped_files:
                print(f"  - {file_name}: {reason}")
        return

    print(f"Loaded {len(loaded_files)} route CSV files.")
    if skipped_files:
        print(f"Skipped {len(skipped_files)} files that could not be parsed cleanly.")

    maybe_export_prepared_dataset(final_df, args.prepared_dataset_out)

    feature_groups = split_features(all_features)
    if not feature_groups:
        print("Feature split failed. Exiting.")
        return

    print("\nRaw class distribution before filtering:")
    print(final_df[ROUTE_LABEL_COLUMN].value_counts())

    class_counts = final_df[ROUTE_LABEL_COLUMN].value_counts()
    classes_to_keep = class_counts[class_counts >= args.min_samples_per_class].index
    original_rows = len(final_df)
    final_df = final_df[final_df[ROUTE_LABEL_COLUMN].isin(classes_to_keep)].copy()
    print(f"\nRemoved {original_rows - len(final_df)} rows from rare classes (< {args.min_samples_per_class} samples).")

    if final_df.empty:
        print("No route samples remain after class filtering. Exiting.")
        return

    print("\nFinal class distribution:")
    print(final_df[ROUTE_LABEL_COLUMN].value_counts())

    attack_labels = [label for label in final_df[ROUTE_LABEL_COLUMN].unique() if label != "Benign"]
    if not attack_labels:
        print("No attack classes were found after preprocessing. Exiting.")
        return

    unseen_class_label = args.unseen_class if args.unseen_class else random.choice(attack_labels)
    if unseen_class_label not in set(final_df[ROUTE_LABEL_COLUMN].unique()):
        print(f"Requested unseen class '{unseen_class_label}' is not present after preprocessing. Exiting.")
        return
    if unseen_class_label == "Benign":
        print("The unseen class cannot be 'Benign'. Exiting.")
        return

    print(f"\n==================== Running route experiment hiding '{unseen_class_label}' ====================")

    seen_df = final_df[final_df[ROUTE_LABEL_COLUMN] != unseen_class_label].copy()
    unseen_df = final_df[final_df[ROUTE_LABEL_COLUMN] == unseen_class_label].copy()

    if seen_df.empty:
        print("No seen classes remain after removing the unseen class. Exiting.")
        return

    try:
        train_val_df, test_df = train_test_split(
            seen_df,
            test_size=0.2,
            stratify=seen_df[ROUTE_LABEL_COLUMN],
            random_state=args.seed,
        )
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=0.2,
            stratify=train_val_df[ROUTE_LABEL_COLUMN],
            random_state=args.seed,
        )
    except ValueError as exc:
        print(f"Stratified split failed: {exc}. Falling back to unstratified splits.")
        train_val_df, test_df = train_test_split(seen_df, test_size=0.2, random_state=args.seed)
        train_df, val_df = train_test_split(train_val_df, test_size=0.2, random_state=args.seed)

    train_dataset = EpisodicDataset(train_df, feature_groups, ROUTE_LABEL_COLUMN)
    val_dataset = EpisodicDataset(val_df, feature_groups, ROUTE_LABEL_COLUMN)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True, worker_init_fn=seed_worker)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Starting route training on device: {device} ---")

    hyperparams = {
        "d_model": args.d_model,
        "num_blocks": args.num_blocks,
        "num_experts": args.num_experts,
        "dropout_rate": args.dropout_rate,
        "n_heads": args.n_heads,
        "LR": args.lr,
        "triplet_loss_weight": args.triplet_loss_weight,
    }
    print(f"Using hyperparameters: {hyperparams}")

    model = SotaIDS_Probabilistic(
        num_temporal_features=len(feature_groups["temporal"]),
        num_volumetric_features=len(feature_groups["volumetric"]),
        d_model=hyperparams["d_model"],
        num_blocks=hyperparams["num_blocks"],
        num_experts=hyperparams["num_experts"],
        dropout_rate=hyperparams["dropout_rate"],
        n_heads=hyperparams["n_heads"],
        triplet_loss_weight=hyperparams["triplet_loss_weight"],
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=hyperparams["LR"])
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0

    safe_unseen_class = sanitize_for_filename(unseen_class_label)
    model_save_path = os.path.join(args.save_dir, f"best_model_route_hiding_{safe_unseen_class}.pth")
    history_save_path = os.path.join(args.save_dir, f"training_history_route_hiding_{safe_unseen_class}.csv")
    plot_save_path = os.path.join(args.save_dir, f"training_plots_route_hiding_{safe_unseen_class}.png")

    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            optimizer,
            is_training=True,
            episodes_per_epoch=args.train_episodes,
            device=device,
        )
        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            None,
            is_training=False,
            episodes_per_epoch=args.val_episodes,
            device=device,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        epoch_duration = time.time() - epoch_start_time
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f} | "
            f"Time: {epoch_duration:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
            print(f"  -> Validation loss improved. Checkpoint saved to {model_save_path}")
        else:
            patience_counter += 1
            print(f"  -> Validation loss did not improve. Patience: {patience_counter}/{args.patience}")

        if patience_counter >= args.patience:
            print("Early stopping triggered.")
            break

    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path, map_location=device))
    else:
        print("Best checkpoint was not found; continuing with the latest model state.")

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_save_path, index=False)
    print(f"Training history saved to {history_save_path}")

    if history["train_loss"]:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        ax1.plot(history["train_loss"], label="Train Loss")
        ax1.plot(history["val_loss"], label="Validation Loss")
        ax1.set_title("Loss Over Epochs")
        ax1.set_xlabel("Epochs")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True)

        ax2.plot(history["train_acc"], label="Train Accuracy")
        ax2.plot(history["val_acc"], label="Validation Accuracy")
        ax2.set_title("Accuracy Over Epochs")
        ax2.set_xlabel("Epochs")
        ax2.set_ylabel("Accuracy")
        ax2.legend()
        ax2.grid(True)

        plt.savefig(plot_save_path, bbox_inches="tight")
        print(f"Training plots saved to {plot_save_path}")
        plt.close(fig)

    print("\n--- Feature Importance Analysis ---")
    temporal_weights = model.temporal_encoder.feature_attention.softmax(
        model.temporal_encoder.feature_attention.attention_weights
    ).cpu().detach().numpy()
    volumetric_weights = model.volumetric_encoder.feature_attention.softmax(
        model.volumetric_encoder.feature_attention.attention_weights
    ).cpu().detach().numpy()

    temporal_importance = pd.DataFrame(
        {"feature": feature_groups["temporal"], "importance": temporal_weights}
    ).sort_values("importance", ascending=False)
    volumetric_importance = pd.DataFrame(
        {"feature": feature_groups["volumetric"], "importance": volumetric_weights}
    ).sort_values("importance", ascending=False)

    print("\nTop 10 Most Important Temporal Features:")
    print(temporal_importance.head(10))

    print("\nTop 10 Most Important Volumetric Features:")
    print(volumetric_importance.head(10))

    temporal_plot_path = os.path.join(args.save_dir, f"feature_importance_temporal_{safe_unseen_class}.png")
    plot_feature_importance(temporal_importance, "Top 15 Temporal Feature Importances", temporal_plot_path)

    volumetric_plot_path = os.path.join(args.save_dir, f"feature_importance_volumetric_{safe_unseen_class}.png")
    plot_feature_importance(volumetric_importance, "Top 15 Volumetric Feature Importances", volumetric_plot_path)

    support_set_for_eval = train_df.groupby(ROUTE_LABEL_COLUMN).head(10)
    test_dataset_standard = StandardDataset(test_df, feature_groups, ROUTE_LABEL_COLUMN)
    test_loader = DataLoader(test_dataset_standard, batch_size=args.eval_batch_size)

    evaluate_known_attacks(
        model,
        test_loader,
        support_set_for_eval,
        feature_groups,
        train_dataset.label_map,
        device,
        ROUTE_LABEL_COLUMN,
        title="Seen Route Attacks",
        save_dir=args.save_dir,
    )

    auc_roc_save_path = os.path.join(args.save_dir, f"auc_roc_plot_route_hiding_{safe_unseen_class}.png")
    plot_auc_roc_curve(
        model,
        test_loader,
        support_set_for_eval,
        feature_groups,
        train_dataset.label_map,
        device,
        ROUTE_LABEL_COLUMN,
        "Route Seen Attacks",
        auc_roc_save_path,
    )

    if len(unseen_df) > 10:
        try:
            unseen_test_df, unseen_adapt_df_pool = train_test_split(
                unseen_df,
                test_size=10,
                stratify=unseen_df[ROUTE_LABEL_COLUMN],
                random_state=args.seed,
            )
        except ValueError:
            unseen_test_df, unseen_adapt_df_pool = train_test_split(
                unseen_df,
                test_size=10,
                random_state=args.seed,
            )

        try:
            unseen_zsl_test_df, _ = train_test_split(
                unseen_test_df,
                test_size=0.8,
                stratify=unseen_test_df[ROUTE_LABEL_COLUMN],
                random_state=args.seed,
            )
        except ValueError:
            unseen_zsl_test_df, _ = train_test_split(
                unseen_test_df,
                test_size=0.8,
                random_state=args.seed,
            )

        evaluate_zero_shot_performance(
            model,
            unseen_zsl_test_df,
            support_set_for_eval,
            feature_groups,
            train_dataset.label_map,
            device,
            ROUTE_LABEL_COLUMN,
            is_adapted=False,
            unseen_class_label=unseen_class_label,
            save_dir=args.save_dir,
        )

        for num_shots in [1, 5, 10]:
            if num_shots > len(unseen_adapt_df_pool):
                print(f"Skipping {num_shots}-shot adaptation: only {len(unseen_adapt_df_pool)} unseen samples available.")
                continue

            print(f"\n==================== STARTING {num_shots}-SHOT ROUTE ADAPTATION ====================")
            adapted_model = copy.deepcopy(model)
            unseen_adapt_df = unseen_adapt_df_pool.sample(n=num_shots, random_state=args.seed)

            base_support_rows = min(len(train_df), 2000)
            adaptation_training_df = pd.concat(
                [train_df.sample(n=base_support_rows, random_state=args.seed), unseen_adapt_df]
            )

            adapted_model = fine_tune_for_adaptation(
                adapted_model,
                adaptation_training_df,
                feature_groups,
                device,
                num_shots,
                ROUTE_LABEL_COLUMN,
                hyperparams,
            )

            combined_test_df = pd.concat([test_df, unseen_test_df])
            adapted_support_df = pd.concat([train_df, unseen_adapt_df]).groupby(ROUTE_LABEL_COLUMN).head(10)
            full_label_map = dict(
                enumerate(pd.concat([train_df, unseen_df])[ROUTE_LABEL_COLUMN].astype("category").cat.categories)
            )

            combined_dataset = StandardDataset(combined_test_df, feature_groups, ROUTE_LABEL_COLUMN)
            combined_loader = DataLoader(combined_dataset, batch_size=args.eval_batch_size)

            evaluate_known_attacks(
                adapted_model,
                combined_loader,
                adapted_support_df,
                feature_groups,
                full_label_map,
                device,
                ROUTE_LABEL_COLUMN,
                title=f"Adapted Route Model ({num_shots}-shot) on All Attacks",
                save_dir=args.save_dir,
            )
    else:
        print("Skipping zero-shot and adaptation evaluation: the hidden route class has 10 or fewer samples.")

    print(f"\n==================== ROUTE EXPERIMENT FOR '{unseen_class_label}' COMPLETE ====================")


if __name__ == "__main__":
    main()
