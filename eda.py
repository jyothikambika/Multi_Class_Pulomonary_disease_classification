"""
Exploratory Data Analysis for Lung Disease Classification dataset.
Generates charts and tables and saves all as PNG in the EDA folder.
Run from project root: python EDA/eda.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# Paths (run from project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Lung Disease Dataset"
OUTPUT_DIR = Path(__file__).resolve().parent  # EDA folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
DPI = 150
FIG_SIZE = (10, 6)
SAMPLE_IMAGES_PER_CLASS = 3


def collect_dataset_stats():
    """Count images per class per split and collect file formats."""
    stats = []
    format_counts = {}

    for split in SPLITS:
        split_path = DATASET_DIR / split
        if not split_path.is_dir():
            continue
        for class_dir in sorted(split_path.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            count = 0
            for f in class_dir.iterdir():
                if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".gif", ".bmp"):
                    count += 1
                    ext = f.suffix.lower()
                    if ext == ".jpg":
                        ext = ".jpeg"
                    format_counts[(split, ext)] = format_counts.get((split, ext), 0) + 1
            stats.append({"split": split, "class": class_name, "count": count})

    df = pd.DataFrame(stats)
    return df, format_counts


def save_table_as_png(df, filename, title="Summary"):
    """Render a pandas DataFrame as an image and save as PNG."""
    fig, ax = plt.subplots(figsize=(12, max(4, len(df) * 0.35)))
    ax.axis("off")
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
        colColours=["#4472C4"] * len(df.columns),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)
    ax.set_title(title, fontsize=14, pad=20)
    plt.tight_layout()
    out = OUTPUT_DIR / filename
    plt.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out}")


def plot_class_distribution(df, class_order):
    """Bar chart: count per class per split."""
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    pivot = df.pivot(index="class", columns="split", values="count").fillna(0)
    pivot = pivot.reindex(class_order)
    pivot.plot(kind="bar", ax=ax, width=0.8)
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution by split (Train / Val / Test)")
    ax.legend(title="Split")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    out = OUTPUT_DIR / "01_class_distribution.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_split_totals(df):
    """Bar chart: total images per split."""
    totals = df.groupby("split")["count"].sum()
    fig, ax = plt.subplots(figsize=(6, 5))
    totals.plot(kind="bar", ax=ax, color=["#2E7D32", "#1565C0", "#6A1B9A"])
    ax.set_xlabel("Split")
    ax.set_ylabel("Total images")
    ax.set_title("Total images per split")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    out = OUTPUT_DIR / "02_split_totals.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_format_distribution(format_counts):
    """Pie or bar: file format distribution."""
    if not format_counts:
        return
    # Aggregate by format across splits
    by_ext = {}
    for (split, ext), count in format_counts.items():
        by_ext[ext] = by_ext.get(ext, 0) + count
    fig, ax = plt.subplots(figsize=(6, 5))
    exts = list(by_ext.keys())
    counts = [by_ext[e] for e in exts]
    colors = plt.cm.Set3(np.linspace(0, 1, len(exts)))
    ax.pie(counts, labels=exts, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Image format distribution (all splits)")
    plt.tight_layout()
    out = OUTPUT_DIR / "03_format_distribution.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_sample_images_per_class(df, class_order):
    """Grid of sample images (one row per class)."""
    n_classes = len(class_order)
    n_cols = SAMPLE_IMAGES_PER_CLASS
    fig, axes = plt.subplots(n_classes, n_cols, figsize=(3 * n_cols, 3 * n_classes))
    if n_classes == 1:
        axes = axes.reshape(1, -1)

    for i, class_name in enumerate(class_order):
        row = df[(df["class"] == class_name) & (df["split"] == "train")]
        count = row["count"].sum()
        if count == 0:
            row = df[(df["class"] == class_name)]
        # Get path to first available split folder for this class
        class_path = None
        for split in SPLITS:
            p = DATASET_DIR / split / class_name
            if p.is_dir():
                class_path = p
                break
        if class_path is None:
            for j in range(n_cols):
                axes[i, j].axis("off")
            continue
        files = [f for f in class_path.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")][:n_cols]
        for j in range(n_cols):
            ax = axes[i, j]
            if j < len(files):
                try:
                    img = Image.open(files[j]).convert("RGB")
                    ax.imshow(img)
                except Exception:
                    ax.text(0.5, 0.5, "Error", ha="center", va="center")
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(class_name, fontsize=10)
    plt.suptitle("Sample images per class (train split)", fontsize=12, y=1.02)
    plt.tight_layout()
    out = OUTPUT_DIR / "04_sample_images_per_class.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_class_balance_pie(df, class_order):
    """Pie chart: class balance (train only)."""
    train = df[df["split"] == "train"].groupby("class")["count"].sum().reindex(class_order).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.Paired(np.linspace(0, 1, len(class_order)))
    ax.pie(train, labels=train.index, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Class balance (train set)")
    plt.tight_layout()
    out = OUTPUT_DIR / "05_class_balance_pie.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def main():
    print("Lung Disease Dataset — EDA")
    print(f"Dataset: {DATASET_DIR}")
    print(f"Output:  {OUTPUT_DIR}\n")

    if not DATASET_DIR.is_dir():
        print(f"Error: Dataset not found at {DATASET_DIR}")
        return

    df, format_counts = collect_dataset_stats()
    if df.empty:
        print("No data found.")
        return

    # Class order from train split (consistent with training)
    train_classes = df[df["split"] == "train"]["class"].unique().tolist()
    class_order = train_classes if train_classes else sorted(df["class"].unique().tolist())

    print("Generating charts and tables...\n")

    # Tables (save as PNG)
    summary = df.groupby(["split", "class"])["count"].sum().unstack(fill_value=0)
    summary_png = summary.reset_index()
    save_table_as_png(summary_png, "table_class_counts_by_split.png", "Class counts by split")

    totals = df.groupby("split")["count"].sum().reset_index()
    totals.columns = ["Split", "Total images"]
    save_table_as_png(totals, "table_split_totals.png", "Total images per split")

    train_only = df[df["split"] == "train"].groupby("class")["count"].sum().reset_index()
    train_only.columns = ["Class", "Count"]
    save_table_as_png(train_only, "table_train_class_counts.png", "Train set: count per class")

    # Charts
    plot_class_distribution(df, class_order)
    plot_split_totals(df)
    plot_format_distribution(format_counts)
    plot_sample_images_per_class(df, class_order)
    plot_class_balance_pie(df, class_order)

    print("\nDone. All charts and tables saved as PNG in EDA folder.")


if __name__ == "__main__":
    main()
