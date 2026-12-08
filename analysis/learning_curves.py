"""Plot training/validation loss and validation accuracy from a training-log CSV.

Expected columns:
    epoch, train_loss, validation_loss, test_loss_at_best, validation_acc, test_acc_at_best

Usage:
    python plot_training.py metrics.csv              # shows the plot
    python plot_training.py metrics.csv -o out.png   # saves it instead
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

TRAIN_COLOR = "#257de0"   # blue
VAL_COLOR = "#f47230"     # orange
ACC_COLOR = "#8a8a8a"     # neutral gray, so accuracy stays in the background
TEXT_MUTED = "#666666"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="path to the metrics CSV")
    parser.add_argument("-o", "--output", help="save to this file instead of showing")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    # Epoch with the lowest validation loss
    best = df.loc[df["validation_loss"].idxmin()]
    best_epoch = best["epoch"]

    # Two stacked panels sharing the epoch axis: loss on top, accuracy below.
    # (Loss and accuracy live on different scales, so they get separate axes
    # rather than a twin y-axis on one chart.)
    fig, (ax_loss, ax_acc) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
    )

    # --- Loss panel ---
    ax_loss.plot(df["epoch"], df["train_loss"], color=TRAIN_COLOR, lw=2, label="Training loss")
    ax_loss.plot(df["epoch"], df["validation_loss"], color=VAL_COLOR, lw=2, label="Validation loss")
    ax_loss.scatter(
        [best_epoch], [best["validation_loss"]], s=64, color=VAL_COLOR,
        edgecolor="white", linewidth=2, zorder=5,
    )
    ax_loss.annotate(
        f"Lowest val loss: {best['validation_loss']:.4f}\n(epoch {best_epoch:g})",
        xy=(best_epoch, best["validation_loss"]), xytext=(10, 18),
        textcoords="offset points", fontsize=9, color=TEXT_MUTED,
    )
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(frameon=False, loc="upper right")
    ax_loss.set_title("Training progress", loc="left", fontsize=13)

    # --- Accuracy panel (deliberately subtle) ---
    ax_acc.plot(df["epoch"], df["validation_acc"], color=ACC_COLOR, lw=1.25, alpha=0.9)
    ax_acc.scatter(
        [best_epoch], [best["validation_acc"]], s=30, color=ACC_COLOR,
        edgecolor="white", linewidth=1.5, zorder=5,
    )
    ax_acc.set_ylabel("Val acc", color=TEXT_MUTED)
    ax_acc.set_xlabel("Epoch")
    ax_acc.tick_params(axis="y", colors=TEXT_MUTED, labelsize=8)

    # Faint guide linking the best epoch across both panels
    for ax in (ax_loss, ax_acc):
        ax.axvline(best_epoch, color="#bbbbbb", lw=1, ls=":", zorder=0)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#cccccc")
        ax.spines["bottom"].set_color("#cccccc")

    if args.output:
        fig.savefig(args.output, dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()

    