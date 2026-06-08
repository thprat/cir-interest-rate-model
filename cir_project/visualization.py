from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from cir_project.pipeline import PipelineResult


def save_diagnostic_plots(result: PipelineResult, output_dir: str | Path = "outputs") -> list[Path]:
    sns.set_theme(style="whitegrid", context="talk")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    files = [
        _plot_training_history(result, output_path),
        _plot_test_predictions(result, output_path),
        _plot_tenor_scores(result, output_path),
        _plot_residual_summary(result, output_path),
    ]
    plt.close("all")
    return files


def _plot_training_history(result: PipelineResult, output_dir: Path) -> Path:
    frame = result.train_frame.copy()
    date_col = frame.columns[0]
    sample_cols = [col for col in ("3m", "1y", "5y", "10y", "30y") if col in frame.columns]

    fig, ax = plt.subplots(figsize=(14, 7))
    for column in sample_cols:
        ax.plot(frame[date_col], frame[column], linewidth=2, label=column.upper())

    ax.set_title("Training Yield History Used for CIR Calibration")
    ax.set_xlabel("Date")
    ax.set_ylabel("Yield")
    ax.legend(title="Representative maturities")
    ax.text(
        0.01,
        0.01,
        "This chart shows how the observed yield curve moved over time in the training sample.",
        transform=ax.transAxes,
        fontsize=11,
        va="bottom",
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    file_path = output_dir / "training_yield_history.png"
    fig.savefig(file_path, dpi=180, bbox_inches="tight")
    return file_path


def _plot_test_predictions(result: PipelineResult, output_dir: Path) -> Path:
    actual = result.test_actual.copy()
    base = result.test_base_predictions.copy()
    extended = result.test_extended_predictions.copy()
    date_col = actual.columns[0]
    tenor_cols = [col for col in actual.columns if col != date_col]

    fig, axes = plt.subplots(len(tenor_cols), 1, figsize=(15, 4 * len(tenor_cols)), sharex=True)
    if len(tenor_cols) == 1:
        axes = [axes]

    for ax, tenor in zip(axes, tenor_cols):
        ax.plot(actual[date_col], actual[tenor], color="#1f77b4", linewidth=2.5, label="Observed test yield")
        ax.plot(base[date_col], base[tenor], color="#ff7f0e", linewidth=2, linestyle="--", label="Base CIR prediction")
        ax.plot(
            extended[date_col],
            extended[tenor],
            color="#2ca02c",
            linewidth=2,
            label="Extended reconstruction",
        )
        ax.set_title(f"Observed vs Predicted Test Yield for {tenor.upper()}")
        ax.set_ylabel("Yield")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Date")
    axes[0].text(
        0.01,
        1.08,
        "Each panel compares the real test yield with the raw CIR baseline and the extended reconstruction.",
        transform=axes[0].transAxes,
        fontsize=11,
    )
    fig.autofmt_xdate()
    fig.tight_layout()
    file_path = output_dir / "test_curve_predictions.png"
    fig.savefig(file_path, dpi=180, bbox_inches="tight")
    return file_path


def _plot_tenor_scores(result: PipelineResult, output_dir: Path) -> Path:
    scores = pd.Series(result.per_tenor_r2).sort_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(scores.index.str.upper(), scores.values, color="#2ca02c")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Out-of-Sample R² by Maturity on the Test Set")
    ax.set_xlabel("Maturity")
    ax.set_ylabel("R² score")
    ax.text(
        0.01,
        0.01,
        "Higher values mean the model reconstructs that maturity more accurately from the 3M input.",
        transform=ax.transAxes,
        fontsize=11,
        va="bottom",
    )

    for bar, value in zip(bars, scores.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=10)

    fig.tight_layout()
    file_path = output_dir / "per_tenor_r2.png"
    fig.savefig(file_path, dpi=180, bbox_inches="tight")
    return file_path


def _plot_residual_summary(result: PipelineResult, output_dir: Path) -> Path:
    actual = result.test_actual.copy()
    extended = result.test_extended_predictions.copy()
    date_col = actual.columns[0]
    tenor_cols = [col for col in actual.columns if col != date_col]

    residuals = pd.DataFrame(
        {
            tenor.upper(): actual[tenor].to_numpy() - extended[tenor].to_numpy()
            for tenor in tenor_cols
        }
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.boxplot(data=residuals, ax=ax, color="#9ecae1")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Test Residual Distribution After Extended Reconstruction")
    ax.set_xlabel("Maturity")
    ax.set_ylabel("Observed yield minus predicted yield")
    ax.text(
        0.01,
        0.01,
        "Residuals centered near zero indicate that the reconstructed curve is not systematically biased.",
        transform=ax.transAxes,
        fontsize=11,
        va="bottom",
    )
    fig.tight_layout()
    file_path = output_dir / "residual_distribution.png"
    fig.savefig(file_path, dpi=180, bbox_inches="tight")
    return file_path
