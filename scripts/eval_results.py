import os
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import yaml
import numpy as np
import json
import pandas as pd
from statistics import mean
from typing import Literal
import math
import subprocess

OUTPUT_ROOT_PATH = Path("outputs")
PLOT_ROOT_PATH = Path("plots")
SCALED_LOGITS_DIR = Path("outputs_logits_scaled")
RUN_SCALED = False

def load_results_df(from_output_root_path: Path = Path("outputs")) -> pd.DataFrame:
    rows = []
    
    for output_json in from_output_root_path.rglob("latent_class_mapping.json"):
        config_path = output_json.parent / ".hydra" / "config.yaml"

        with open(config_path, "r", encoding="utf-8") as file:
            traces_config = yaml.safe_load(file).get("traces", {})

        with open(output_json, "r", encoding="utf-8") as file:
            json_data = json.load(file)

        with_traces = bool(traces_config.get("with_traces", False))
        if not with_traces:
            family = "baseline"
            label = "Baseline (no traces)"
            alpha = gamma = window = fill_every = None
            traces_after_softmax = True
            kernel_size = 1
            kernel_type = "gaussian"
            beta = 0.0
        else:
            level = "patch" if traces_config.get("is_traces_at_patch_level", False) else "frame"
            decay = traces_config["decay_traces"]
            family = f"{level}_{decay}"
            alpha = float(traces_config["alpha_traces"])
            gamma = float(traces_config["gamma_traces"])
            window = int(traces_config["size_sliding_window_past_embeddings"]) if decay == "cosine_similarity" else None
            fill_every = int(traces_config["fill_past_embeddings_every"]) if decay == "cosine_similarity" else None

            traces_after_softmax = bool(traces_config.get("traces_after_softmax", True))
            raw_k_size = traces_config.get("kernel_size_traces", 1)
            raw_k_type = traces_config.get("kernel_type_traces", "gaussian")
            raw_beta = traces_config.get("beta_traces", 0.0)

            kernel_size = int(raw_k_size) if (level == "patch" and raw_k_size is not None) else 1
            kernel_type = str(raw_k_type) if raw_k_type is not None else "gaussian"
            beta = float(raw_beta) if (level == "patch" and raw_beta is not None) else 0.0

            label = f"{family} (α={alpha}, γ={gamma})"
            if window is not None:
                label += f" [W={window}, s={fill_every}]"
            if not traces_after_softmax:
                label += " [logits]"
            if level == "patch" and kernel_size > 1:
                label += f" [K={kernel_size}x{kernel_size} {kernel_type}, β={beta:g}]"

        for class_name, info in json_data.items():
            top5_aps = [item["ap"] for item in info["top5_concepts"]]
            rows.append({
                "run_dir": str(output_json.parent),
                "family": family,
                "label": label,
                "with_traces": with_traces,
                "traces_after_softmax": traces_after_softmax,
                "alpha": alpha,
                "gamma": gamma,
                "window": window,
                "fill_every": fill_every,
                "kernel_size": kernel_size,
                "kernel_type": kernel_type,
                "beta": beta,
                "class_name": class_name,
                "ap": info["ap"],
                "best_concept": info["best_concept"],
                "top5_concepts": [item["concept"] for item in info["top5_concepts"]],
                "margin_top2": top5_aps[0] - top5_aps[1],
                "margin_top5": top5_aps[0] - mean(top5_aps[1:]),
                "num_frames": info["num_frames"],
            })

    df = pd.DataFrame(rows)

    # Here we rename the baseline subdf so that we can make comparisons after
    base = (
        df[df["family"] == "baseline"][["class_name", "ap", "best_concept"]]
        .drop_duplicates(subset=["class_name"])
        .rename(columns={"ap": "ap_baseline", "best_concept": "best_concept_baseline"})
    )

    # It is basically a join over the benchmark class (i.e. each name of the object present in the benchmark)
    df = df.merge(base, on="class_name", how="left")
    df["delta_ap"] = df["ap"] - df["ap_baseline"]
    df["same_best_concept"] = df["best_concept"] == df["best_concept_baseline"]

    return df

def get_colors_by_families_scores(families: pd.Series, scores: pd.Series, baseline_metric: float) -> list:
    colors = []
    for fam, score in zip(families, scores):
        if fam == "baseline":
            colors.append("#4B5563")
        elif score >= baseline_metric:
            colors.append("#2563EB")
        else:
            colors.append("#94A3B8")

    return colors

def global_mAP_by_family(
    df: pd.DataFrame,
    output_dir: Path = Path("plots"),
    family: Literal[
        "patch_linear",
        "patch_quadratic",
        "patch_cosine_similarity",
        "frame_linear",
        "frame_quadratic",
        "frame_cosine_similarity"
    ] = "patch_linear"
    ) -> None:
    
    summary_df = (
        df[df["family"].isin([family, "baseline"])].groupby(["run_dir", "family", "label"], as_index=False, sort=False)["ap"]
        .mean()
        .rename(columns={"ap": "mAP_all"})
        .sort_values(by=["mAP_all"])
    )

    # .item() because we want it to be a float and not a pd item
    baseline_mAP = summary_df[summary_df["family"] == "baseline"]["mAP_all"].item()

    families = summary_df["family"]
    scores = summary_df["mAP_all"]

    colors = get_colors_by_families_scores(
        families=families,
        scores=scores,
        baseline_metric=baseline_mAP
    )

    fig_height = max(3.5, 0.3 * len(summary_df) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(summary_df["label"], summary_df["mAP_all"], color=colors)
    ax.axvline(baseline_mAP, color="crimson", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_mAP:.4f})")

    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)

    ax.set_xlabel("mAP (all active classes)")
    ax.set_title(f"Global mAP: Eligibility traces: {family} vs Baseline")
    ax.set_xlim(min(scores) - 0.01, max(scores) + 0.01)
    plt.yticks(rotation=0, ha="right")
    ax.legend(loc="lower right")
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"global_map_{family}_vs_baseline.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

def global_deltaAP(df: pd.DataFrame, output_dir: Path = Path("plots"), margin_top: Literal[2,5] = 2) -> None:
    metric_col = f"margin_top{margin_top}"

    summary_df = (
        df.groupby(["run_dir", "family", "label"], as_index=False, sort=False)
        .agg(
            delta_mAP=("delta_ap", "mean"),
            margin=(metric_col, "mean"),
        )
    )

    baseline_margin = summary_df[summary_df["family"] == "baseline"]["margin"].item()
    summary_df["delta_margin"] = summary_df["margin"] - baseline_margin

    x_min = min(summary_df["delta_mAP"].min(), 0.0)
    x_max = max(summary_df["delta_mAP"].max(), 0.0)
    y_min = min(summary_df["delta_margin"].min(), 0.0)
    y_max = max(summary_df["delta_margin"].max(), 0.0)

    x_pad = 0.10 * (x_max - x_min)
    y_pad = 0.12 * (y_max - y_min)
    xlim = (x_min - x_pad, x_max + x_pad)
    ylim = (y_min - y_pad, y_max + y_pad)

    family_styles = {
        "baseline": ("#111827", "*", 150),
        "patch_cosine_similarity": ("#2563EB", "o", 65),
        "patch_quadratic": ("#10B981", "s", 65),
        "patch_linear": ("#F59E0B", "^", 70),
        "frame_cosine_similarity": ("#EF4444", "X", 70),
        "frame_quadratic": ("#8B5CF6", "D", 65),
        "frame_linear": ("#EC4899", "v", 70),
    }

    fig, ax = plt.subplots(figsize=(10,7))

    ax.fill_between([0.0, xlim[1]], 0.0, ylim[1], color="#2563EB", alpha=0.06, zorder=0)

    ax.axvline(0.0, color="crimson", linestyle="--", linewidth=1.3, zorder=2)
    ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.3, zorder=2)

    for fam, group in summary_df.groupby(by="family", sort=False):
        color, marker, size = family_styles.get(fam, ("#6B7280", "o", 60))
        ax.scatter(
            group["delta_mAP"],
            group["delta_margin"],
            label=fam,
            color=color,
            marker=marker,
            s=size,
            alpha=0.88,
            edgecolors='white',
            linewidths=0.6,
            zorder = 5 if fam == "baseline" else 3,
        )

    q1 = summary_df[(summary_df["delta_mAP"] > 0) & (summary_df["delta_margin"] > 0)]
    best_per_family = (
        q1.sort_values("delta_mAP", ascending=False)
        .groupby("family", as_index=False)
        .first()
        .sort_values("delta_margin", ascending=False)
    )

    y_offsets = [10, 0, -12, -22]
    for idx, (_, row) in enumerate(best_per_family.iterrows()):
        dy = y_offsets[idx % len(y_offsets)]
        ax.annotate(
            row["label"],
            (row["delta_mAP"], row["delta_margin"]),
            xytext=(-10, dy),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            color="#1E3A8A",
            arrowprops=dict(arrowstyle="-", color="#93C5FD", lw=0.8),
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("ΔmAP vs Baseline (all active classes)")
    ax.set_ylabel(f"Δ Top-{margin_top} AP Margin vs Baseline")
    ax.set_title(f"4-Quadrant Analysis: ΔmAP vs Δ Top-{margin_top} Sharpness")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"quadrant_delta_map_vs_margin_top_{margin_top}.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

def find_best_models(df: pd.DataFrame) -> list:
    best_models = []
    families = ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]
    for fam in families:
        summary_df = (
            df[df["family"] == fam]
            .groupby(["run_dir","label"], as_index=False, sort=False)["ap"]
            .mean()
            .rename(columns={"ap": "mAP_all"})
            .sort_values(by=["mAP_all"], ascending=False)
        )
        best_models.append(summary_df.iloc[0]["label"])

    return best_models

def per_class_delta_ap(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:

    best_models = find_best_models(df=df)

    sub_best = df[df["label"].isin(best_models)]
    max_abs_delta = sub_best["delta_ap"].abs().max()
    x_limit = max_abs_delta * 1.35

    fig, axs = plt.subplots(1, len(best_models), figsize=(18, 7), constrained_layout=True)

    for ax_idx, label_best_model in enumerate(best_models):
        ax = axs[ax_idx]

        class_df = (
            df[df["label"] == label_best_model]
            .groupby(["class_name"], as_index=False, sort=False)["delta_ap"]
            .mean()
            .sort_values(by="delta_ap", ascending=True) # since it's a delta (-inf, +inf), ascending = True correctly puts the highest to the top 
        )

        colors = ["seagreen" if val >= 0 else "crimson" for val in class_df["delta_ap"]]
        
        bars = ax.barh(class_df["class_name"], class_df["delta_ap"], color=colors)

        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.bar_label(bars, fmt="%+.4f", padding=4, fontsize=8.5)
        short_title = label_best_model.replace(" (", "\n(")
        ax.set_title(short_title, fontsize=11, fontweight="bold")
        ax.set_xlabel("ΔAP (AP_traces - AP_baseline)")
        ax.set_xlim(-x_limit, x_limit)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        
    fig.suptitle("Per-Class ΔAP: Best Patch-Level Configurations vs Baseline", fontsize=14, fontweight="bold")
        
    save_path = os.path.join(output_dir, f"per_class_delta_ap.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

def bar_chart_dynamic_objects_vs_static(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:
    best_models = find_best_models(df=df)

    fig, axs = plt.subplots(1, len(best_models), figsize=(19,8), constrained_layout=True)
    bar_thickness = 0.38
    
    dynamic_objects = ["hand", "phone", "bag", "leash", "ring", "rope", "face", "dog", "mower"]
    static_objects = ["grass", "road", "wood", "cloth", "mat", "guitar"]

    ordered_classes = static_objects + dynamic_objects
    y = np.arange(len(ordered_classes))

    color_map = {
        "dynamic": "#2a9d8f",
        "static": "#e76f51",
    }
    colors = [color_map["static" if obj in static_objects else "dynamic"] for obj in ordered_classes]

    baseline_series = (
        df[df["family"] == "baseline"]
        .groupby(["class_name"])["ap"]
        .mean()
        .reindex(ordered_classes)
    )

    legend_handles = [
        Patch(facecolor=color_map["dynamic"], label="Dynamic (Model)"),
        Patch(facecolor=color_map["static"], label="Static (Model)"),
        Patch(facecolor="#7d7d7d", label="Baseline (no traces)"),
    ]

    for ax_idx, label_best_model in enumerate(best_models):
        ax = axs[ax_idx]

        model_series = (
            df[df["label"] == label_best_model]
            .groupby(["class_name"])["ap"]
            .mean()
            .reindex(ordered_classes)
        )

        bars_best_model = ax.barh(
            y + bar_thickness / 2,
            model_series.values,
            color=colors,
            height=bar_thickness,
        )
        bars_baseline = ax.barh(
            y - bar_thickness / 2,
            baseline_series.values,
            color="#7d7d7d",
            height=bar_thickness,
        )

        ax.bar_label(bars_best_model, fmt="%.3f", padding=3, fontsize=7.5)
        ax.bar_label(bars_baseline, fmt="%.3f", padding=3, fontsize=7.5, color="#4a4a4a")

        # Horizontal dashed divider separating Static (bottom) and Dynamic (top) classes
        ax.axhline(len(static_objects) - 0.5, color="black", linestyle="--", linewidth=0.9, alpha=0.6)

        ax.set_yticks(y)
        ax.set_yticklabels(ordered_classes, fontsize=9.5)
        ax.set_title(label_best_model.replace(" (", "\n("), fontsize=11, fontweight="bold")
        ax.set_xlabel("mAP")
        ax.set_xlim(0.4, 1.12)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.legend(handles=legend_handles, loc="lower left", fontsize=8, frameon=True)

    fig.suptitle(
        "Per-Class Dynamic vs. Static Objects mAP Comparison: Best Patch-Level Configurations vs. Baseline",
        fontsize=14,
        fontweight="bold",
    )

    save_path = os.path.join(output_dir, "per_class_ap_dynamic_vs_static.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)
        

def heatmap_hyperparameters_traces(
        df: pd.DataFrame,
        output_dir: Path = Path("plots"),
        traces_after_softmax: bool = True,
        kernel_size: int = 1,
    ) -> None:
    families = ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]
    baseline_map = df[df["family"] == "baseline"]["ap"].mean()

    filtered_df = df[
        df["family"].isin(families)
        & (df["traces_after_softmax"]  == traces_after_softmax)
        & (df["kernel_size"] == kernel_size)
    ]

    if filtered_df.empty:
        print(f"[INFO] Skipping heatmap (traces_after_softmax={traces_after_softmax}, kernel_size={kernel_size}): no runs found.")
        return

    run_summary = (
        filtered_df
        .groupby(["run_dir", "family", "alpha", "gamma"], as_index=False)["ap"]
        .mean()
    )

    # Global color scale bounds across all three families for fair visual comparison
    vmin = min(run_summary["ap"].min(), baseline_map - 1e-6)
    vmax = max(run_summary["ap"].max(), baseline_map + 1e-6)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=baseline_map, vmax=vmax)

    fig, axs = plt.subplots(1, len(families), figsize=(18, 5.8), constrained_layout=True)

    im = None
    for ax_idx, fam in enumerate(families):
        ax = axs[ax_idx]
        fam_df = run_summary[run_summary["family"] == fam]
        
        # Build a 2D matrix: rows (Y-axis) = gamma, columns (X-axis) = alpha
        # Using aggfunc="max" selects the best [W, s] setting when multiple windows exist
        pivot_df = (
            fam_df.pivot_table(index="gamma", columns="alpha", values="ap", aggfunc="max")
            .sort_index(ascending=True)
            .sort_index(axis=1, ascending=True)
        )

        # Mask untested (alpha, gamma) combinations so they render cleanly in light gray
        masked_grid = np.ma.masked_invalid(pivot_df.values)
        cmap = plt.get_cmap("RdYlGn").copy()
        cmap.set_bad(color="#eceff4")

        # Draw the heatmap cells
        im = ax.imshow(masked_grid, cmap=cmap, norm=norm, aspect="auto")

        alphas = pivot_df.columns.tolist()
        gammas = pivot_df.index.tolist()

        ax.set_xticks(range(len(alphas)), labels=[f"{a:g}" for a in alphas])
        ax.set_yticks(range(len(gammas)), labels=[f"{g:g}" for g in gammas])

        # Annotate each cell with its exact mAP (or '-' if that pair was not evaluated)
        for i in range(len(gammas)):
            for j in range(len(alphas)):
                value = pivot_df.values[i, j]
                if np.isnan(value):
                    ax.text(j, i, "-", ha="center", va="center", color="#7b8794", fontsize=9)
                else:
                    # Pick white text on dark saturated cells and black text near the midpoint
                    norm_val = norm(value)
                    text_color = "white" if (norm_val < 0.22 or norm_val > 0.78) else "black"
                    ax.text(
                        j,
                        i,
                        f"{value:.4f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=8.5,
                        fontweight="bold" if value == np.nanmax(pivot_df.values) else "normal",
                    )

        ax.set_title(fam, fontsize=12, fontweight="bold")
        ax.set_xlabel("alpha (trace injection weight)", fontsize=10)
        if ax_idx == 0:
            ax.set_ylabel("gamma (trace accumulation gain)", fontsize=10)

    if im is not None:
        # Shared colorbar anchored to the right of the three subplots
        cbar = fig.colorbar(im, ax=axs, shrink=0.88, pad=0.02)
        cbar.set_label(f"Macro-mAP (Baseline = {baseline_map:.4f})", fontsize=10)

    stage_tag = "Post-Softmax" if traces_after_softmax else "Pre-Softmax (Logits)"
    fig.suptitle(
        f"Hyperparameter Sensitivity (α × γ): Patch-Level Traces [{stage_tag}, K={kernel_size}x{kernel_size}]",
        fontsize=14,
        fontweight="bold",
    )

    suffix = "" if (traces_after_softmax and kernel_size == 1) else f"_{'post' if traces_after_softmax else 'logits'}_k{kernel_size}"

    save_path = os.path.join(output_dir, f"heatmap_hyperparameters_patch_models{suffix}.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

def plot_logits_vs_softmax(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:
    """Compare Pos-Sfotmax traces vs Pre-Softmax (Logits) traces for 1x1 kernel only"""
    patch_1x1 = df[df["family"].str.startswith("patch_") & (df["kernel_size"] == 1)]

    if patch_1x1.empty:
        print("[INFO] Skipping plot_logits_vs_softmax: no 1x1 patch runs found.")
        return

    baseline_map = df[df["family"] == "baseline"]["ap"].mean()

    run_summary = (
        patch_1x1
        .groupby(["run_dir", "family", "traces_after_softmax", "label"], as_index=False)
        .agg(mAP=("ap", "mean"))
    )

    preferred = ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]
    present = list(run_summary["family"].unique())
    families = [f for f in preferred if f in present] + sorted(f for f in present if f not in preferred)

    def _family_stats(is_post: bool):
        means, stds, bests, best_labels = [], [], [], []
        for fam in families:
            sub = run_summary[(run_summary["family"] == fam) & (run_summary["traces_after_softmax"] == is_post)]
            if sub.empty:
                means.append(np.nan)
                stds.append(0.0)
                bests.append(np.nan)
                best_labels.append("")
                continue
            means.append(sub["mAP"].mean())
            # ddof = 0 it means "population standard deviation" --> it divides by N
            stds.append(sub["mAP"].std(ddof=0) if len(sub) > 1 else 0.0)
            best_row = sub.loc[sub["mAP"].idxmax()]
            bests.append(best_row["mAP"])
            short_lbl = (
                str(best_row["label"])
                .replace(f"{fam} ", "")
                .replace(" [logits]", "")
                .replace(") [", ")\n[")
                .strip()
            )
            best_labels.append(short_lbl)
        return np.array(means), np.array(stds), np.array(bests), best_labels

    log_mean, log_std, log_best, log_lbls = _family_stats(is_post=False)
    post_mean, post_std, post_best, post_lbls = _family_stats(is_post=True)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    x = np.arange(len(families))
    width = 0.36

    ax.bar(
        x - width / 2, log_mean, width, yerr=log_std, capsize=5,
        error_kw={"elinewidth": 1.4, "ecolor": "#4C1D95"},
        label="Pre-Softmax (raw logits) — Mean ± Std", color="#7C3AED", alpha=0.88,
    )
    ax.bar(
        x + width / 2, post_mean, width, yerr=post_std, capsize=5,
        error_kw={"elinewidth": 1.4, "ecolor": "#1E3A8A"},
        label="Post-Softmax (probabilities) — Mean ± Std", color="#2563EB", alpha=0.88,
    )

    ax.scatter(
        x - width / 2, log_best, marker="D", s=55,
        color="#F59E0B", edgecolor="black", zorder=5, label="Best run (hyperparams)"
    )
    ax.scatter(
        x + width / 2, post_best, marker="D", s=55,
        color="#F59E0B", edgecolor="black", zorder=5
    )

    all_low = np.concatenate([log_mean - log_std, post_mean - post_std, [baseline_map]])
    all_high = np.concatenate([log_best, post_best, log_mean + log_std, post_mean + post_std, [baseline_map]])
    y_span = max(np.nanmax(all_high) - np.nanmin(all_low), 0.01)
    y_min = np.nanmin(all_low) - 0.15 * y_span
    y_max = np.nanmax(all_high) + 0.32 * y_span
    text_offset = 0.04 * y_span

    # Etichetta best (valore + iperparametri) sopra ogni barra e μ/σ in basso dentro la barra
    for xs, means, stds, bests, lbls, txt_color in [
        (x - width / 2, log_mean, log_std, log_best, log_lbls, "#4C1D95"),
        (x + width / 2, post_mean, post_std, post_best, post_lbls, "#1E3A8A"),
    ]:
        for xi, m, s, b, lbl in zip(xs, means, stds, bests, lbls):
            if np.isnan(b):
                continue
            top_y = max(b, m + s)
            ax.text(
                xi, top_y + text_offset, f"{b:.4f}\n{lbl}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=txt_color,
            )
            ax.text(
                xi, y_min + 0.03 * y_span, f"μ={m:.4f}\nσ={s:.4f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="white",
            )

    ax.axhline(baseline_map, color="crimson", linestyle="--", linewidth=1.4, label=f"Baseline ({baseline_map:.4f})")

    ax.set_ylim(y_min, y_max)
    ax.set_xticks(x, labels=[f.replace("patch_", "Patch ").replace("_", " ").title() for f in families], fontsize=10, fontweight="bold")
    ax.set_ylabel("Macro-mAP", fontsize=10.5)
    ax.set_title("Localization Accuracy (Macro-mAP): Mean ± Std across Sweep and Best Model", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=8.5, frameon=True)

    fig.suptitle("Post-Softmax vs. Pre-Softmax (Logits) Eligibility Traces (1×1 Kernel)", fontsize=13.5, fontweight="bold")
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "ablation_logits_vs_softmax.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_spatial_kernel_ablation(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:
    """Analyze spatial diffusion kernel (3x3 vs 5x5, Gaussian vs Exponential) across beta values."""
    filtered_df = df[df["family"].str.startswith("patch_") & (df["traces_after_softmax"] == True)]
    kernel_runs = filtered_df[(filtered_df["kernel_size"] > 1)]
    kernel_1x1 = filtered_df[(filtered_df)["kernel_size"] == 1]

    if kernel_runs.empty:
        print("[INFO] Skipping plot_spatial_kernel_ablation: no `kernel_size > 1` runs found yet.")
        return

    if not kernel_1x1.empty:
        best_1x1_row = (
            kernel_1x1
            .groupby(["run_dir", "label"], as_index=False)["ap"]
            .mean()
            .sort_values("ap", ascending=False)
            .iloc[0]
        )
        label_best_model_1x1 = best_1x1_row["label"]
        map_best_model_1x1 = best_1x1_row["ap"]
        ref_1x1_df = kernel_1x1[kernel_1x1["run_dir"] == best_1x1_row["run_dir"]]
    else:
        label_best_model_1x1 = ""
        map_best_model_1x1 = np.nan
        ref_1x1_df = pd.DataFrame()

    baseline_map = df[df["family"] == "baseline"]["ap"].mean()

    preferred = ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]
    present = list(kernel_runs["family"].unique())
    families = [f for f in preferred if f in present] + sorted(f for f in present if f not in preferred)

    graphs_to_be_plot = len(families) + 1
    COLS = 2
    ROWS = (graphs_to_be_plot + COLS - 1) // COLS

    # Subplot 1: Macro-mAP vs beta for each (kernel_size, kernel_type)
    styles = {
        (3, "gaussian"): ("#2563EB", "o", "-"),
        (3, "exponential"): ("#0D9488", "s", "--"),
        (5, "gaussian"): ("#7C3AED", "^", "-"),
        (5, "exponential"): ("#F59E0B", "D", "--"),
    }

    df_summaries = []
    fig, axs = plt.subplots(ROWS, COLS, figsize=(16, 5.2 * ROWS), constrained_layout=True)
    axs_flat = np.atleast_1d(axs).flatten()
    
    for ax_i, fam in enumerate(families):
        ax = axs_flat[ax_i]
        run_summary = (
            kernel_runs[kernel_runs["family"] == fam]
            .groupby(
                ["run_dir", "family", "traces_after_softmax", "alpha", "gamma", "kernel_size", "kernel_type", "beta"],
                as_index=False,
            )["ap"]
            .mean()
        )
        fam_best = run_summary.sort_values(["ap", "kernel_size"], ascending=[False, True]).iloc[0]
        run_summary = run_summary[
            np.isclose(run_summary["alpha"], fam_best["alpha"])
            & np.isclose(run_summary["gamma"], fam_best["gamma"])
        ]
        df_summaries.append(run_summary)

        ref_row = run_summary.iloc[0]

        for (k_size, k_type), grp in run_summary.groupby(["kernel_size", "kernel_type"]):
            grp_sorted = grp.groupby("beta", as_index=False)["ap"].max().sort_values("beta")
            color, marker, linestyle = styles.get((k_size, k_type) , ("#4B5563", "o", "-"))
            ax.plot(
                grp_sorted["beta"],
                grp_sorted["ap"],
                label=f"K={k_size}x{k_size} ({k_type})",
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=2.0,
                markersize=6,
            )

        if not np.isnan(map_best_model_1x1):
            ax.axhline(
                map_best_model_1x1,
                color="black",
                linestyle=":",
                linewidth=1.3,
                label=f"Best 1x1 ({label_best_model_1x1}): {map_best_model_1x1:.4f}",
            )
        ax.axhline(baseline_map, color="crimson", linestyle=":", linewidth=1.3, label=f"Baseline ({baseline_map:.4f})")

        ax.set_xlabel("beta (spatial diffusion spread)", fontsize=10)
        ax.set_ylabel("Macro-mAP", fontsize=10)
        ax.set_title(
            f"Spatial Kernel Sensitivity ({ref_row['family']}, α={ref_row['alpha']:g}, γ={ref_row['gamma']:g})",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best", fontsize=8.5)

    # Subplot 2: Per-class ΔAP of Best Spatial Kernel vs 1x1 Trace Reference
    ax_bar = axs_flat[len(families)]
    for unused_ax in axs_flat[len(families) + 1:]:
        unused_ax.axis("off")

    all_summary = pd.concat(df_summaries, ignore_index=True)
    best_kernel_row = all_summary.sort_values(["ap", "kernel_size"], ascending=[False, True]).iloc[0]
    best_kernel_df = df[df["run_dir"] == best_kernel_row["run_dir"]][["class_name", "ap"]].rename(columns={"ap": "ap_kernel"})

    if not ref_1x1_df.empty:
        ref_class_df = ref_1x1_df.groupby("class_name", as_index=False)["ap"].mean().rename(columns={"ap": "ap_1x1"})
        comp_df = best_kernel_df.merge(ref_class_df, on="class_name", how="inner")
        comp_df["delta_vs_1x1"] = comp_df["ap_kernel"] - comp_df["ap_1x1"]
        comp_df = comp_df.sort_values("delta_vs_1x1", ascending=True)

        colors = ["seagreen" if val >= 0 else "crimson" for val in comp_df["delta_vs_1x1"]]
        bars = ax_bar.barh(comp_df["class_name"], comp_df["delta_vs_1x1"], color=colors)
        ax_bar.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax_bar.bar_label(bars, fmt="%+.4f", padding=4, fontsize=8)
        max_abs = max(comp_df["delta_vs_1x1"].abs().max() * 1.3, 0.005)
        ax_bar.set_xlim(-max_abs, max_abs)
        ax_bar.set_xlabel("ΔAP (Best Spatial Kernel − 1x1 Trace)")
        ax_bar.set_title(
            f"Per-Class Impact ({best_kernel_row['family']}): K={int(best_kernel_row['kernel_size'])}x{int(best_kernel_row['kernel_size'])} "
            f"{best_kernel_row['kernel_type']} (β={best_kernel_row['beta']:g}) vs 1x1",
            fontsize=11,
            fontweight="bold",
        )
        ax_bar.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax_bar.axis("off")

    fig.suptitle("Spatial Eligibility Trace Diffusion Ablation", fontsize=14, fontweight="bold")
    save_path = os.path.join(output_dir, "ablation_spatial_kernel.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

def ensure_temporal_debug_jsons(
    df: pd.DataFrame,
    debug_root_dir: Path = Path("temporal_debug_best_models"),
    debug_clip_idx: int = -1,
    gpu_id: int = 1,
    max_clips: int | None = None,
) -> dict[str, tuple[str, Path]]:
    """
    Find the Baseline and the best run (highest macro-mAP) for each patch trace family.
    For each model, if `clip_trace_debug.json` already exists, skip evaluation completely;
    otherwise launch `evals/ego4d_sam3.py` using the exact Hydra config of that winning run.

    Returns
    -------
    dict[str, tuple[str, Path]]
        Mapping `family -> (winning_label, path_to_clip_trace_debug_json)`.
    """
    target_families = [
        "baseline",
        "patch_linear",
        "patch_quadratic",
        "patch_cosine_similarity",
    ]

    # Compute macro-mAP per individual run to select the exact winner of each family
    run_summary = (
        df[df["family"].isin(target_families)]
        .groupby(["run_dir", "family", "label"], as_index=False)["ap"]
        .mean()
    )

    resolved_jsons: dict[str, tuple[str, Path]] = {}

    for fam in target_families:
        fam_runs = run_summary[run_summary["family"] == fam]
        if fam_runs.empty:
            raise ValueError(f"No runs found in DataFrame for family '{fam}'.")

        best_row = fam_runs.sort_values(by="ap", ascending=False).iloc[0]
        best_label = str(best_row["label"])
        orig_run_dir = Path(best_row["run_dir"])

        target_dir = debug_root_dir / fam
        debug_json_path = target_dir / "clip_trace_debug.json"
        label_marker_path = target_dir / "winning_model_label.txt"

        # Cache hit ONLY if both JSON exists and it belongs to the exact current winning label
        if (
            debug_json_path.exists()
            and label_marker_path.exists()
            and label_marker_path.read_text(encoding="utf-8").strip() == best_label
        ):
            print(f"[CACHE HIT] Skipping '{fam}' ({best_label}) -> found {debug_json_path}")
            resolved_jsons[fam] = (best_label, debug_json_path)
            continue

        # Read the winning run's original .hydra/config.yaml to mirror its exact parameters
        orig_cfg_path = orig_run_dir / ".hydra" / "config.yaml"
        with open(orig_cfg_path, "r", encoding="utf-8") as f:
            orig_cfg = yaml.safe_load(f)

        traces_cfg = orig_cfg.get("traces", {})

        # Build CLI overrides (`++` adds the key if absent or overrides it if already present)
        cmd = [
            sys.executable,
            "evals/ego4d_sam3.py",
            f"resume_from={orig_cfg['resume_from']}",
            f"batch_size={orig_cfg.get('batch_size', 4)}",
            f"num_workers={orig_cfg.get('num_workers', 4)}",
            f"++backbone_chunk_size={orig_cfg.get('backbone_chunk_size', 16)}",
            f"++debug_clip_idx={debug_clip_idx}",
            f"hydra.run.dir={target_dir.as_posix()}",
            f"traces.with_traces={traces_cfg.get('with_traces', False)}",
        ]

        if traces_cfg.get("with_traces", False):
            cmd.extend([
                f"traces.is_traces_at_patch_level={traces_cfg.get('is_traces_at_patch_level', True)}",
                f"++traces.traces_after_softmax={traces_cfg.get('traces_after_softmax', True)}",
                f"traces.decay_traces={traces_cfg['decay_traces']}",
                f"traces.alpha_traces={traces_cfg['alpha_traces']}",
                f"traces.gamma_traces={traces_cfg['gamma_traces']}",
                f"++traces.kernel_size_traces={traces_cfg.get('kernel_size_traces', 1)}",
                f"++traces.kernel_type_traces={traces_cfg.get('kernel_type_traces', 'gaussian')}",
                f"++traces.beta_traces={traces_cfg.get('beta_traces', 0.0)}",
            ])
            if traces_cfg.get("size_sliding_window_past_embeddings") is not None:
                cmd.append(
                    f"traces.size_sliding_window_past_embeddings={traces_cfg['size_sliding_window_past_embeddings']}"
                )
            if traces_cfg.get("fill_past_embeddings_every") is not None:
                cmd.append(
                    f"traces.fill_past_embeddings_every={traces_cfg['fill_past_embeddings_every']}"
                )

        if max_clips is not None:
            cmd.append(f"++max_clips={max_clips}")

        env = os.environ.copy()
        env["PYTHONPATH"] = "."
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        print(f"[RUNNING] Generating temporal debug JSON for '{fam}' ({best_label})...")
        subprocess.run(cmd, env=env, check=True)
        label_marker_path.write_text(best_label, encoding="utf-8")

        resolved_jsons[fam] = (best_label, debug_json_path)

    return resolved_jsons


def temporal_ap_curve_of_objects(
    df: pd.DataFrame,
    output_dir: Path = Path("plots"),
    debug_root_dir: Path = Path("temporal_debug_best_models"),
    objects_to_track: list = ["hand", "phone", "bag"],
    debug_clip_idx: int = -1,
    gpu_id: int = 1,
    max_clips: int | None = None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    valid_classes = sorted(set(df["class_name"]))
    
    if not set(objects_to_track) <= set(valid_classes):
        raise ValueError(
            f"The parameter 'objects_to_track' must contain valid dataset class names. "
            f"Passed: {objects_to_track}, valid classes: {valid_classes}"
        )
    
    # Ensure all 4 debug JSONs exist (run eval only for missing ones)
    json_map = ensure_temporal_debug_jsons(
        df=df,
        debug_root_dir=debug_root_dir,
        debug_clip_idx=debug_clip_idx,
        gpu_id=gpu_id,
        max_clips=max_clips,
    )

    _, base_json_path = json_map["baseline"]
    with open(base_json_path, "r", encoding="utf-8") as f:
        base_data = json.load(f)

    available_classes = sorted(base_data.keys())

    # Ordered intersection between requested objects and objects actually annotated in this clip
    tracked_objects = [obj for obj in objects_to_track if obj in base_data]
    missing_objects = [obj for obj in objects_to_track if obj not in base_data]

    if not tracked_objects:
        raise ValueError(
            f"None of the requested objects {objects_to_track} are present in the debug clip. "
            f"Available classes in this clip: {available_classes}"
        )

    if missing_objects:
        print(
            f"[INFO] Skipping {missing_objects} (not annotated in this clip). "
            f"Plotting intersection: {tracked_objects}"
        )

    patch_families = ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]
    family_colors = {
        "patch_linear": "#0d9488",
        "patch_quadratic": "#2563eb",
        "patch_cosine_similarity": "#7c3aed",
    }

    n_rows = len(patch_families)
    n_cols = len(tracked_objects)

    fig, axs = plt.subplots(
        n_rows,
        n_cols,
        figsize=(6.5 * n_cols, 3.6 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    for row_idx, fam in enumerate(patch_families):
        fam_label, fam_json_path = json_map[fam]
        with open(fam_json_path, "r", encoding="utf-8") as f:
            fam_data = json.load(f)

        color = family_colors[fam]

        for col_idx, cls_name in enumerate(tracked_objects):
            ax = axs[row_idx, col_idx]

            frames = np.array(base_data[cls_name]["frames"], dtype=int)
            base_ap = np.array(base_data[cls_name]["frame_aps"], dtype=float)
            trace_ap = np.array(fam_data[cls_name]["frame_aps"], dtype=float)

            ax.plot(
                frames,
                base_ap,
                label="Baseline (no traces)",
                color="#64748b",
                linestyle="--",
                linewidth=1.5,
            )
            ax.plot(
                frames,
                trace_ap,
                label=fam_label,
                color=color,
                linewidth=2.0,
            )
            ax.fill_between(
                frames,
                base_ap,
                trace_ap,
                where=(trace_ap > base_ap),
                color=color,
                alpha=0.15,
                interpolate=True,
            )

            ax.set_ylim(-0.03, 1.05)
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.set_title(f"{cls_name} — {fam_label}", fontsize=10.5, fontweight="bold")

            if row_idx == n_rows - 1:
                ax.set_xlabel("Frame index (t)", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel("Frame-level AP", fontsize=10)

            ax.legend(loc="lower right", fontsize=8, frameon=True)

    clip_id = base_data[tracked_objects[0]]["clip_idx"]
    fig.suptitle(
        f"Frame-by-Frame AP Trajectory (Ego4D Clip #{clip_id}): Best Trace Models vs Baseline",
        fontsize=13,
        fontweight="bold",
    )

    object_str = "_".join(objects_to_track)
    save_path = os.path.join(output_dir, f"ap_temporal_curve_{object_str}.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_ROOT_PATH):
        raise ValueError(f"The path: {OUTPUT_ROOT_PATH} does not exist! Please be sure to run the experiments before running this script.")

    os.makedirs(PLOT_ROOT_PATH, exist_ok=True)

    df = load_results_df(from_output_root_path=OUTPUT_ROOT_PATH)
    df["variant"] = np.where(
        df["family"] == "baseline",
        "baseline",
        np.where(df["traces_after_softmax"] == True, "post", "logits_old"),
    )
    
    if SCALED_LOGITS_DIR.exists() and RUN_SCALED:
        df_scaled = load_results_df(from_output_root_path=SCALED_LOGITS_DIR)
        df_scaled["variant"] = "logits_scaled"
        df_scaled["run_dir"] = "logits_scaled/" + df_scaled["run_dir"].astype(str)
        df_scaled["label"] = df_scaled["label"].apply(
            lambda s: str(s).replace("[logits]", "[logits-thr]")
            if "[logits]" in str(s) else f"{s} [logits-thr]"
        )
        
        scaled_plot_dir = Path("plots/logits_scaled")
        os.makedirs(scaled_plot_dir, exist_ok=True)
        df_scaled_with_base = pd.concat(
            [df[df["family"] == "baseline"], df_scaled],
            ignore_index=True,
        )
        heatmap_hyperparameters_traces(
            df_scaled_with_base,
            output_dir=scaled_plot_dir,
            traces_after_softmax=False,
            kernel_size=1,
        )

        df_scaled_vs_post = pd.concat(
            [df[df["variant"].isin(["baseline", "post"])], df_scaled],
            ignore_index=True,
        )
        plot_logits_vs_softmax(df=df_scaled_vs_post, output_dir=scaled_plot_dir)
    # families = [
    #     "patch_linear",
    #     "patch_quadratic",
    #     "patch_cosine_similarity",
    #     "frame_linear",
    #     "frame_quadratic",
    #     "frame_cosine_similarity"
    # ]
    # for fam in families:
    #     global_mAP_by_family(df=df, output_dir=PLOT_ROOT_PATH, family=fam)

    # global_deltaAP(df=df, output_dir=PLOT_ROOT_PATH, margin_top=2)
    # global_deltaAP(df=df, output_dir=PLOT_ROOT_PATH, margin_top=5)

    # per_class_delta_ap(df=df, output_dir=PLOT_ROOT_PATH)
    # bar_chart_dynamic_objects_vs_static(df=df, output_dir=PLOT_ROOT_PATH)

    # heatmap_hyperparameters_traces(df=df, output_dir=PLOT_ROOT_PATH, traces_after_softmax=True, kernel_size=1)
    # plot_logits_vs_softmax(df=df, output_dir=PLOT_ROOT_PATH)
    plot_spatial_kernel_ablation(df=df, output_dir=PLOT_ROOT_PATH)

    # temporal_ap_curve_of_objects(
    #     df=df,
    #     output_dir=PLOT_ROOT_PATH,
    #     debug_root_dir=Path("temporal_debug_best_models"),
    #     objects_to_track=["hand", "phone","bag"],
    # )