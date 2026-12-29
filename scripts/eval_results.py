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
from matplotlib.lines import Line2D

OUTPUT_ROOT_PATH = Path("outputs")
PLOT_ROOT_PATH = Path("plots")
SCALED_LOGITS_DIR = Path("outputs_logits_scaled")
RUN_SCALED = False

DYNAMIC_OBJECTS = {"hand", "phone", "bag", "leash", "ring", "rope", "face", "dog", "mower"}

def _grouped_delta_legend_handles() -> list[Patch]:
    return [
        Patch(facecolor="seagreen", label="ΔAP ≥ 0 (gain)"),
        Patch(facecolor="crimson", label="ΔAP < 0 (drop)"),
        Patch(facecolor="#e0f2fe", edgecolor="#93c5fd", linewidth=0.8, label="Dynamic class"),
        Patch(facecolor="#fef3c7", edgecolor="#fcd34d", linewidth=0.8, label="Static class"),
    ]


def _draw_grouped_delta_bars(
    ax: plt.Axes,
    comp_df: pd.DataFrame,
    delta_col: str,
    x_limit: float,
    xlabel: str,
    title: str,
) -> None:
    if comp_df.empty:
        ax.axis("off")
        return

    plot_df = comp_df.copy()
    plot_df["is_dynamic"] = plot_df["class_name"].isin(DYNAMIC_OBJECTS)
    plot_df = plot_df.sort_values(
        ["is_dynamic", delta_col],
        ascending=[True, True],
    ).reset_index(drop=True)

    n_static = int((~plot_df["is_dynamic"]).sum())
    n_dynamic = int(plot_df["is_dynamic"].sum())
    gap = 0.9

    if n_static > 0 and n_dynamic > 0:
        y_static = np.arange(n_static, dtype=float)
        y_dynamic = n_static + gap + np.arange(n_dynamic, dtype=float)
        y = np.concatenate([y_static, y_dynamic])
        y_sep = (y_static[-1] + y_dynamic[0]) / 2.0
        y_bot, y_top = -0.65, y_dynamic[-1] + 0.65

        ax.axhspan(y_bot, y_sep, facecolor="#fef3c7", alpha=0.55, zorder=0)
        ax.axhspan(y_sep, y_top, facecolor="#e0f2fe", alpha=0.55, zorder=0)
        ax.axhline(y_sep, color="#64748b", linestyle="-", linewidth=0.9, alpha=0.8, zorder=1)
        ax.text(
            0.012, y_sep + 0.08, "▲ DYNAMIC",
            transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1", zorder=2,
        )
        ax.text(
            0.012, y_sep - 0.08, "▼ STATIC",
            transform=ax.get_yaxis_transform(),
            ha="left", va="top", fontsize=7.5, fontweight="bold", color="#b45309", zorder=2,
        )
    elif n_dynamic > 0:
        y = np.arange(n_dynamic, dtype=float)
        y_bot, y_top = -0.65, y[-1] + 0.65
        ax.axhspan(y_bot, y_top, facecolor="#e0f2fe", alpha=0.55, zorder=0)
    else:
        y = np.arange(n_static, dtype=float)
        y_bot, y_top = -0.65, y[-1] + 0.65
        ax.axhspan(y_bot, y_top, facecolor="#fef3c7", alpha=0.55, zorder=0)

    bar_colors = ["seagreen" if val >= 0 else "crimson" for val in plot_df[delta_col]]
    bars = ax.barh(y, plot_df[delta_col], height=0.76, color=bar_colors, zorder=3)

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=2)
    ax.bar_label(bars, fmt="%+.4f", padding=4, fontsize=8, zorder=4)
    ax.set_yticks(y, labels=plot_df["class_name"])
    ax.set_xlim(-x_limit, x_limit)
    ax.set_ylim(y_bot, y_top)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9.2, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=1)


def _format_group_means(df_cls: pd.DataFrame, delta_col: str) -> str:
    is_dyn = df_cls["class_name"].isin(DYNAMIC_OBJECTS)
    dyn_mean = df_cls.loc[is_dyn, delta_col].mean()
    sta_mean = df_cls.loc[~is_dyn, delta_col].mean()
    dyn_str = f"{dyn_mean:+.4f}" if pd.notna(dyn_mean) else "n/a"
    sta_str = f"{sta_mean:+.4f}" if pd.notna(sta_mean) else "n/a"
    return f"mean Δ: Dyn={dyn_str} | Stat={sta_str}"

def attach_baseline_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(
        columns=[
            "ap_baseline", "best_concept_baseline",
            "top1_ap_baseline", "mean_top2-5_baseline",
            "delta_ap", "delta_ap_top1", "delta_map_runners",
            "same_best_concept",
        ],
        errors="ignore",
    )
    base_rows = df[df["family"] == "baseline"]
    if base_rows.empty:
        raise ValueError("No 'baseline' run found among the loaded phases: unable to calculate delta_ap.")

    base = (
        base_rows[["class_name", "ap", "best_concept", "top1_ap", "mean_top2-5"]]
        .drop_duplicates(subset=["class_name"])
        .rename(columns={"ap": "ap_baseline", "best_concept": "best_concept_baseline", "top1_ap":"top1_ap_baseline", "mean_top2-5": "mean_top2-5_baseline"})
    )
    df = df.merge(base, on="class_name", how="left")
    df["delta_ap"] = df["ap"] - df["ap_baseline"]

    df["delta_ap_top1"] = df["top1_ap"] - df["top1_ap_baseline"]
    df["delta_map_runners"] = df["mean_top2-5"] - df["mean_top2-5_baseline"]

    df["same_best_concept"] = df["best_concept"] == df["best_concept_baseline"]
    return df


def load_results_df(
    from_output_root_path: Path = Path("outputs"),
    phase: str | None = None,
    attach_baseline: bool = True,
) -> pd.DataFrame:
    rows = []

    for output_json in sorted(from_output_root_path.rglob("latent_class_mapping.json")):
        config_path = output_json.parent / ".hydra" / "config.yaml"
        if not config_path.exists():
            print(f"[WARN] config.yaml missing in {output_json.parent}, skipping.")
            continue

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
            with_ca = False
            ca_mode = None
            ca_window_size = None
            ca_temperature = None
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

            with_ca = bool(traces_config.get("with_cross_attention", False))
            ca_mode = str(traces_config.get("cross_attn_mode", "local")) if with_ca else None
            ca_window_size = int(traces_config.get("cross_attn_window_size", 1)) if with_ca else None
            ca_temperature = float(traces_config.get("cross_attn_temperature", 0.05)) if with_ca else None

            label = f"{family} (α={alpha:g}, γ={gamma:g})"
            if window is not None:
                label += f" [W={window}, s={fill_every}]"
            if not traces_after_softmax:
                label += " [logits]"
            if level == "patch" and kernel_size > 1:
                label += f" [K={kernel_size}x{kernel_size} {kernel_type}, β={beta:g}]"
            if level == "patch" and with_ca:
                label_window_size = f"K={ca_window_size}x{ca_window_size}, " if ca_mode != "full" else ""
                label += f" [CA: M={ca_mode}, {label_window_size}τ={ca_temperature:g}]"

        phase_tag = phase or from_output_root_path.name
        for class_name, info in json_data.items():
            top5_aps = [item["ap"] for item in info["top5_concepts"]]
            rows.append({
                "phase": phase_tag,
                "run_dir": f"{phase_tag}/{output_json.parent}",
                "raw_run_dir": str(output_json.parent),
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
                "with_ca": with_ca,
                "ca_mode": ca_mode,
                "ca_window_size": ca_window_size,
                "ca_temperature": ca_temperature,
                "class_name": class_name,
                "ap": info["ap"],
                "best_concept": info["best_concept"],
                "top5_concepts": [item["concept"] for item in info["top5_concepts"]],
                "top1_ap": top5_aps[0],
                "top2_ap": top5_aps[1],
                "mean_top2-5": mean(top5_aps[1:]),
                "margin_top2": top5_aps[0] - top5_aps[1],
                "margin_top5": top5_aps[0] - mean(top5_aps[1:]),
                "num_frames": info["num_frames"],
            })

    df = pd.DataFrame(rows)
    if df.empty or not attach_baseline:
        return df
    return attach_baseline_metrics(df)


def load_experiment_phases(
    phase_dirs: dict[str, Path],
    enabled_phases: list[str],
) -> pd.DataFrame:
    dfs = []
    for phase in enabled_phases:
        pdir = phase_dirs.get(phase)
        if pdir is None or not pdir.exists():
            print(f"[INFO] Skipping phase '{phase}': path {pdir} does not exist.")
            continue

        df_p = load_results_df(from_output_root_path=pdir, phase=phase, attach_baseline=False)
        if df_p.empty:
            print(f"[INFO] Skipping phase '{phase}': no runs found in {pdir}.")
            continue

        if phase == "logits_scaled":
            df_p["label"] = df_p["label"].apply(
                lambda s: str(s).replace("[logits]", "[logits-thr]")
                if "[logits]" in str(s) else f"{s} [logits-thr]"
            )

        df_p["variant"] = np.where(
            df_p["family"] == "baseline",
            "baseline",
            np.where(
                phase == "logits_scaled",
                "logits_scaled",
                np.where(
                    df_p["with_ca"],
                    np.where(df_p["kernel_size"] > 1, "hybrid_ca", "cross_attention"),
                    np.where(df_p["traces_after_softmax"], "post", "logits_old"),
                ),
            ),
        )
        dfs.append(df_p)

    if not dfs:
        raise ValueError("No results loaded from any of the active phases.")

    df_all = pd.concat(dfs, ignore_index=True)

    base_df = df_all[df_all["family"] == "baseline"]
    if base_df.empty:
        raise ValueError("No 'baseline' run found in the active phases.")

    base_by_phase = base_df.groupby("phase")["ap"].mean()
    canonical_phase = next(p for p in enabled_phases if p in base_by_phase.index)
    if len(base_by_phase) > 1:
        spread = base_by_phase.max() - base_by_phase.min()
        if spread > 1e-4:
            print(f"[WARN] Baseline mAP differs between phases ({base_by_phase.to_dict()}); using '{canonical_phase}'.")
        else:
            print(f"[INFO] Consistent duplicate baseline between {list(base_by_phase.index)}; keeping only '{canonical_phase}'.")

    df_all = df_all[(df_all["family"] != "baseline") | (df_all["phase"] == canonical_phase)].copy()
    return attach_baseline_metrics(df_all)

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
    y = np.arange(len(summary_df))
    bars = ax.barh(y, summary_df["mAP_all"], color=colors)
    ax.axvline(baseline_mAP, color="crimson", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_mAP:.4f})")

    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)

    ax.set_xlabel("mAP (all active classes)")
    ax.set_title(f"Global mAP: Eligibility traces: {family} vs Baseline")
    ax.set_xlim(min(scores) - 0.01, max(scores) + 0.01)
    ax.set_yticks(y, labels=summary_df["label"])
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
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5, framealpha=0.92)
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
        if summary_df.empty:
            continue
        best_models.append(summary_df.iloc[0]["label"])

    return best_models

def per_class_delta_ap(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:

    best_models = find_best_models(df=df)

    if not best_models:
        print("[INFO] Skipping per_class_delta_ap: no patch models found.")
        return

    per_model_dfs = []
    for label_best_model in best_models:
        class_df = (
            df[df["label"] == label_best_model]
            .groupby(["class_name"], as_index=False, sort=False)["delta_ap"]
            .mean()
        )
        per_model_dfs.append((label_best_model, class_df))

    max_abs_delta = max(c["delta_ap"].abs().max() for _, c in per_model_dfs)
    x_limit = max(max_abs_delta * 1.38, 0.005)

    fig, axs = plt.subplots(1, len(per_model_dfs), figsize=(6.5 * len(per_model_dfs), 7.6), constrained_layout=True)
    axs = np.atleast_1d(axs)

    for ax, (label_best_model, class_df) in zip(axs, per_model_dfs):
        short_title = label_best_model.replace(" (", "\n(")
        title = f"{short_title}\n{_format_group_means(class_df, 'delta_ap')}"
        _draw_grouped_delta_bars(
            ax=ax,
            comp_df=class_df,
            delta_col="delta_ap",
            x_limit=x_limit,
            xlabel="ΔAP (AP_traces − AP_baseline)",
            title=title,
        )

    fig.suptitle("Per-Class ΔAP: Best Patch-Level Configurations vs Baseline", fontsize=14, fontweight="bold")
    fig.legend(
        handles=_grouped_delta_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        fontsize=9,
        frameon=True,
    )

    save_path = os.path.join(output_dir, "per_class_delta_ap.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def bar_chart_dynamic_objects_vs_static(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:
    best_models = find_best_models(df=df)

    fig, axs = plt.subplots(1, len(best_models), figsize=(19,8), constrained_layout=True)
    axs = np.atleast_1d(axs)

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
        & (df["with_ca"] == False)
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
        
        if fam_df.empty:
            ax.set_title(f"{fam}\n(no runs)", fontsize=12, fontweight="bold")
            ax.axis("off")
            continue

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
    patch_1x1 = df[df["family"].str.startswith("patch_") & (df["kernel_size"] == 1) & (df["with_ca"] == False)]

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
    filtered_df = df[df["family"].str.startswith("patch_") & (df["traces_after_softmax"] == True) & (df["with_ca"] == False)]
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
        .groupby(["run_dir", "raw_run_dir", "family", "label"], as_index=False)["ap"]
        .mean()
    )

    resolved_jsons: dict[str, tuple[str, Path]] = {}

    for fam in target_families:
        fam_runs = run_summary[run_summary["family"] == fam]
        if fam_runs.empty:
            raise ValueError(f"No runs found in DataFrame for family '{fam}'.")

        best_row = fam_runs.sort_values(by="ap", ascending=False).iloc[0]
        best_label = str(best_row["label"])
        orig_run_dir = Path(best_row["raw_run_dir"])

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
                f"++traces.with_cross_attention={traces_cfg.get('with_cross_attention', False)}",
                f"++traces.cross_attn_mode={traces_cfg.get('cross_attn_mode', 'local')}",
                f"++traces.cross_attn_window_size={traces_cfg.get('cross_attn_window_size', 1)}",
                f"++traces.cross_attn_temperature={traces_cfg.get('cross_attn_temperature', 0.05)}",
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

def per_class_deltaAP_ca_vs_best_kernel(
    df: pd.DataFrame,
    output_dir: Path = Path("plots"),
    match_same_window: bool = False,
) -> None:
    
    filtered_df = df[
        (df["with_traces"] == True)
        & (df["family"].str.startswith("patch_"))
        & (df["traces_after_softmax"] == True)
    ].copy()

    # Best pure kernel runs (no CA)
    kernel_runs = (
        filtered_df[filtered_df["with_ca"] == False]
        .groupby(["run_dir", "family", "label", "kernel_size"], as_index=False)["ap"]
        .mean()
        .rename(columns={"ap": "mAP_all"})
        .sort_values("mAP_all", ascending=False)
    )
    if kernel_runs.empty:
        print("[INFO] Skipping class_deltaAP_ca_vs_best_kernel: no kernel runs found.")
        return

    # Pure CA runs only (exclude hybrid kernel_size > 1)
    ca_runs = filtered_df[
        (filtered_df["with_ca"] == True) & (filtered_df["kernel_size"] == 1)
    ].copy()
    if ca_runs.empty:
        print("[INFO] Skipping class_deltaAP_ca_vs_best_kernel: no pure CA runs found.")
        return

    ca_runs["ca_key"] = np.where(
        ca_runs["ca_mode"] == "full",
        "full",
        "local_"
        + ca_runs["ca_window_size"].astype("Int64").astype(str)
        + "x"
        + ca_runs["ca_window_size"].astype("Int64").astype(str),
    )

    best_ca_df = (
        ca_runs.groupby(
            ["run_dir", "family", "label", "ca_mode", "ca_window_size", "ca_key"],
            as_index=False,
            dropna=False,
        )["ap"]
        .mean()
        .rename(columns={"ap": "mAP_all"})
        .sort_values("mAP_all", ascending=False)
        .drop_duplicates(subset=["ca_key"], keep="first")
    )

    # Order panels cleanly: local_3x3, local_5x5, ..., full
    best_ca_df["_sort_key"] = np.where(
        best_ca_df["ca_mode"] == "full", 999, best_ca_df["ca_window_size"]
    )
    best_ca_df = best_ca_df.sort_values("_sort_key").reset_index(drop=True)

    global_best_k = kernel_runs.iloc[0]
    best_k_by_size = (
        kernel_runs.sort_values("mAP_all", ascending=False)
        .drop_duplicates(subset=["kernel_size"], keep="first")
        .set_index("kernel_size")
    )

    comparisons = []
    for _, ca_row in best_ca_df.iterrows():
        ca_win = int(ca_row["ca_window_size"]) if pd.notna(ca_row["ca_window_size"]) else None
        if match_same_window and ca_row["ca_mode"] != "full" and ca_win in best_k_by_size.index:
            k_row = best_k_by_size.loc[ca_win]
        else:
            k_row = global_best_k

        class_ca = (
            filtered_df[filtered_df["run_dir"] == ca_row["run_dir"]]
            .groupby("class_name", as_index=False)["ap"].mean()
            .rename(columns={"ap": "ap_ca"})
        )
        class_k = (
            filtered_df[filtered_df["run_dir"] == k_row["run_dir"]]
            .groupby("class_name", as_index=False)["ap"].mean()
            .rename(columns={"ap": "ap_kernel"})
        )
        comp = class_ca.merge(class_k, on="class_name", how="inner")
        comp["delta_ap_kernel"] = comp["ap_ca"] - comp["ap_kernel"]
        comparisons.append((ca_row, k_row, comp))

    max_abs = max(c["delta_ap_kernel"].abs().max() for _, _, c in comparisons)
    x_limit = max(max_abs * 1.38, 0.005)

    fig, axs = plt.subplots(1, len(comparisons), figsize=(6.8 * len(comparisons), 7.8), constrained_layout=True)
    axs = np.atleast_1d(axs)

    for ax, (ca_row, k_row, comp) in zip(axs, comparisons):
        ca_title = str(ca_row["label"]).replace(" [CA:", "\n[CA:")
        k_title = str(k_row["label"]).replace(" [K=", "\n[K=")
        title = (
            f"{ca_title} ({ca_row['mAP_all']:.4f})\n"
            f"vs {k_title} ({k_row['mAP_all']:.4f})\n"
            f"{_format_group_means(comp, 'delta_ap_kernel')}"
        )
        _draw_grouped_delta_bars(
            ax=ax,
            comp_df=comp,
            delta_col="delta_ap_kernel",
            x_limit=x_limit,
            xlabel="ΔAP (CA − Kernel)",
            title=title,
        )

    mode_str = "Same Receptive Field (global best for full)" if match_same_window else "vs Global Best Spatial Kernel"
    fig.suptitle(f"Per-Class ΔAP: Best Pure CA vs Kernel ({mode_str})", fontsize=13.5, fontweight="bold")
    fig.legend(
        handles=_grouped_delta_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=4,
        fontsize=9,
        frameon=True,
    )

    suffix = "matched" if match_same_window else "global"
    save_path = os.path.join(output_dir, f"per_class_delta_ap_ca_vs_kernel_{suffix}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def ca_explain_quadrant_plots(
    df: pd.DataFrame,
    output_dir: Path = Path("plots"),
) -> None:
    filtered_df = df[
        (df["with_traces"] == True)
        & (df["family"].str.startswith("patch_"))
        & (df["traces_after_softmax"] == True)
    ].copy()

    kernel_runs = (
        filtered_df[filtered_df["with_ca"] == False]
        .groupby(["run_dir", "family", "label", "kernel_size"], as_index=False)["ap"]
        .mean()
        .rename(columns={"ap": "mAP_all"})
        .sort_values("mAP_all", ascending=False)
    )
    ca_runs = filtered_df[
        (filtered_df["with_ca"] == True) & (filtered_df["kernel_size"] == 1)
    ].copy()

    if kernel_runs.empty or ca_runs.empty:
        print("[INFO] Skipping ca_explain_quadrant_plots: need both pure trace/kernel and pure CA runs.")
        return

    ca_runs["ca_key"] = np.where(
        ca_runs["ca_mode"] == "full",
        "full",
        "local_"
        + ca_runs["ca_window_size"].astype("Int64").astype(str)
        + "x"
        + ca_runs["ca_window_size"].astype("Int64").astype(str),
    )

    best_ca_df = (
        ca_runs.groupby(
            ["run_dir", "family", "label", "ca_mode", "ca_window_size", "ca_key"],
            as_index=False,
            dropna=False,
        )["ap"]
        .mean()
        .rename(columns={"ap": "mAP_all"})
        .sort_values("mAP_all", ascending=False)
        .drop_duplicates(subset=["ca_key"], keep="first")
    )
    best_ca_df["_sort_key"] = np.where(
        best_ca_df["ca_mode"] == "full", 999, best_ca_df["ca_window_size"]
    )
    best_ca_df = best_ca_df.sort_values("_sort_key").reset_index(drop=True)

    best_k_df = (
        kernel_runs.sort_values("mAP_all", ascending=False)
        .drop_duplicates(subset=["kernel_size"], keep="first")
        .sort_values("kernel_size")
        .reset_index(drop=True)
    )

    def _build_class_df(run_dir: str) -> pd.DataFrame:
        return (
            filtered_df[filtered_df["run_dir"] == run_dir]
            .groupby("class_name", as_index=False, sort=False)
            .agg(
                delta_top1=("delta_ap_top1", "mean"),
                delta_runners=("delta_map_runners", "mean"),
                base_top1=("top1_ap_baseline", "mean"),
                same_best=("same_best_concept", "all"),
            )
        )

    rows_data = [
        [(row, _build_class_df(row["run_dir"])) for _, row in best_ca_df.iterrows()],
        [(row, _build_class_df(row["run_dir"])) for _, row in best_k_df.iterrows()],
    ]
    all_cls_df = pd.concat([c for grp in rows_data for _, c in grp], ignore_index=True)

    lo = min(all_cls_df["delta_top1"].min(), all_cls_df["delta_runners"].min(), 0.0)
    hi = max(all_cls_df["delta_top1"].max(), all_cls_df["delta_runners"].max(), 0.0)
    pad = max(0.10 * (hi - lo), 0.01)
    lim_lo, lim_hi = lo - pad, hi + pad

    c_vmin = all_cls_df["base_top1"].min()
    c_vmax = min(1.0, max(all_cls_df["base_top1"].max(), c_vmin + 1e-4))
    cmap = plt.get_cmap("viridis")

    n_cols = max(len(best_ca_df), len(best_k_df))
    fig, axs = plt.subplots(
        2, n_cols, figsize=(5.8 * n_cols, 10.6), squeeze=False, constrained_layout=True
    )

    last_sc = None
    for row_idx, grp in enumerate(rows_data):
        for col_idx in range(n_cols):
            ax = axs[row_idx, col_idx]
            if col_idx >= len(grp):
                ax.axis("off")
                continue

            row, class_df = grp[col_idx]

            # Half-planes around y = x (Δmargin_top5 = 0)
            ax.fill_between([lim_lo, lim_hi], [lim_lo, lim_hi], lim_hi, color="#fee2e2", alpha=0.45, zorder=0)
            ax.fill_between([lim_lo, lim_hi], lim_lo, [lim_lo, lim_hi], color="#dbeafe", alpha=0.40, zorder=0)

            ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="crimson", linestyle="--", linewidth=1.3, zorder=1)
            ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=0.9, zorder=1)
            ax.axvline(0.0, color="#64748b", linestyle=":", linewidth=0.9, zorder=1)

            for same_flag, marker, size in [(True, "o", 68), (False, "X", 85)]:
                sub = class_df[class_df["same_best"] == same_flag]
                if sub.empty:
                    continue
                last_sc = ax.scatter(
                    sub["delta_top1"],
                    sub["delta_runners"],
                    c=sub["base_top1"],
                    cmap=cmap,
                    vmin=c_vmin,
                    vmax=c_vmax,
                    marker=marker,
                    s=size,
                    edgecolors="#1e293b",
                    linewidths=0.6,
                    zorder=3,
                )

            for _, pt in class_df.iterrows():
                ax.annotate(
                    pt["class_name"],
                    (pt["delta_top1"], pt["delta_runners"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7.2,
                    color="#0f172a",
                    zorder=4,
                )

            delta_margin = (class_df["delta_top1"] - class_df["delta_runners"]).mean()
            n_q4 = int((class_df["delta_runners"] > class_df["delta_top1"]).sum())
            n_flip = int((~class_df["same_best"]).sum())

            short_lbl = str(row["label"]).replace(" [CA:", "\n[CA:").replace(" [K=", "\n[K=")
            ax.set_title(
                f"{short_lbl} ({row['mAP_all']:.4f})\n"
                f"mean Δmargin={delta_margin:+.4f} | Q4={n_q4}/{len(class_df)} | flips={n_flip}",
                fontsize=8.6,
                fontweight="bold",
            )
            ax.text(
                0.03, 0.96, "Q4: runners gain more\n(flatter margin)",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=7.2, color="#991b1b", fontweight="bold",
            )
            ax.text(
                0.97, 0.04, "Q1: #1 gains more\n(sharper margin)",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.2, color="#1e40af", fontweight="bold",
            )
            ax.set_xlim(lim_lo, lim_hi)
            ax.set_ylim(lim_lo, lim_hi)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, linestyle=":", alpha=0.45, zorder=0)
            if row_idx == 1:
                ax.set_xlabel("ΔAP Top-1 concept (vs baseline)")
            if col_idx == 0:
                ax.set_ylabel("Δ mean AP runners #2–#5 (vs baseline)")

    if last_sc is not None:
        cbar = fig.colorbar(last_sc, ax=axs, shrink=0.72, pad=0.02)
        cbar.set_label("Baseline Top-1 AP (bright = near 1.0 ceiling)", fontsize=9.5)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#64748b", markeredgecolor="#1e293b", markersize=8, label="Same best_concept"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#64748b", markeredgecolor="#1e293b", markersize=8.5, label="Changed best_concept"),
        Line2D([0], [0], color="crimson", linestyle="--", linewidth=1.3, label="y = x (Δmargin_top5 = 0)"),
        Patch(facecolor="#dbeafe", edgecolor="#93c5fd", linewidth=0.8, label="Below y=x (sharper)"),
        Patch(facecolor="#fee2e2", edgecolor="#fca5a5", linewidth=0.8, label="Above y=x (flatter)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.47, -0.01),
        ncol=5,
        fontsize=8.8,
        frameon=True,
    )
    fig.suptitle(
        "Decomposing Top-5 Sharpness (Q1 vs Q4): ΔAP #1 vs ΔAP Runners #2–#5",
        fontsize=13.5,
        fontweight="bold",
    )

    save_path = os.path.join(output_dir, "ca_analysis_sharpness_q4_or_q1.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_q4_diagnostic(
    df: pd.DataFrame,
    classes: tuple[str, ...] = ("hand", "rope", "mat", "wood", "mower"),
) -> None:
    """Compact offline diagnostic: isolate CA vs (family, α, γ) and inspect Top-5 concept stability."""
    work = df[df["traces_after_softmax"] == True].copy()
    run_sum = (
        work.groupby(
            ["run_dir", "raw_run_dir", "family", "label", "with_traces",
             "with_ca", "ca_mode", "ca_window_size", "kernel_size", "alpha", "gamma"],
            as_index=False, dropna=False,
        )
        .agg(
            mAP=("ap", "mean"),
            delta_mAP=("delta_ap", "mean"),
            delta_top1=("delta_ap_top1", "mean"),
            delta_run=("delta_map_runners", "mean"),
            flips=("same_best_concept", lambda s: int((~s).sum())),
            n_cls=("class_name", "count"),
        )
    )
    run_sum["delta_margin"] = run_sum["delta_top1"] - run_sum["delta_run"]

    selected: list[tuple[str, pd.Series]] = []

    def _pick(tag: str, mask: pd.Series) -> pd.Series | None:
        sub = run_sum[mask].sort_values("mAP", ascending=False)
        if sub.empty:
            print(f"[SKIP] No run found for '{tag}'")
            return None
        row = sub.iloc[0]
        selected.append((tag, row))
        return row

    base_row = _pick("Baseline", run_sum["family"] == "baseline")
    if base_row is None:
        return

    pure_ca = (run_sum["with_ca"] == True) & (run_sum["kernel_size"] == 1)
    ca_full = _pick("CA_full", pure_ca & (run_sum["ca_mode"] == "full"))
    _pick("CA_loc5", pure_ca & (run_sum["ca_mode"] == "local") & (run_sum["ca_window_size"] == 5))

    if ca_full is not None:
        ref_fam = ca_full["family"]
        ref_a = float(ca_full["alpha"])
        ref_g = float(ca_full["gamma"])
        same_cfg = (
            (run_sum["with_traces"] == True)
            & (run_sum["with_ca"] == False)
            & (run_sum["family"] == ref_fam)
            & np.isclose(run_sum["alpha"].astype(float), ref_a, equal_nan=False)
            & np.isclose(run_sum["gamma"].astype(float), ref_g, equal_nan=False)
        )
        _pick(f"{ref_fam}_1x1", same_cfg & (run_sum["kernel_size"] == 1))
        _pick(f"{ref_fam}_bestK", same_cfg & (run_sum["kernel_size"] > 1))

    _pick("best_K5x5", (run_sum["with_traces"] == True) & (run_sum["with_ca"] == False) & (run_sum["kernel_size"] == 5))

    raw_jsons: dict[str, dict] = {}
    for tag, row in selected:
        jpath = Path(row["raw_run_dir"]) / "latent_class_mapping.json"
        if jpath.exists():
            with open(jpath, "r", encoding="utf-8") as f:
                raw_jsons[tag] = json.load(f)
        else:
            raw_jsons[tag] = {}

    base_sub = work[work["run_dir"] == base_row["run_dir"]].set_index("class_name")
    base_top5_ids = {c: [str(x) for x in r["top5_concepts"]] for c, r in base_sub.iterrows()}
    base_top1_id = {c: str(r["best_concept"]) for c, r in base_sub.iterrows()}

    print("\n=== 1) SUMMARY (CA vs controlled non-CA & best K=5x5) ===")
    print(f"{'Tag':<22} {'mAP':>6} {'ΔmAP':>7} {'Δmarg':>7} {'Q4':>5} {'flip':>5} {'b1∈T5':>6} {'ovlp':>5} | {'Label'}")
    print("-" * 110)
    for tag, row in selected:
        sub = work[work["run_dir"] == row["run_dir"]]
        n_q4 = int((sub["delta_map_runners"] > sub["delta_ap_top1"]).sum())
        n_b1_in_t5 = sum(
            base_top1_id[r["class_name"]] in [str(x) for x in r["top5_concepts"]]
            for _, r in sub.iterrows()
        )
        mean_ovlp = np.mean([
            len(set(base_top5_ids[r["class_name"]]) & set(str(x) for x in r["top5_concepts"]))
            for _, r in sub.iterrows()
        ])
        print(
            f"{tag:<22} {row['mAP']:6.4f} {row['delta_mAP']:+7.4f} {row['delta_margin']:+7.4f} "
            f"{n_q4:2d}/{int(row['n_cls']):<2d} {int(row['flips']):2d}/{int(row['n_cls']):<2d} "
            f"{n_b1_in_t5:2d}/{int(row['n_cls']):<2d} {mean_ovlp:4.2f}/5 | {row['label']}"
        )

    print("\n=== 2) TOP-5 CONCEPTS & APs (target classes) ===")
    for cls in classes:
        if cls not in base_top5_ids:
            continue
        b1 = base_top1_id[cls]
        b5 = set(base_top5_ids[cls])
        print(f"\n[{cls}] (baseline #1 = {b1}, baseline top1_ap = {base_sub.loc[cls, 'top1_ap']:.4f})")
        for tag, row in selected:
            sub_cls = work[(work["run_dir"] == row["run_dir"]) & (work["class_name"] == cls)]
            if sub_cls.empty:
                continue
            r = sub_cls.iloc[0]
            ids = [str(x) for x in r["top5_concepts"]]
            ovlp = len(b5 & set(ids))
            rank_str = f"#{ids.index(b1) + 1}" if b1 in ids else "OUT"
            if cls in raw_jsons.get(tag, {}):
                items = raw_jsons[tag][cls]["top5_concepts"]
                t5_str = "  ".join(f"{it['concept']}:{it['ap']:.3f}" for it in items)
            else:
                t5_str = "  ".join(ids)
            dm = r["delta_ap_top1"] - r["delta_map_runners"]
            print(
                f"  {tag:<20} Δ1={r['delta_ap_top1']:+.3f} Δr={r['delta_map_runners']:+.3f} Δm={dm:+.3f} "
                f"| b1={rank_str:<3} ovlp={ovlp}/5 | {t5_str}"
            )

    

if __name__ == "__main__":
    PHASE_DIRS = {
        "base": Path("outputs"),
        "logits_scaled": Path("outputs_logits_scaled"),
        "cross_attention": Path("outputs_cross_attention"),
    }

    # Scegli quali fasi caricare (es. ["cross_attention"], ["base", "cross_attention"], oppure tutte e 3)
    ENABLED_PHASES = ["base", "logits_scaled", "cross_attention"]

    PLOT_BASE = True
    PLOT_LOGITS_SCALED = True
    PLOT_CROSS_ATTENTION = True

    PLOT_ROOT_PATH.mkdir(parents=True, exist_ok=True)
    df_all = load_experiment_phases(PHASE_DIRS, ENABLED_PHASES)
    loaded_phases = set(df_all["phase"].unique())
    print(f"[INFO] Fasi caricate: {sorted(loaded_phases)} | Totale run: {df_all['run_dir'].nunique()}")

    base_only_df = df_all[df_all["family"] == "baseline"]

    # 1. Fase BASE (risultati storici 1x1, logits_old, kernel spaziali)
    if PLOT_BASE and "base" in loaded_phases:
        base_plot_dir = PLOT_ROOT_PATH / "base"
        base_plot_dir.mkdir(parents=True, exist_ok=True)

        df_base = df_all[df_all["phase"] == "base"]
        patch_and_frame = [
            "patch_linear", "patch_quadratic", "patch_cosine_similarity",
            "frame_linear", "frame_quadratic", "frame_cosine_similarity",
        ]
        for fam in [f for f in patch_and_frame if f in df_base["family"].unique()]:
            global_mAP_by_family(df=df_base, output_dir=base_plot_dir, family=fam)

        global_deltaAP(df=df_base, output_dir=base_plot_dir, margin_top=2)
        global_deltaAP(df=df_base, output_dir=base_plot_dir, margin_top=5)
        per_class_delta_ap(df=df_base, output_dir=base_plot_dir)
        bar_chart_dynamic_objects_vs_static(df=df_base, output_dir=base_plot_dir)
        heatmap_hyperparameters_traces(df=df_base, output_dir=base_plot_dir, traces_after_softmax=True, kernel_size=1)
        plot_logits_vs_softmax(df=df_base, output_dir=base_plot_dir)
        plot_spatial_kernel_ablation(df=df_base, output_dir=base_plot_dir)

    # 2. Fase LOGITS_SCALED (heatmap logits-thr + confronto con post-softmax di base)
    if PLOT_LOGITS_SCALED and "logits_scaled" in loaded_phases:
        scaled_plot_dir = PLOT_ROOT_PATH / "logits_scaled"
        scaled_plot_dir.mkdir(parents=True, exist_ok=True)

        df_scaled = df_all[df_all["phase"] == "logits_scaled"]
        df_scaled_with_base = pd.concat([base_only_df, df_scaled], ignore_index=True)
        heatmap_hyperparameters_traces(
            df_scaled_with_base,
            output_dir=scaled_plot_dir,
            traces_after_softmax=False,
            kernel_size=1,
        )

        # Confronta con post-softmax della fase base (se caricata), altrimenti solo baseline + logits_scaled
        df_scaled_vs_post = df_all[df_all["variant"].isin(["baseline", "post", "logits_scaled"])]
        plot_logits_vs_softmax(df=df_scaled_vs_post, output_dir=scaled_plot_dir)

    # 3. Fase CROSS_ATTENTION (confrontata con baseline + post 1x1 / K=3x3 / K=5x5 di base, senza logits)
    if PLOT_CROSS_ATTENTION and "cross_attention" in loaded_phases:
        ca_plot_dir = PLOT_ROOT_PATH / "cross_attention"
        ca_plot_dir.mkdir(parents=True, exist_ok=True)

        df_ca_plot = df_all[df_all["variant"].isin(["baseline", "post", "cross_attention", "hybrid_ca"])]
        print_q4_diagnostic(df=df_ca_plot)
        for fam in ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]:
            if fam in df_ca_plot["family"].unique():
                global_mAP_by_family(df=df_ca_plot, output_dir=ca_plot_dir, family=fam)

        global_deltaAP(df=df_ca_plot, output_dir=ca_plot_dir, margin_top=2)
        global_deltaAP(df=df_ca_plot, output_dir=ca_plot_dir, margin_top=5)
        per_class_deltaAP_ca_vs_best_kernel(df=df_ca_plot, output_dir=ca_plot_dir, match_same_window=False)
        per_class_deltaAP_ca_vs_best_kernel(df=df_ca_plot, output_dir=ca_plot_dir, match_same_window=True)
        ca_explain_quadrant_plots(df=df_ca_plot, output_dir=ca_plot_dir)

    # temporal_ap_curve_of_objects(...)  # lasciare commentato finché non aggiungi i 4 flag CA
