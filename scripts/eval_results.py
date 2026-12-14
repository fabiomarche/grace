import os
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

OUTPUT_ROOT_PATH = Path("outputs")
PLOT_ROOT_PATH = Path("plots")

def load_results_df(from_output_root_path: Path = Path("outputs")) -> pd.DataFrame:
    rows = []
    
    for output_json in from_output_root_path.rglob("latent_class_mapping.json"):
        config_path = output_json.parent / ".hydra" / "config.yaml"

        with open(config_path, "r", encoding="utf-8") as file:
            traces_config = yaml.safe_load(file)["traces"]

        with open(output_json, "r", encoding="utf-8") as file:
            json_data = json.load(file)

        with_traces = bool(traces_config["with_traces"])
        if not with_traces:
            family = "baseline"
            label = "Baseline (no traces)"
            alpha = gamma = window = fill_every = None
        else:
            level = "patch" if traces_config["is_traces_at_patch_level"] else "frame"
            decay = traces_config["decay_traces"]
            family = f"{level}_{decay}"
            alpha = float(traces_config["alpha_traces"])
            gamma = float(traces_config["gamma_traces"])
            window = int(traces_config["size_sliding_window_past_embeddings"]) if decay == "cosine_similarity" else None
            fill_every = int(traces_config["fill_past_embeddings_every"]) if decay == "cosine_similarity" else None
            label = f"{family} (α={alpha}, γ={gamma})"

            if window is not None:
                label += f" [W={window}, s={fill_every}]"

        for class_name, info in json_data.items():
            top5_aps = [item["ap"] for item in info["top5_concepts"]]
            rows.append({
                "run_dir": str(output_json.parent),
                "family": family,
                "label": label,
                "with_traces": with_traces,
                "alpha": alpha,
                "gamma": gamma,
                "window": window,
                "fill_every": fill_every,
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
    base = df[df["family"] == "baseline"][["class_name", "ap", "best_concept"]].rename(
        columns={"ap": "ap_baseline", "best_concept": "best_concept_baseline"}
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
    family: Literal["patch_linear", "patch_quadratic", "patch_cosine_similarity", "frame_linear", "frame_quadratic", "frame_cosine_similarity"] = "patch_linear"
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
        

def heatmap_hyperparameters_traces(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:
    families = ["patch_linear", "patch_quadratic", "patch_cosine_similarity"]
    baseline_map = df[df["family"] == "baseline"]["ap"].mean()

    run_summary = (
        df[df["family"].isin(families)]
        .groupby(["run_dir", "family", "alpha", "gamma"], as_index=False)["ap"]
        .mean()
    )

    # Global color scale bounds across all three families for fair visual comparison
    vmin = run_summary["ap"].min()
    vmax = run_summary["ap"].max()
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

    # Shared colorbar anchored to the right of the three subplots
    cbar = fig.colorbar(im, ax=axs, shrink=0.88, pad=0.02)
    cbar.set_label(f"Macro-mAP (Baseline = {baseline_map:.4f})", fontsize=10)

    fig.suptitle(
        "Hyperparameter Sensitivity (α × γ): Patch-Level Eligibility Traces",
        fontsize=14,
        fontweight="bold",
    )

    save_path = os.path.join(output_dir, "heatmap_hyperparameters_patch_models.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

import json
import os
from pathlib import Path
import subprocess
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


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

        # Cache check: if the JSON is already on disk, do NOT run evals/ego4d_sam3.py
        if debug_json_path.exists():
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
                f"traces.decay_traces={traces_cfg['decay_traces']}",
                f"traces.alpha_traces={traces_cfg['alpha_traces']}",
                f"traces.gamma_traces={traces_cfg['gamma_traces']}",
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

    families = ["patch_linear", "patch_quadratic", "patch_cosine_similarity", "frame_linear", "frame_quadratic", "frame_cosine_similarity"]
    # for fam in families:
    #     global_mAP_by_family(df=df, output_dir=PLOT_ROOT_PATH, family=fam)

    # global_deltaAP(df=df, output_dir=PLOT_ROOT_PATH, margin_top=2)
    # global_deltaAP(df=df, output_dir=PLOT_ROOT_PATH, margin_top=5)

    # per_class_delta_ap(df=df, output_dir=PLOT_ROOT_PATH)

    # bar_chart_dynamic_objects_vs_static(df=df, output_dir=PLOT_ROOT_PATH)

    # heatmap_hyperparameters_traces(df=df, output_dir=PLOT_ROOT_PATH)

    temporal_ap_curve_of_objects(
        df=df,
        output_dir=PLOT_ROOT_PATH,
        debug_root_dir=Path("temporal_debug_best_models"),
        objects_to_track=["hand", "phone","bag"],
    )