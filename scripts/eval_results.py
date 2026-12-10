import os
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from collections import defaultdict
import json
import pandas as pd
from statistics import mean
from typing import Literal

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

def per_class_delta_ap(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:

    baseline_summary_df = (
        df[df["family"] == "baseline"].groupby(["run_dir", "class_name"], as_index=False, sort=False)["ap"]
        .mean()
        .rename(columns={"ap":"mAP_class"})
    )

    def find_best_models() -> list:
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

    best_models = find_best_models()

    sub_best = df[df["label"].isin(best_models)]
    max_abs_delta = sub_best["delta_ap"].abs().max()
    x_limit = max_abs_delta * 1.35

    fig, axs = plt.subplots(1, 3, figsize=(18, 7), constrained_layout=True)

    for ax_idx, label_best_model in enumerate(best_models):
        ax = axs[ax_idx]

        class_df = (
            df[df["label"] == label_best_model]
            .groupby(["class_name"], as_index=False, sort=False)["delta_ap"]
            .mean()
            .sort_values(by="delta_ap", ascending=True)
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


if __name__ == "__main__":
    if not os.path.exists(OUTPUT_ROOT_PATH):
        raise ValueError(f"The path: {OUTPUT_ROOT_PATH} does not exist! Please be sure to run the experiments before running this script.")

    os.makedirs(PLOT_ROOT_PATH, exist_ok=True)

    df = load_results_df(from_output_root_path=OUTPUT_ROOT_PATH)

    families = ["patch_linear", "patch_quadratic", "patch_cosine_similarity", "frame_linear", "frame_quadratic", "frame_cosine_similarity"]
    # for fam in families:
    #    global_mAP_by_family(df=df, output_dir=PLOT_ROOT_PATH, family=fam)

    # global_deltaAP(df=df, output_dir=PLOT_ROOT_PATH, margin_top=2)
    # global_deltaAP(df=df, output_dir=PLOT_ROOT_PATH, margin_top=5)

    per_class_delta_ap(df=df, output_dir=PLOT_ROOT_PATH)