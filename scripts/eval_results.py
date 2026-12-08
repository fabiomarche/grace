import os
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
from collections import defaultdict
import json
import pandas as pd
from statistics import mean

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

def global_mAP_by_label(df: pd.DataFrame, output_dir: Path = Path("plots")) -> None:
    
    summary_df = (
        df.groupby(["run_dir", "family", "label"], as_index=False, sort=False)["ap"]
        .mean()
        .rename(columns={"ap": "mAP_all"})
    )

    baseline_mAP = summary_df[summary_df["family"] == "baseline"]["mAP_all"].item()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(summary_df["label"], summary_df["mAP_all"], color="steelblue")
    ax.axhline(baseline_mAP, color="crimson", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline_mAP:.4f})")

    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)

    ax.set_ylabel("mAP (all active classes)")
    ax.set_title("Global mAP: Baseline vs Eligibility Traces")
    ax.set_ylim(0, 1.0)
    plt.xticks(rotation=25, ha="right")
    ax.legend()
    plt.tight_layout()

    save_path = os.path.join(output_dir, "global_map.png")
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    if not os.path.exists(OUTPUT_ROOT_PATH):
        raise ValueError(f"The path: {OUTPUT_ROOT_PATH} does not exist! Please be sure to run the experiments before running this script.")

    os.makedirs(PLOT_ROOT_PATH, exist_ok=True)

    df = load_results_df(from_output_root_path=OUTPUT_ROOT_PATH)

    global_mAP_by_label(df=df, output_dir=PLOT_ROOT_PATH)