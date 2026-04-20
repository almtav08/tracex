# Loading user's CSV data (provided in the chat) and performing Taguchi L16 analysis
# Multi-metric score built with Z-score normalization (higher is better for all metrics).
# For metrics where lower is better (mean_backward_move, mean_repeat_rate), we invert them before
# computing z-scores so that higher is better across the board.
# Then compute combined score as the mean of z-scores across all metrics, and perform Taguchi analysis:
# - mean combined score per level for each factor
# - best level per factor (max mean)
# - effect sizes (SS_between / SS_total %)
# - Pareto front (non-dominated runs) using original (non-normalized) metrics after ensuring higher-is-better

import pandas as pd
import numpy as np
from io import StringIO
from itertools import product

model = "sasrec"

# Read into DataFrame
df = pd.read_csv(f"testing/know_results.csv")

# Ensure numeric types
metric_cols = [
    "map"
]
df[metric_cols] = df[metric_cols].astype(float)

# Metrics where lower is better and need inversion:
lower_better = ["mean_backward_move", "mean_novelty"]

# Prepare normalized (Z-score) metrics where higher is better
z_df = pd.DataFrame(index=df.index)
for col in metric_cols:
    series = df[col].astype(float).copy()
    if col in lower_better:
        series = -series  # invert so higher is better
    # z-score (with ddof=0)
    z = (series - series.mean()) / series.std(ddof=0)
    z_df[f"z_{col}"] = z

# Combined score: mean of z-scores (equal weights)
z_df["score_combined"] = z_df.mean(axis=1)

# attach to original df
df2 = pd.concat([df, z_df], axis=1)

# Taguchi analysis: mean combined score per level for each factor
factors = [
    "lr",
    "bs",
    "mg",
    "ed",
]
level_means = {}
for f in factors:
    grp = (
        df2.groupby(f)["score_combined"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_score", "count": "n"})
    )
    # compute SS_between for effect size
    overall_mean = df2["score_combined"].mean()
    ss_between = sum(grp["n"] * (grp["mean_score"] - overall_mean) ** 2)
    ss_total = sum((df2["score_combined"] - overall_mean) ** 2)
    percent_explained = 100.0 * ss_between / ss_total if ss_total != 0 else np.nan
    grp["ss_between"] = ss_between
    grp["ss_total"] = ss_total
    grp["percent_explained"] = percent_explained
    level_means[f] = grp.sort_values(by="mean_score", ascending=False)

# Best level per factor
best_levels = {f: grp.iloc[0].to_dict() for f, grp in level_means.items()}

# Pareto front (non-dominated) using the original metrics normalized to [0,1] and ensuring higher-is-better
# Normalize each metric to [0,1] after inverting lower-better
norm_df = pd.DataFrame(index=df.index)
for col in metric_cols:
    arr = df[col].astype(float).copy()
    if col in lower_better:
        arr = -arr
    # min-max normalize
    denom = arr.max() - arr.min()
    if denom == 0:
        norm = np.ones_like(arr) * 0.5
    else:
        norm = (arr - arr.min()) / denom
    norm_df[col] = norm


# determine Pareto-optimal rows (maximize all normalized metrics)
def is_dominated(i, arr):
    # check if row i is dominated by any other row j
    for j in range(arr.shape[0]):
        if j == i:
            continue
        if np.all(arr[j] >= arr[i]) and np.any(arr[j] > arr[i]):
            return True
    return False


arr = norm_df.values
pareto_mask = np.array([not is_dominated(i, arr) for i in range(arr.shape[0])])
pareto_front = df2[pareto_mask].copy()

print(df2)

# Summary of level means per factor (show in printed tables)
for f, grp in level_means.items():
    print(f"Level means for factor: {f}", grp.reset_index(drop=True))

# Best levels summary
best_summary = pd.DataFrame(
    [
        {
            "factor": f,
            "best_level": d[f],
            "mean_score": d["mean_score"],
            "n": int(d["n"]),
            "percent_explained": d["percent_explained"],
        }
        for f, d in best_levels.items()
    ]
)
print("Best level per factor (Taguchi):")
print(best_summary)

# Show Pareto front table
print("Pareto-optimal runs:")
print(pareto_front.reset_index(drop=True))

# Also print a concise textual recommendation
recommendation = []
for f, d in best_levels.items():
    recommendation.append(
        f"{f} -> {d[f]} (mean_score={d['mean_score']:.4f}, n={int(d['n'])})"
    )
rec_text = " | ".join(recommendation)

print("=== RECOMMENDATION (best level per factor by combined Z-score) ===")
print(rec_text)
print("\nPareto-optimal run indices (0-based):", np.where(pareto_mask)[0].tolist())
print("Number of Pareto-optimal runs:", pareto_mask.sum())

# Save results
df2.to_csv(f"results/{model}_analysis_results_with_zscores.csv", index=False)
best_summary.to_csv(f"results/{model}_taguchi_best_levels.csv", index=False)
pareto_front.to_csv(f"results/{model}_pareto_front_runs.csv", index=False)

# Return objects for further inspection if needed
df2.head(3)
