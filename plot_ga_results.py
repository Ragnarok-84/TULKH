"""
Plot convergence and experiment comparison for Pure GA timetabling runs.

Usage examples:
  python plot_ga_results.py --result-dir Result/Pure_GA_Timetabling_pop40_elite5_cx0p85_ox_mut0p75_mixed_tk3_seed42_base_ox_mixed

Outputs:
  - convergence_best.png
  - convergence_avg.png
  - summary_success_rate.png
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True, help="Folder chứa All_History.csv và Run_Summary.csv")
    parser.add_argument("--top-files", type=int, default=8, help="Số file vẽ trong biểu đồ hội tụ để tránh quá rối")
    args = parser.parse_args()

    hist_path = os.path.join(args.result_dir, "All_History.csv")
    summary_path = os.path.join(args.result_dir, "Run_Summary.csv")
    if not os.path.exists(hist_path):
        raise FileNotFoundError(f"Không thấy {hist_path}")

    hist = pd.read_csv(hist_path)
    out_dir = os.path.join(args.result_dir, "Plots")
    os.makedirs(out_dir, exist_ok=True)

    # Chọn một số file có nhiều thế hệ nhất để vẽ cho dễ nhìn
    counts = hist.groupby(["dataset", "file"])["generation"].max().reset_index()
    counts = counts.sort_values("generation", ascending=False).head(args.top_files)
    selected = set(zip(counts["dataset"], counts["file"]))
    sub = hist[hist.apply(lambda r: (r["dataset"], r["file"]) in selected, axis=1)]

    # Best fitness convergence
    plt.figure(figsize=(10, 6))
    for (dataset, fname), g in sub.groupby(["dataset", "file"]):
        g = g.sort_values("generation")
        label = f"{dataset}/{fname}"
        plt.plot(g["generation"], g["best_fitness"], label=label)
    plt.xlabel("Generation")
    plt.ylabel("Best fitness")
    plt.title("GA convergence - Best fitness")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "convergence_best.png"), dpi=200)
    plt.close()

    # Average fitness convergence
    plt.figure(figsize=(10, 6))
    for (dataset, fname), g in sub.groupby(["dataset", "file"]):
        g = g.sort_values("generation")
        label = f"{dataset}/{fname}"
        plt.plot(g["generation"], g["avg_fitness"], label=label)
    plt.xlabel("Generation")
    plt.ylabel("Average fitness")
    plt.title("GA convergence - Average fitness")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "convergence_avg.png"), dpi=200)
    plt.close()

    # Summary chart if available
    if os.path.exists(summary_path):
        sm = pd.read_csv(summary_path)
        sm["case"] = sm["dataset"].astype(str) + "/" + sm["file"].astype(str)
        sm = sm.sort_values("success_rate", ascending=False).head(20)
        plt.figure(figsize=(12, 6))
        plt.bar(sm["case"], sm["success_rate"] * 100)
        plt.xticks(rotation=75, ha="right")
        plt.ylabel("Success rate (%)")
        plt.title("Pure GA result by dataset file")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "summary_success_rate.png"), dpi=200)
        plt.close()

    print(f"Đã lưu hình trong: {out_dir}")


if __name__ == "__main__":
    main()
