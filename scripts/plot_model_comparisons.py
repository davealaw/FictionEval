import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from pathlib import Path

def load_all_csvs(csv_files):
    dfs = []
    for csv_file in csv_files:
        model_name = Path(csv_file).stem.replace("evaluated_stories_", "")
        df = pd.read_csv(csv_file)
        df["model"] = model_name
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def plot_average_scores(df, output_dir):
    metrics = ["grammar", "engagement", "originality", "character"]
    avg_scores = df.groupby("model")[metrics].mean().reset_index()

    plt.figure(figsize=(10, 6))
    avg_scores_melted = avg_scores.melt(id_vars="model", value_vars=metrics, var_name="Metric", value_name="Score")
    sns.barplot(data=avg_scores_melted, x="model", y="Score", hue="Metric")
    plt.title("Average Evaluation Scores per Model")
    plt.ylim(0, 5)
    plt.ylabel("Average Score (1–5)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "model_comparison_barplot.png")
    plt.close()
    print(f"✅ Saved: {Path(output_dir) / 'model_comparison_barplot.png'}")

def plot_radar_charts(df, output_dir):
    import numpy as np

    metrics = ["grammar", "engagement", "originality", "character"]
    models = df["model"].unique()

    for model in models:
        df_model = df[df["model"] == model]
        avg_scores = [df_model[m].mean() for m in metrics]

        # Radar setup
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        avg_scores += avg_scores[:1]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.plot(angles, avg_scores, "o-", linewidth=2, label=model)
        ax.fill(angles, avg_scores, alpha=0.25)
        ax.set_thetagrids([a * 180 / np.pi for a in angles[:-1]], metrics)
        ax.set_ylim(0, 5)
        ax.set_title(f"Radar Chart - {model}", pad=20)
        plt.tight_layout()
        path = Path(output_dir) / f"{model}_radar.png"
        plt.savefig(path)
        plt.close()
        print(f"✅ Saved: {path}")

def main(csv_paths, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    df = load_all_csvs(csv_paths)
    plot_average_scores(df, output_dir)
    plot_radar_charts(df, output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot comparison of evaluated story scores across models.")
    parser.add_argument("--csvs", nargs="+", required=True, help="List of evaluated_stories_<model>.csv files")
    parser.add_argument("--output_dir", default="plots", help="Directory to save plots")
    args = parser.parse_args()

    main(args.csvs, args.output_dir)
