"""Draws the pipeline architecture diagram (reports/figures/fig_architecture.png)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from . import config as C

BOXES = [
    ("1 Ingestion", "loadway_data.csv\nschema check", "#D9E2F3"),
    ("2 Cleaning", "dates, duplicates,\ninvalid values", "#D9E2F3"),
    ("3 Time split", "train / validation /\ntest (held out)", "#FCE4D6"),
    ("4 Features", "weight imputation,\nlogs, interactions,\none-hot (fit on train)", "#E2EFDA"),
    ("5 Modelling", "B1, B2 baselines\nRidge, GBM\ntime-series CV tuning", "#E2EFDA"),
    ("6 Evaluation", "MAPE, RMSE,\nwithin-15% rate,\ngroup-wise error", "#FFF2CC"),
    ("7 Reporting", "tables, figures,\nerror analysis", "#FFF2CC"),
]

def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); ax.set_xlim(0, 8.4); ax.set_ylim(0, 4.9); ax.axis("off")
    w, h, gap = 1.85, 1.35, 0.3
    ys = {0: 2.95, 1: 0.8}
    pos = {}
    for i in range(7):
        row, col = (0, i) if i < 4 else (1, 3 - (i - 4))      # row 2 runs right to left
        pos[i] = (0.05 + col * (w + gap), ys[row])
    for i, (t, d, col) in enumerate(BOXES):
        x, y = pos[i]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=col, ec="#333", lw=1.2))
        ax.text(x + w / 2, y + h - 0.25, t, ha="center", va="center", fontsize=10.5, fontweight="bold")
        ax.text(x + w / 2, y + 0.5, d, ha="center", va="center", fontsize=8.6)
    arrow = dict(arrowstyle="->", lw=1.6)
    for i in range(3):                       # row 1, left to right
        x, y = pos[i]; ax.annotate("", xy=(x + w + gap - 0.03, y + h / 2), xytext=(x + w + 0.03, y + h / 2), arrowprops=arrow)
    x, y = pos[3]; ax.annotate("", xy=(x + w / 2, ys[1] + h + 0.05), xytext=(x + w / 2, y - 0.05), arrowprops=arrow)
    for i in range(4, 6):                    # row 2, right to left
        x, y = pos[i]; ax.annotate("", xy=(pos[i + 1][0] + w + 0.03, y + h / 2), xytext=(x - 0.03, y + h / 2), arrowprops=arrow)
    x3, y3 = pos[2]
    ax.text(x3 + w / 2, y3 - 0.22, "test split reserved, not scored in Week 2", ha="center", fontsize=7.8, color="#C00000", style="italic")
    ax.text(4.2, 4.65, "LOADWAY fare prediction: pipeline architecture (run_pipeline.py)", ha="center", fontsize=11.5, fontweight="bold")
    plt.savefig(C.FIG_DIR / "fig_architecture.png", dpi=170, bbox_inches="tight"); plt.close()

if __name__ == "__main__":
    main()
