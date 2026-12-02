import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
TEAL, ROSE, GOLD, NAVY = "#2A6F6B", "#C25B7A", "#E0A458", "#34495E"
steps = [("1  Load cleaned tables", "customers, products, reviews;\ncheck shapes, keys, dtypes", TEAL),
 ("2  Define population", "mature cohort (90 d) for rates;\nall customers for survival", TEAL),
 ("3  Univariate profiling", "distributions, skew, outliers,\nmissingness by mechanism", TEAL),
 ("4  Segment analysis", "rate + 95% CI, chi-square,\nCramer's V, Mann-Whitney", TEAL),
 ("5  Time-to-event", "Kaplan-Meier, log-rank,\nmonthly cohort table", NAVY),
 ("6  Multivariate checks", "Spearman, VIF, confounding\n(Mantel-Haenszel)", NAVY),
 ("7  Finding -> feature", "each result becomes a candidate\nfeature with an expected sign", NAVY),
 ("8  Engineer features", "transforms, encodings,\ninteractions, supply, time, text", NAVY),
 ("9  Leakage audit", "Day-0 vs Day-14 availability,\nout-of-fold encodings", ROSE),
 ("10  Time-based validation", "train 1 Oct-7 Nov, test 8 Nov-1 Dec;\nAUC, PR-AUC, Brier, lift", ROSE),
 ("11  Ablation", "which feature groups\nactually help?", GOLD),
 ("12  Business translation", "who to contact, when,\nexpected value", GOLD)]
fig, ax = plt.subplots(figsize=(11, 5.2)); ax.set_xlim(0, 4.3); ax.set_ylim(-0.3, 3.45); ax.axis("off")
pos = {}
for i, (t, d, col) in enumerate(steps):
    r, cidx = divmod(i, 4); x = cidx * 1.08 + .05; y = 2.45 - r * 1.15; pos[i] = (x, y)
    ax.add_patch(FancyBboxPatch((x, y), .92, .85, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=col, lw=1.8))
    ax.add_patch(FancyBboxPatch((x, y + .60), .92, .25, boxstyle="round,pad=0.02,rounding_size=0.06", fc=col, ec=col))
    ax.text(x + .46, y + .725, t, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(x + .46, y + .28, d, ha="center", va="center", fontsize=7.4, color=NAVY)
def arrow(a, b, style="-|>", color=NAVY, rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=1.3, connectionstyle=f"arc3,rad={rad}"))
for i in range(11):
    (x1, y1), (x2, y2) = pos[i], pos[i + 1]
    if (i + 1) % 4:  arrow((x1 + .94, y1 + .42), (x2 - .02, y2 + .42))
    else: arrow((x1 + .46, y1 - .02), (x2 + .46, y2 + .87), rad=0)  # drop to next row, drawn behind via path below
ax.text(4.3, 3.42, "", fontsize=1)
ax.text(2.15, -0.12, "Step 11 feeds back into steps 7-8: features that do not help are revised or dropped.", fontsize=8, color=ROSE, ha="center", style="italic")
plt.savefig("figs/f0_flow.png", dpi=170, bbox_inches="tight"); 
