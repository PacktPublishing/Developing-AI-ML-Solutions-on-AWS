# /// script
# dependencies = ["matplotlib"]
# ///
"""Plot reference against current aggregate SHAP magnitudes from a monitoring run.

Reads the two analysis reports the monitor writes and draws the features in
reference ranking order, which is the order attribution_ndcg scores.

Usage:
  uv run diagrams/fig_attribution.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "outputs/monitoring"
OUT = ROOT / "diagrams/png/fig_attribution.png"
REFERENCE, CURRENT = "#4AA7CD", "#E4408A"
plt.rcParams.update({"font.family": "Arial", "font.size": 13})


def magnitudes(name: str) -> dict[str, float]:
    """Return the per-feature aggregate SHAP magnitudes in one analysis report."""
    report = json.loads((REPORTS / name).read_text())
    return report["explanations"]["kernel_shap"]["default"]["global_shap_values"]


baseline, current = magnitudes("baseline_analysis.json"), magnitudes("analysis.json")
# Reference ranking order, largest first: the order the NDCG comparison scores.
features = sorted(baseline, key=baseline.__getitem__, reverse=True)
positions = range(len(features))

fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)
ax.bar(
    [p - 0.2 for p in positions],
    [baseline[f] for f in features],
    width=0.4,
    color=REFERENCE,
    label="reference batch",
)
ax.bar(
    [p + 0.2 for p in positions],
    [current[f] for f in features],
    width=0.4,
    color=CURRENT,
    label="current batch",
)
ax.set_xticks(list(positions))
ax.set_xticklabels(features, rotation=30, ha="right")
ax.set_ylabel("mean |SHAP|")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=13)
plt.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT)

moved = max(features, key=lambda f: current[f] - baseline[f])
print(f"wrote {OUT.relative_to(ROOT)}")
print(f"reference order: {', '.join(features)}")
print(f"largest increase: {moved} {baseline[moved]:.4f} -> {current[moved]:.4f}")
