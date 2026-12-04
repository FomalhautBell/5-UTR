#!/usr/bin/env python
"""Turn bench_results.csv into markdown/CSV pivot tables."""
import sys
from pathlib import Path

import pandas as pd

FEAT_ORDER = ["mean", "covpca", "covrp", "covpls"]
LEARN_ORDER = ["ridge", "knn", "mlp", "lgbm", "xgb", "rf"]


def main():
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "bench_results.csv")
    out = src.parent / "results"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(src)
    df["feature"] = pd.Categorical(df.feature, FEAT_ORDER, ordered=True)
    df["learner"] = pd.Categorical(df.learner, LEARN_ORDER, ordered=True)
    df = df.sort_values(["task", "species", "layer", "feature", "learner"])

    lines = ["# 5'UTR covariance-pooling benchmark", "",
             "Metric: AUC for classification, Pearson r for regression; mean +- sd over 5 grouped folds.", ""]
    for task in df.task.unique():
        metric = df[df.task == task].metric.iloc[0]
        for species in df.species.unique():
            d = df[(df.task == task) & (df.species == species)]
            if d.empty:
                continue
            lines += [f"## {task} / {species}  ({metric}, n={int(d.n.iloc[0])})", ""]
            for layer in sorted(d.layer.unique()):
                p = d[d.layer == layer].pivot_table(index="feature", columns="learner",
                                                    values="mean", observed=False)
                p = p.reindex(index=FEAT_ORDER, columns=LEARN_ORDER)
                s = d[d.layer == layer].pivot_table(index="feature", columns="learner",
                                                    values="sd", observed=False)
                s = s.reindex(index=FEAT_ORDER, columns=LEARN_ORDER)
                lines += [f"**{layer}**", "",
                          "| feature | " + " | ".join(LEARN_ORDER) + " |",
                          "|---|" + "---|" * len(LEARN_ORDER)]
                for f in FEAT_ORDER:
                    if f not in p.index:
                        continue
                    cells = []
                    for m in LEARN_ORDER:
                        v, sd = p.loc[f, m], s.loc[f, m]
                        cells.append("--" if pd.isna(v) else f"{v:.3f} ± {sd:.3f}")
                    lines.append(f"| {f} | " + " | ".join(cells) + " |")
                lines.append("")
                p.round(4).to_csv(out / f"pivot_{task}_{species}_{layer}.csv")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
