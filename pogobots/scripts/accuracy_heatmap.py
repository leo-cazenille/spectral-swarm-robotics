#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Make a 2D accuracy heatmap (msg_success_rate × max_age) using the
classification pipeline from `plots.py`.

- Loads a CSV/Feather with diffusion/classification data (same as plots.py).
- For each pair of values of:
    • objects.robots.msg_success_rate.rate
    • parameters.max_age
  it computes the classification accuracy via plots.classification_metrics_df.
- Aggregates into a 2D grid and renders a colour-blind-friendly heatmap.
- Saves the figure as a PDF in the specified output directory.

Example
-------
    ./accuracy_heatmap.py -i data.csv -o plots/
    ./accuracy_heatmap.py -i data.feather -o plots/ --cmap cividis --annot
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


from matplotlib.colors import ListedColormap
_parula_data = [[0.2081, 0.1663, 0.5292], 
                [0.2116238095, 0.1897809524, 0.5776761905], 
                [0.212252381, 0.2137714286, 0.6269714286], 
                [0.2081, 0.2386, 0.6770857143], 
                [0.1959047619, 0.2644571429, 0.7279], 
                [0.1707285714, 0.2919380952, 0.779247619], 
                [0.1252714286, 0.3242428571, 0.8302714286], 
                [0.0591333333, 0.3598333333, 0.8683333333], 
                [0.0116952381, 0.3875095238, 0.8819571429], 
                [0.0059571429, 0.4086142857, 0.8828428571], 
                [0.0165142857, 0.4266, 0.8786333333], 
                [0.032852381, 0.4430428571, 0.8719571429], 
                [0.0498142857, 0.4585714286, 0.8640571429], 
                [0.0629333333, 0.4736904762, 0.8554380952], 
                [0.0722666667, 0.4886666667, 0.8467], 
                [0.0779428571, 0.5039857143, 0.8383714286], 
                [0.079347619, 0.5200238095, 0.8311809524], 
                [0.0749428571, 0.5375428571, 0.8262714286], 
                [0.0640571429, 0.5569857143, 0.8239571429], 
                [0.0487714286, 0.5772238095, 0.8228285714], 
                [0.0343428571, 0.5965809524, 0.819852381], 
                [0.0265, 0.6137, 0.8135], 
                [0.0238904762, 0.6286619048, 0.8037619048], 
                [0.0230904762, 0.6417857143, 0.7912666667], 
                [0.0227714286, 0.6534857143, 0.7767571429], 
                [0.0266619048, 0.6641952381, 0.7607190476], 
                [0.0383714286, 0.6742714286, 0.743552381], 
                [0.0589714286, 0.6837571429, 0.7253857143], 
                [0.0843, 0.6928333333, 0.7061666667], 
                [0.1132952381, 0.7015, 0.6858571429], 
                [0.1452714286, 0.7097571429, 0.6646285714], 
                [0.1801333333, 0.7176571429, 0.6424333333], 
                [0.2178285714, 0.7250428571, 0.6192619048], 
                [0.2586428571, 0.7317142857, 0.5954285714], 
                [0.3021714286, 0.7376047619, 0.5711857143], 
                [0.3481666667, 0.7424333333, 0.5472666667], 
                [0.3952571429, 0.7459, 0.5244428571], 
                [0.4420095238, 0.7480809524, 0.5033142857], 
                [0.4871238095, 0.7490619048, 0.4839761905], 
                [0.5300285714, 0.7491142857, 0.4661142857], 
                [0.5708571429, 0.7485190476, 0.4493904762],
                [0.609852381, 0.7473142857, 0.4336857143], 
                [0.6473, 0.7456, 0.4188], 
                [0.6834190476, 0.7434761905, 0.4044333333], 
                [0.7184095238, 0.7411333333, 0.3904761905], 
                [0.7524857143, 0.7384, 0.3768142857], 
                [0.7858428571, 0.7355666667, 0.3632714286], 
                [0.8185047619, 0.7327333333, 0.3497904762], 
                [0.8506571429, 0.7299, 0.3360285714], 
                [0.8824333333, 0.7274333333, 0.3217], 
                [0.9139333333, 0.7257857143, 0.3062761905], 
                [0.9449571429, 0.7261142857, 0.2886428571], 
                [0.9738952381, 0.7313952381, 0.266647619], 
                [0.9937714286, 0.7454571429, 0.240347619], 
                [0.9990428571, 0.7653142857, 0.2164142857], 
                [0.9955333333, 0.7860571429, 0.196652381], 
                [0.988, 0.8066, 0.1793666667], 
                [0.9788571429, 0.8271428571, 0.1633142857], 
                [0.9697, 0.8481380952, 0.147452381], 
                [0.9625857143, 0.8705142857, 0.1309], 
                [0.9588714286, 0.8949, 0.1132428571], 
                [0.9598238095, 0.9218333333, 0.0948380952], 
                [0.9661, 0.9514428571, 0.0755333333], 
                [0.9763, 0.9831, 0.0538]]
parula = ListedColormap(_parula_data, name="parula")


# ── Import accuracy function from your plotting module ─────────────
try:
    from plots import classification_metrics_df  # uses nearest-centroid on avg_lambda
except Exception as e:
    print("ERROR: Could not import 'classification_metrics_df' from plots.py. "
          "Make sure plots.py is on PYTHONPATH.", file=sys.stderr)
    raise

# Optional: use the same loader as plots.py if available
try:
    from utils import load_data  # same signature as in plots.py
except Exception:
    load_data = None


def _short_num(x: float) -> str:
    """Compact tick label (keeps 2–3 significant digits; supports scientific)."""
    if x == 0 or not np.isfinite(x):
        return "0"
    if abs(x - round(x)) < 1e-12:
        return f"{int(round(x))}"
    ax = abs(x)
    if 1e-3 <= ax < 1e3:
        s = f"{x:.3g}"
    else:
        s = f"{x:.1e}"
    s = s.replace("e+0", "e").replace("e-0", "e-")
    return s


def _coerce_numeric_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a float series from df[col], robust to strings like '0.1e3'."""
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in the input data.")
    s = pd.to_numeric(df[col], errors="coerce")
    return s


def _load_dataframe(input_file: str, final_lambdas_csv: str | None) -> pd.DataFrame:
    if load_data is not None:
        df, _config = load_data(input_file, final_lambdas_csv)
        return df
    ext = os.path.splitext(input_file)[1].lower()
    if ext == ".csv":
        return pd.read_csv(input_file)
    elif ext in (".feather", ".ft", ".fth"):
        try:
            import pyarrow  # noqa: F401
        except Exception:
            pass
        return pd.read_feather(input_file)
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. Use .csv or .feather.")


def compute_accuracy_grid(df: pd.DataFrame,
                          xcol: str,
                          ycol: str,
                          y_divisor: float = 1000.0) -> pd.DataFrame:
    """
    Compute a 2D pivot table of accuracy for each (xcol, ycol) pair.
    - xcol is used as-is (e.g., success rate in 0–1).
    - ycol is divided by *y_divisor* (default 1000 → convert ms → s).
    Returns a DataFrame with rows = sorted unique y values and columns = sorted unique x values.
    """
    df = df.copy()
    df["_x"] = _coerce_numeric_col(df, xcol)
    df["_y"] = _coerce_numeric_col(df, ycol) / (y_divisor if y_divisor else 1.0)

    df = df[np.isfinite(df["_x"]) & np.isfinite(df["_y"])].copy()
    if df.empty:
        raise ValueError("After coercion to numeric, no rows remain for the selected columns.")

    x_vals = np.sort(df["_x"].unique())
    y_vals = np.sort(df["_y"].unique())

    grid = pd.DataFrame(np.full((len(y_vals), len(x_vals)), np.nan, dtype=float),
                        index=y_vals, columns=x_vals)

    for (xv, yv), block in df.groupby(["_x", "_y"], sort=False):
        try:
            metrics = classification_metrics_df(block)
            acc = float(metrics.get("accuracy", np.nan))
        except Exception:
            acc = np.nan
        grid.loc[yv, xv] = acc

    grid.sort_index(axis=0, inplace=True)
    grid.sort_index(axis=1, inplace=True)
    return grid


def plot_accuracy_heatmap(acc_grid: pd.DataFrame,
                          output_pdf: str,
                          cmap: str = "viridis",
                          annot: bool = False,
                          figsize=(8.0, 5.5)) -> None:
    sns.set(context="talk", style="white")
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    annot_arr = None
    if annot:
        fmt = np.vectorize(lambda v: "" if (not np.isfinite(v)) else f"{v:.2f}")
        annot_arr = fmt(acc_grid.to_numpy())

    x_ticklabels = [_short_num(v) for v in acc_grid.columns.to_numpy()]
    y_ticklabels = [_short_num(v) for v in acc_grid.index.to_numpy()]

    if cmap == "parula":
        cmap = parula

    sns.heatmap(
        acc_grid,
        ax=ax,
        cmap=cmap,
        vmin=0.0, vmax=1.0,
        linewidths=0.4, linecolor="white",
        cbar_kws={"label": "Accuracy (0–1)"},
        annot=annot_arr, fmt="",
        xticklabels=x_ticklabels,
        yticklabels=y_ticklabels,
    )

    # Requested axis titles
    ax.set_xlabel("Message reception success rate (0-1)")
    ax.set_ylabel("Max age [s]")
    #ax.set_title("Classification accuracy by parameter pair (last iteration)", fontsize=14)

    plt.subplots_adjust(left=0.12, right=0.98, bottom=0.14, top=0.92)
    os.makedirs(os.path.dirname(output_pdf) or ".", exist_ok=True)
    plt.savefig(output_pdf)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Aggregate classification accuracy by (msg_success_rate × max_age) and plot a 2D heatmap.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("-i", "--input-file", required=True,
                   help="Path to input data (.csv or .feather)")
    p.add_argument("-f", "--final-lambdas-csv", default=None,
                   help="(CSV input only) auxiliary final lambdas CSV, same as plots.py")
    p.add_argument("-o", "--output-dir", default="plots",
                   help="Directory where the PDF will be saved")
    p.add_argument("--xcol", default="objects.robots.msg_success_rate.rate",
                   help="Column for X axis (message success rate)")
    p.add_argument("--ycol", default="parameters.max_age",
                   help="Column for Y axis (max_age, expected in milliseconds)")
    p.add_argument("--y-divisor", type=float, default=1000.0,
                   help="Divide Y values by this factor to plot (default 1000: ms → s)")
    p.add_argument("--filename", default="accuracy_heatmap.pdf",
                   help="Output PDF filename")
    p.add_argument("--cmap", default="parula",
                   help="Matplotlib colormap (viridis, cividis, rocket_r, magma, etc.)")
    p.add_argument("--annot", action="store_true",
                   help="Annotate cells with accuracy values")
    p.add_argument("--figwidth", type=float, default=8.0, help="Figure width in inches")
    p.add_argument("--figheight", type=float, default=5.5, help="Figure height in inches")

    args = p.parse_args(argv)

    df = _load_dataframe(args.input_file, args.final_lambdas_csv)
    if df.empty:
        raise SystemExit("Loaded dataframe is empty. Nothing to do.")

    # --- Filter to first iteration only ---
    if "current_it" in df.columns:
        df = df[df["current_it"]==0].copy()
        #ci = pd.to_numeric(df["current_it"], errors="coerce")
        #df = df[np.isfinite(ci) & (np.isclose(ci, 0.0))].copy()
        if df.empty:
            raise SystemExit("No rows with current_it == 0 after filtering.")
    else:
        raise SystemExit("Column 'current_it' not found; cannot filter to first iteration.")

    # --- Keep only the last time per (msg_success_rate, max_age) pair ---
    if "time" not in df.columns:
        raise SystemExit("Column 'time' not found; cannot select last time per pair.")
    
    # Make sure we have the numeric param columns (_x, _y) to group on:
    # (If you do this inside compute_accuracy_grid currently, repeat just enough here.)
    xcol = args.xcol
    ycol = args.ycol
    df["_x"] = pd.to_numeric(df[xcol], errors="coerce")
    df["_y"] = pd.to_numeric(df[ycol], errors="coerce")
    
    # Coerce time to numeric
    df["_time"] = pd.to_numeric(df["time"], errors="coerce")
    
    # Drop rows with bad params/time
    df = df[np.isfinite(df["_x"]) & np.isfinite(df["_y"]) & np.isfinite(df["_time"])].copy()
    if df.empty:
        raise SystemExit("No rows remain after coercing params/time to numeric.")
    
    # Per-pair max time
    tmax = df.groupby(["_x", "_y"])["_time"].transform("max")
    
    # Keep only rows at the last time for each pair (float-safe)
    df = df[np.isclose(df["_time"], tmax)].copy()
    if df.empty:
        raise SystemExit("No rows at last time per (x,y) pair — check your data.")


    acc_grid = compute_accuracy_grid(df, args.xcol, args.ycol, y_divisor=args.y_divisor)

    out_pdf = os.path.join(args.output_dir, args.filename)
    plot_accuracy_heatmap(
        acc_grid,
        output_pdf=out_pdf,
        cmap=args.cmap,
        annot=args.annot,
        figsize=(args.figwidth, args.figheight),
    )
    print(f"Saved accuracy heatmap to: {out_pdf}")


if __name__ == "__main__":
    main()
