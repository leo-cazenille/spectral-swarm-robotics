#!/usr/bin/env python3
"""
Comparison plotting script for simulation vs experimental diffusion data.
Creates violin plots for simulations and dot plots for experiments,
comparing disk and annulus arena distributions.

Now also supports Kilobot simulation results from a pickle file with keys:
  data['stats_per_arena']['disk']['last_avg_lambda']
  data['stats_per_arena']['annulus']['last_avg_lambda']
"""

from __future__ import annotations
import os
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.patheffects as pe
from matplotlib import transforms
import argparse
from scipy.stats import mannwhitneyu
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

from utils import *  # expects colors_dict, dark_colors_dict, as_rgb_float, load_data_feather, load_data_csv

# Normalized theoretical references from the continuous Laplacian
# (used as horizontal red lines on the plots)
THEORY_NORM_LAPLACIAN = {"disk": 1.0, "annulus": 0.242908}


sns.set(font_scale=1.0)
plt.rc('text', usetex=True)
plt.rc('text.latex', preamble=r''.join([
        r'\usepackage{amsmath}',
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{helvet}",
        r"\renewcommand{\familydefault}{\sfdefault}",
        r"\usepackage[helvet]{sfmath}",
        r"\everymath={\sf}",
        r'\centering',
        ]))

import matplotlib as mpl
mpl.use("pgf")
mpl.rcParams.update({
    "text.usetex": True,
    "pgf.texsystem": "xelatex",
    "pgf.preamble": r"""
\usepackage{amsmath}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[helvet]{sfmath}
\everymath={\sf}
\centering
""",
    "font.family": "sans-serif",
})

#################### Kilobot loader ####################

def load_kilobot_pickle(pickle_path: str) -> pd.DataFrame:
    """
    Load Kilobot simulation results from a pickle file.

    Expected structure:
      data['stats_per_arena']['disk']['last_avg_lambda']
      data['stats_per_arena']['annulus']['last_avg_lambda']

    Returns a tidy DataFrame with columns:
      - arena_file: 'disk' or 'annulus'
      - avg_lambda: float
    If the stored value is an iterable of values, they are all expanded into rows.
    """
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    arenas = []
    lambdas = []

    for arena in ("disk", "annulus"):
        try:
            val = data["stats_per_arena"][arena]["last_avg_lambda"]
        except Exception as e:
            print(f"Warning: could not read Kilobot value for arena '{arena}': {e}")
            continue

        # Expand if it's a list/array-like; otherwise wrap into a list
        if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
            for v in val:
                try:
                    v = float(v)
                except Exception:
                    continue
                arenas.append(arena)
                lambdas.append(v)
        else:
            try:
                v = float(val)
                arenas.append(arena)
                lambdas.append(v)
            except Exception as e:
                print(f"Warning: Kilobot value for arena '{arena}' not a float: {e}")

    if not arenas:
        raise ValueError("No valid Kilobot avg_lambda values found in pickle")

    df = pd.DataFrame({"arena_file": arenas, "avg_lambda": lambdas})
    # Keep a tag to identify source (optional, not used by plotting)
    df["source"] = "kilobot_sim"
    return df


############### MAIN COMPARISON PLOT FUNCTION ###############

def _place_count_label(ax, x, values, *, above: bool, ylim_hint=None):
    """Place 'N=..' near a violin at *x*, inside the axes."""
    if values is None or len(values) == 0:
        return
    vals = pd.Series(values).dropna()
    if len(vals) == 0:
        return

    # Use final y-lims if the script will set them later via --ylim
    if ylim_hint is not None:
        y0, y1 = ylim_hint
    else:
        y0, y1 = ax.get_ylim()
    yr = y1 - y0

    vmin = float(vals.min())
    vmax = float(vals.max())
    pad = 0.03 * yr  # small inner offset

    if above:
        y = min(y1 - 0.01 * yr, vmax + pad)
        va = "bottom"
    else:
        y = max(y0 + 0.01 * yr, vmin - pad)
        va = "top"

    ax.text(x, y, f"N={len(vals)}",
            ha="center", va=va, fontsize=14, fontweight="bold",
            zorder=100, clip_on=True)


def _add_violin_image(ax, x, values, image_path, *,
                      above: bool,
                      ylim_hint=None,
                      zoom=0.015,
                      y_shift: float = 0.0):
    """
    Draw a small image near the violin centered at x, INSIDE the axes.
    If above=True → place just above the violin; else just below.
    y_shift: extra vertical shift in AXES-FRACTION (e.g., 0.04 up, -0.04 down).
    """
    if image_path is None or values is None:
        return
    vals = pd.Series(values).dropna()
    if len(vals) == 0:
        return

    # final y-lims (respect --ylim if provided)
    if ylim_hint is not None:
        y0, y1 = ylim_hint
    else:
        y0, y1 = ax.get_ylim()
    yr = y1 - y0

    vmin = float(vals.min())
    vmax = float(vals.max())
    pad  = 0.03 * yr  # inner offset so it stays inside

    if above:
        y = min(y1 - 0.01 * yr, vmax + pad)
        box_alignment = (0.5, 0.0)   # anchor bottom of the image
    else:
        y = max(y0 + 0.01 * yr, vmin - pad)
        box_alignment = (0.5, 1.0)   # anchor top of the image

    # apply extra shift (axes-fraction → data units)
    y += y_shift * yr

    img_arr = mpimg.imread(image_path)
    oi = OffsetImage(img_arr, zoom=zoom)
    ab = AnnotationBbox(
        oi, (x, y),
        xycoords="data",
        frameon=False,
        pad=0.0,
        box_alignment=box_alignment,
        clip_on=True,
        zorder=90  # keep under the N=.. text (which uses zorder=100)
    )
    ax.add_artist(ab)



def plot_simulation_vs_experiment_comparison(
    sim_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    output_filename: str,
    icons_dir: str = None,
    last_iteration_only: bool = True,
    specific_iteration: int = None,
    ylabel: str = r"Final $\lambda_2$",
    ylim: tuple = None,
    jitter_width: float = 0.3,
    normalize: bool = False,
    title: str = None,
    kilobot_df: pd.DataFrame | None = None,
    pogobot_exp_icon_filename: str | None = None
):
    """
    Create a comparison plot grouped by arena, showing:
      - Pogobot Simulation (violin + dots, x=0)
      - Pogobot Experiment (violin + X markers, x=1)
      - Kilobot Simulation (violin + triangle markers, x=2) [optional]

    Parameters
    ----------
    sim_df : DataFrame
        Pogobot simulation data with 'current_it', 'avg_lambda', 'arena_file' (and optional 'run').
    exp_df : DataFrame
        Pogobot experimental data with same structure (and optional 'date' for aggregation).
    output_filename : str
        Path for output plot file.
    icons_dir : str, optional
        Directory containing arena icon files.
    last_iteration_only : bool
        If True, use only the last iteration for Pogobot datasets (ignored if specific_iteration is set).
    specific_iteration : int, optional
        If provided, use only this specific iteration number for Pogobot datasets.
    ylabel : str
        Y-axis label.
    ylim : tuple, optional
        Y-axis limits (min, max).
    jitter_width : float
        Width of jitter for dot plots.
    normalize : bool
        If True, normalize each dataset so its DISK arena mean equals 1.0.
    title : str, optional
        Overall title.
    kilobot_df : DataFrame, optional
        Kilobot simulation data (columns: 'arena_file','avg_lambda').
        Will be included as a 3rd category if provided.
    """

    # Filter for disk and annulus arenas only (for all datasets)
    target_arenas = ["disk", "annulus"]
    sim_filtered = sim_df[sim_df["arena_file"].isin(target_arenas)].copy()
    exp_filtered = exp_df[exp_df["arena_file"].isin(target_arenas)].copy()
    k_filtered = None
    if kilobot_df is not None:
        k_filtered = kilobot_df[kilobot_df["arena_file"].isin(target_arenas)].copy()

    # Use specific iteration, last iteration, or all iterations for POGOBOT datasets
    if specific_iteration is not None:
        print(f"Using specific iteration: {specific_iteration}")
        sim_filtered = sim_filtered[sim_filtered["current_it"] == specific_iteration]
        exp_filtered = exp_filtered[exp_filtered["current_it"] == specific_iteration]
    elif last_iteration_only:
        sim_last_it = sim_filtered["current_it"].max()
        exp_last_it = exp_filtered["current_it"].max()
        print(f"Using last iteration: sim={sim_last_it}, exp={exp_last_it}")
        sim_filtered = sim_filtered[sim_filtered["current_it"] == sim_last_it]
        exp_filtered = exp_filtered[exp_filtered["current_it"] == exp_last_it]
    else:
        print("Using all iterations for Pogobot datasets")

    # Remove zero/invalid values
    sim_filtered = sim_filtered[sim_filtered["avg_lambda"] > 0]
    exp_filtered = exp_filtered[exp_filtered["avg_lambda"] > 0]
    if k_filtered is not None:
        k_filtered = k_filtered[k_filtered["avg_lambda"] > 0]

#    # --- Balance experiment counts per arena (downsample to min N)
#    # Example: disk has 17, annulus has 15 → keep 15 from each (reproducible)
#    counts = exp_filtered.groupby("arena_file").size()
#    if counts.nunique() > 1:  # only if unequal
#        target_n = int(counts.min())
#        exp_filtered = (
#            exp_filtered
#            .groupby("arena_file", group_keys=False)
#            .apply(lambda g: g.sample(n=target_n, random_state=123))  # set your seed
#            .reset_index(drop=True)
#        )
#        print(f"Balanced experiments per arena to N={target_n} (downsampled larger group).")

    # Aggregate Pogobot simulation by run (mean per run)
    print("Aggregating Pogobot simulation data by run...")
    if "run" in sim_filtered.columns:
        sim_run_means = sim_filtered.groupby(["run", "arena_file"]).agg(
            {"avg_lambda": "mean", "current_it": "first"}
        ).reset_index()
        sim_filtered = sim_run_means
        print(f"  Aggregated to {len(sim_filtered)} run-level means")
    else:
        print("  Warning: 'run' column not found in simulation data, using original rows")

    # Aggregate Pogobot experiments by experiment (date + arena)
    print("Aggregating Pogobot experimental data by experiment (date + arena)...")
    if "date" in exp_filtered.columns:
        exp_experiment_means = exp_filtered.groupby(["date", "arena_file"]).agg(
            {"avg_lambda": "mean", "current_it": "first"}
        ).reset_index()
        exp_filtered = exp_experiment_means
        print(f"  Aggregated to {len(exp_filtered)} experiment-level means")
        original_experiments = exp_filtered.groupby(["date", "arena_file"]).size()
        print(f"  Experiments found: {len(original_experiments)}")
        for (date, arena), count in original_experiments.items():
            print(f"    {date} - {arena}: averaged across {count} robots")
    else:
        print("  Warning: 'date' column not found in experimental data; no aggregation by experiment")

    # Apply normalization (disk mean = 1.0) per dataset independently
    if normalize:
        print("Applying normalization (disk mean = 1.0) for each dataset...")

        def _normalize(df: pd.DataFrame, tag: str):
            if df is None or df.empty:
                print(f"  Warning: no data to normalize for {tag}")
                return df
            disk_vals = df[df["arena_file"] == "disk"]["avg_lambda"]
            if len(disk_vals) == 0:
                print(f"  Warning: no disk values found for {tag} normalization")
                return df
            disk_mean = disk_vals.mean()
            print(f"  {tag} disk mean: {disk_mean:.3f}")
            out = df.copy()
            out.loc[:, "avg_lambda"] = out["avg_lambda"] / disk_mean
            return out

        sim_filtered = _normalize(sim_filtered, "Pogobot simulation (run-level)")
        exp_filtered = _normalize(exp_filtered, "Pogobot experiment")
        if k_filtered is not None:
            k_filtered = _normalize(k_filtered, "Kilobot simulation")

    # Sanity check
    sim_arenas = sim_filtered["arena_file"].unique()
    exp_arenas = exp_filtered["arena_file"].unique()
    if len(sim_arenas) == 0 or len(exp_arenas) == 0:
        raise ValueError("No valid Pogobot data found for comparison")

    print(f"Pogobot simulation data: {len(sim_filtered)} points across arenas: {sim_arenas}")
    print(f"Pogobot experimental data: {len(exp_filtered)} points across arenas: {exp_arenas}")
    if k_filtered is not None:
        k_arenas = k_filtered["arena_file"].unique()
        print(f"Kilobot simulation data: {len(k_filtered)} points across arenas: {k_arenas}")

    # Plot setup
    sns.set_style("whitegrid")
    sns.set(font_scale=1.4)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    arena_order = ["disk", "annulus"]

    show_kilo = k_filtered is not None and not k_filtered.empty

    # Collect data to run Mann–Whitney–Wilcoxon (disk vs annulus) after plotting
    mww_data = {
        "Kilobot sim": {"disk": None, "annulus": None},
        "Pogobot sim": {"disk": None, "annulus": None},
        "Pogobot exp": {"disk": None, "annulus": None},
    }

    title_texts = []

    for arena_idx, arena in enumerate(arena_order):
        ax = axes[arena_idx]
        color = colors_dict[arena]

        sim_arena = sim_filtered[sim_filtered["arena_file"] == arena]["avg_lambda"]
        exp_arena = exp_filtered[exp_filtered["arena_file"] == arena]["avg_lambda"]
        k_arena = (k_filtered[k_filtered["arena_file"] == arena]["avg_lambda"]
                   if show_kilo else pd.Series([], dtype=float))

        # Store series for MWW (drop NaNs)
        mww_data["Pogobot sim"][arena] = sim_arena.dropna().to_numpy()
        mww_data["Pogobot exp"][arena] = exp_arena.dropna().to_numpy()
        if show_kilo:
            mww_data["Kilobot sim"][arena] = k_arena.dropna().to_numpy()

        # x positions: 0=Pogobot Sim, 1=Pogobot Exp, 2=Kilobot Sim (optional)
        # --- Kilobot Simulation (violin + dots)
        if show_kilo and len(k_arena) > 0:
            parts = ax.violinplot([k_arena], positions=[0], widths=0.6, showmeans=True, showmedians=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.25)
            for key in ["cmeans", "cbars", "cmins", "cmaxes"]:
                if key in parts:
                    parts[key].set_color("black")
                    parts[key].set_linewidth(1.5)
            x_j = np.random.normal(0, jitter_width * 0.2, len(k_arena))
            ax.scatter(x_j, k_arena, color=dark_colors_dict[arena], alpha=0.9, s=35, edgecolors="white", linewidth=0.5)

        # --- Pogobot Simulation (violin + dots)
        if len(sim_arena) > 0:
            parts = ax.violinplot([sim_arena], positions=[1], widths=0.6, showmeans=True, showmedians=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.25)
            for key in ["cmeans", "cbars", "cmins", "cmaxes"]:
                if key in parts:
                    parts[key].set_color("black")
                    parts[key].set_linewidth(1.5)
            x_j = np.random.normal(1, jitter_width * 0.2, len(sim_arena))
            ax.scatter(
                x_j, sim_arena, color=dark_colors_dict[arena], alpha=0.9, s=35, edgecolors="white", linewidth=0.5
            )

        # --- Pogobot Experiment (violin + X)
        if len(exp_arena) > 0:
            parts = ax.violinplot([exp_arena], positions=[2], widths=0.6, showmeans=True, showmedians=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.25)
            for key in ["cmeans", "cbars", "cmins", "cmaxes"]:
                if key in parts:
                    parts[key].set_color("black")
                    parts[key].set_linewidth(1.5)
            x_j = np.random.normal(2, jitter_width * 0.2, len(exp_arena))
            ax.scatter(x_j, exp_arena, facecolors=dark_colors_dict[arena], alpha=0.90, s=60, marker="x", edgecolors="white", linewidth=3)
#            ax.scatter(x_j, exp_arena, facecolors=dark_colors_dict[arena], alpha=0.90, s=60, marker="x", edgecolors="white", linewidth=3,
#                       path_effects=[pe.Stroke(linewidth=4, foreground="white"), pe.Normal()])

            if pogobot_exp_icon_filename is not None:
                x_exp = 2 if show_kilo else 1
                ylim_hint = tuple(ylim) if ylim is not None else None
                # One image used for both panels:
                if arena == "disk":
                    _add_violin_image(ax, x_exp, exp_arena, pogobot_exp_icon_filename,
                                      above=False, ylim_hint=ylim_hint, zoom=0.020, y_shift=-0.07)
                elif arena == "annulus":
                    _add_violin_image(ax, x_exp, exp_arena, pogobot_exp_icon_filename,
                                      above=True,  ylim_hint=ylim_hint, zoom=0.020, y_shift=0.07)


        # --- Normalized continuous Laplacian reference line (red)
        # These reference values are normalized (disk = 1.0).
        # They make most sense when --normalize is used, but we draw them unconditionally.
        y_ref = THEORY_NORM_LAPLACIAN.get(arena, None)
        if y_ref is not None:
            ln = ax.axhline(
                y_ref, color="red", linewidth=2.5, alpha=0.45, zorder=50, xmin=0.0, xmax=1.0, clip_on=False
            )
            # Thin white halo so it stays visible over dark patches
            #ln.set_path_effects([pe.Stroke(linewidth=0.1, foreground="white"), pe.Normal()])

        # Axis cosmetics
        if show_kilo:
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["Kilobot sim", "Pogobot sim", "Pogobot exp"], rotation=0)
            ax.set_xlim(-0.5, 2.5)
        else:
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Simulation", "Experiment"], rotation=0)
            ax.set_xlim(-0.5, 1.5)

        t = ax.set_title(f"{arena.capitalize()} Arena", fontsize=16, fontweight="bold", color=color)
        title_texts.append(t)
        if arena_idx == 0:
            ax.set_ylabel(ylabel)

        # --- N labels INSIDE the axes: below for disk, above for annulus
        # Use final y-lims if provided
        ylim_hint = tuple(ylim) if ylim is not None else None
        place_above = (arena == "annulus")   # above for annulus, below for disk

        if show_kilo and len(k_arena) > 0:
            _place_count_label(ax, 0, k_arena, above=place_above, ylim_hint=ylim_hint)
        if len(sim_arena) > 0:
            _place_count_label(ax, 1, sim_arena, above=place_above, ylim_hint=ylim_hint)
        if len(exp_arena) > 0:
            _place_count_label(ax, 2, exp_arena, above=place_above, ylim_hint=ylim_hint)

    # --- Print Mann–Whitney–Wilcoxon p-values (disk vs annulus) ---

    print("\nMann–Whitney–Wilcoxon tests (disk vs annulus, two-sided):")
    for label, pair in mww_data.items():
        a = pair.get("disk")
        b = pair.get("annulus")
        if a is not None and b is not None and len(a) and len(b):
            U, p = mannwhitneyu(a, b, alternative="two-sided")
            print(f"  {label:<12}  n_disk={len(a):3d}, n_annulus={len(b):3d}, U={U:.3f}, p={p:.3g}")
        else:
            na = 0 if a is None else len(a)
            nb = 0 if b is None else len(b)
            print(f"  {label:<12}  insufficient data (disk n={na}, annulus n={nb})")

    # Y-limits
    if ylim is not None:
        for ax in axes:
            ax.set_ylim(ylim)

#    # Arena icons
#    if icons_dir and os.path.exists(icons_dir):
#        for arena_idx, arena in enumerate(arena_order):
#            ax = axes[arena_idx]
#            icon_path = os.path.join(icons_dir, f"icon_{arena}.png")
#            if os.path.exists(icon_path):
#                arr = plt.imread(icon_path)
#                if arr.dtype not in (np.float32, np.float64):
#                    arr = arr.astype(float)
#                rgb = as_rgb_float(colors_dict[arena])
#                if arr.shape[-1] >= 3:
#                    arr[..., :3] = rgb
#                offset_img = OffsetImage(arr, zoom=0.3, dpi_cor=True)
#                ab = AnnotationBbox(offset_img, (0.5, 0.96), xycoords="axes fraction", frameon=False,
#                                    box_alignment=(0.5, 0.5))
#                ax.add_artist(ab)

    # Title & layout
    plt.tight_layout()
    if title:
        fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)
        plt.subplots_adjust(top=0.92)
#    if title:
#        fig.suptitle(title, fontsize=18, fontweight="bold", y=0.98)
#        plt.subplots_adjust(top=0.92, bottom=0.20)
#    else:
#        plt.subplots_adjust(bottom=0.20)

    # Place the arena icons just to the left of each subtitle
    if icons_dir and os.path.exists(icons_dir):
        fig.canvas.draw()  # make sure we have a renderer
        renderer = fig.canvas.get_renderer()
        pad_x = 0.02  # axes-fraction padding between icon and title

        icon_artists = []  # keep refs for step (2)

        for arena_idx, arena in enumerate(["disk", "annulus"]):
            ax = axes[arena_idx]
            icon_path = os.path.join(icons_dir, f"icon_{arena}.png")
            if not os.path.exists(icon_path):
                continue

            # Load/tint your icon as before (shortened here)
            arr = plt.imread(icon_path).astype(float)
            rgb = as_rgb_float(colors_dict[arena])
            if arr.shape[-1] >= 3:
                arr[..., :3] = rgb
            offset_img = OffsetImage(arr, zoom=0.30, dpi_cor=True)

            # --- compute the title's *left edge* (x) and *visual center* (y) in display coords
            t = title_texts[arena_idx]
            # left edge:
            tb = t.get_window_extent(renderer=renderer)
            x_left_disp = tb.x0

            # visual vertical center:
            # 1) title baseline in display coords
            x_base, y_base = t.get_transform().transform(t.get_position())
            # 2) font metrics
            _, height, descent = renderer.get_text_width_height_descent(
                t.get_text(), t.get_fontproperties(), ismath=False
            )
            y_center_disp = y_base + (height * 0.5 - descent)

            # --- convert to axes-fraction and place icon
            x_ax, y_ax = ax.transAxes.inverted().transform((x_left_disp, y_center_disp))
            ab = AnnotationBbox(
                offset_img,
                (x_ax - pad_x, y_ax),
                xycoords="axes fraction",
                box_alignment=(1.0, 0.5),  # right-center of icon at anchor
                frameon=False,
                zorder=200,
            )
            # this prevents it from participating in layout algorithms
            ab.set_in_layout(False)
            ax.add_artist(ab)
            icon_artists.append(ab)


    # Save
    os.makedirs(os.path.dirname(output_filename), exist_ok=True)
    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    plt.close()

    # Stats printout
    print("\n=== COMPARISON STATISTICS ===")
    for arena in arena_order:
        sim_data = sim_filtered[sim_filtered["arena_file"] == arena]["avg_lambda"]
        exp_data = exp_filtered[exp_filtered["arena_file"] == arena]["avg_lambda"]
        print(f"\n{arena.upper()} Arena:")
        if len(sim_data) > 0:
            print(f"  Pogobot Sim: n={len(sim_data)}, mean={sim_data.mean():.3f}, std={sim_data.std():.3f}")
        if len(exp_data) > 0:
            print(f"  Pogobot Exp: n={len(exp_data)}, mean={exp_data.mean():.3f}, std={exp_data.std():.3f}")
        if show_kilo:
            k_data = k_filtered[k_filtered["arena_file"] == arena]["avg_lambda"]
            if len(k_data) > 0:
                print(f"  Kilobot Sim: n={len(k_data)}, mean={k_data.mean():.3f}, std={k_data.std():.3f}")


############### MAIN ###############

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare Pogobot simulation & experiments vs (optional) Kilobot simulation for disk/annulus arenas",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""
Examples:
  # Basic comparison (Pogobot only)
  %(prog)s -s simulations.feather -e experiments.csv -o comparison.pdf

  # With final lambdas file and icons
  %(prog)s -s sim.feather -e exp_diffusion.csv -f exp_final_lambdas.csv -o plots/comparison.pdf -a arenas/

  # Include all iterations (not just last)
  %(prog)s -s sim.feather -e exp.csv -o comparison.pdf --all-iterations

  # Use specific iteration (e.g., iteration 0)
  %(prog)s -s sim.feather -e exp.csv -o comparison.pdf --iteration 0

  # Normalize (disk mean = 1.0) for each dataset separately (Pogobot sim, Pogobot exp, Kilobot sim)
  %(prog)s -s sim.feather -e exp.csv -o comparison_norm.pdf --normalize

  # With Kilobot pickle
  %(prog)s -s sim.feather -e exp.csv -k kilobot_results.pkl -o comparison_with_kilobot.pdf --normalize --title "Pogobot vs Kilobot"
        """
    )

    parser.add_argument("-s", "--simulation-file", required=True,
                        help="Path to Pogobot simulation data file (.feather)")
    parser.add_argument("-e", "--experiment-file", required=True,
                        help="Path to Pogobot experimental data file (.csv)")
    parser.add_argument("-f", "--final-lambdas-csv",
                        help="Path to final lambdas CSV file (for experimental data)")
    parser.add_argument("-k", "--kilobot-file",
                        help="Path to Kilobot simulation pickle file")
    parser.add_argument("-o", "--output-file", required=True,
                        help="Output file path for the comparison plot")
    parser.add_argument("-a", "--arenas-dir", default="arenas",
                        help="Directory containing arena icon files")
    parser.add_argument("--all-iterations", action="store_true",
                        help="Use all iterations instead of just the last one (Pogobot datasets)")
    parser.add_argument("--iteration", type=int,
                        help="Use only this specific iteration (overrides --all-iterations) for Pogobot datasets")
    parser.add_argument("--ylim", nargs=2, type=float,
                        help="Y-axis limits (min max)")
    parser.add_argument("--jitter-width", type=float, default=0.3,
                        help="Width of jitter for scatter overlays")
    parser.add_argument("--normalize", action="store_true",
                        help="Normalize each dataset so disk arena mean = 1.0")
    parser.add_argument("--title", type=str,
                        help="Title for the plot (default: no title)")
    parser.add_argument("--pogobot-exp-icon-filename", type=str,
                        help="Icon filename (png) for Pogobot exp (default: None)")

    args = parser.parse_args()

    # Load Pogobot simulation
    print(f"Loading Pogobot simulation data from: {args.simulation_file}")
    try:
        sim_df, sim_config = load_data_feather(args.simulation_file)
        print(f"Loaded {len(sim_df)} simulation data points")
    except Exception as e:
        print(f"Error loading simulation data: {e}")
        exit(1)

    # Load Pogobot experiments
    print(f"Loading Pogobot experimental data from: {args.experiment_file}")
    try:
        exp_df, exp_config = load_data_csv(args.experiment_file, args.final_lambdas_csv)
        print(f"Loaded {len(exp_df)} experimental data points")
    except Exception as e:
        print(f"Error loading experimental data: {e}")
        exit(1)

    # Load Kilobot (optional)
    k_df = None
    if args.kilobot_file:
        print(f"Loading Kilobot simulation data from: {args.kilobot_file}")
        try:
            k_df = load_kilobot_pickle(args.kilobot_file)
            print(f"Loaded {len(k_df)} Kilobot simulation rows")
        except Exception as e:
            print(f"Error loading Kilobot pickle: {e}")
            print("Proceeding without Kilobot data.")
            k_df = None

    # Create comparison plot
    print("Generating comparison plot...")
    try:
        ylabel = r"Normalized $\lambda_2$ (disk = 1.0)" if args.normalize else r"Final $\lambda_2$"
        plot_simulation_vs_experiment_comparison(
            sim_df=sim_df,
            exp_df=exp_df,
            kilobot_df=k_df,
            output_filename=args.output_file,
            icons_dir=args.arenas_dir if os.path.exists(args.arenas_dir) else None,
            last_iteration_only=not args.all_iterations,
            specific_iteration=args.iteration,
            ylabel=ylabel,
            ylim=tuple(args.ylim) if args.ylim else None,
            jitter_width=args.jitter_width,
            normalize=args.normalize,
            title=args.title,
            pogobot_exp_icon_filename=args.pogobot_exp_icon_filename
        )
        print(f"Plot saved to: {args.output_file}")
    except Exception as e:
        print(f"Error generating plot: {e}")
        exit(1)

