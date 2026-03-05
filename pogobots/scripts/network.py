#!/usr/bin/env python3

"""
Unified plotting script for diffusion experiment data.
Supports both feather files (original format) and CSV files (from log_parser.py).
"""

from __future__ import annotations
import pandas as pd
import networkx as nx
import os
import numpy as np
#import seaborn as sns
#import matplotlib.pyplot as plt
import pprint

from scipy import sparse
from scipy.sparse.linalg import eigsh

from utils import *

#sns.set(font_scale=1.3)
#plt.rc('text', usetex=True)
#plt.rc('text.latex', preamble=r''.join([
#        r'\usepackage{amsmath}',
#        r"\usepackage[T1]{fontenc}",
#        r"\usepackage{helvet}",
#        r"\renewcommand{\familydefault}{\sfdefault}",
#        r"\usepackage[helvet]{sfmath}",
#        r"\everymath={\sf}",
#        r'\centering',
#        ]))


############### NETWORK ############### {{{1

def build_communication_network(
        df: pd.DataFrame,
        *,
        neighbors_col: str = "neighbors_list",
        id_col: str = "robot_id",
        weight: bool = True,
        directed: bool = False,
        filter_it: int | None = None,
        filter_time: float | None = None,
) -> nx.Graph | nx.DiGraph:
    """
    Build a NetworkX communication graph from a diffusion-log dataframe.

    Each row is treated as “robot *id_col* **heard** robot(s) in *neighbors_col*”.
    The function parses the comma-separated neighbour IDs and adds one edge
    (or increments its ``weight``) for every observation.

    Parameters
    ----------
    df : DataFrame
        Must contain the columns *id_col* and *neighbors_col*.
    neighbors_col : str, default ``"neighbors_list"``
        Column holding the comma-separated neighbour IDs.
    id_col : str, default ``"robot_id"``
        Column with the focal robot identifier.
    weight : bool, default **True**
        When *True*, the edge attribute ``weight`` is the number of times the
        pair was observed; otherwise every edge has weight = 1.
    directed : bool, default **False**
        If *True* return a ``DiGraph`` (A→B distinct from B→A); otherwise
        return an undirected ``Graph``.
    filter_it : int | None, default **None**
        If given, keep only rows whose ``current_it`` equals *filter_it*.
    filter_time : float | None, default **None**
        If given, keep only rows whose ``time`` equals *filter_time*.
        (Useful when your log stores full timelines.)
    Returns
    -------
    G : networkx.Graph or networkx.DiGraph
        The resulting communication network.
    """

    # ─── 1) optional slicing ─────────────────────────────────────────────
    df_sel = df
    if filter_it is not None:
        df_sel = df_sel[df_sel["current_it"] == filter_it]
    if filter_time is not None:
        df_sel = df_sel[df_sel["time"] == filter_time]
    if df_sel.empty:
        raise ValueError("No rows matched the requested slice.")

    # ─── 2) pick graph type and init ────────────────────────────────────
    G: nx.Graph | nx.DiGraph = nx.DiGraph() if directed else nx.Graph()

    # ─── 3) iterate over rows, parse neighbour lists ────────────────────
    for src, nbrs in zip(df_sel[id_col], df_sel[neighbors_col]):
        if pd.isna(nbrs) or str(nbrs).strip() == "":
            continue
        for nb_str in str(nbrs).split(","):
            nb_str = nb_str.strip()
            if nb_str == "":
                continue
            try:
                dst = int(nb_str)
            except ValueError:
                continue        # skip malformed IDs

            if weight:
                # increment existing weight or start at 1
                if G.has_edge(src, dst):
                    G[src][dst]["weight"] += 1
                else:
                    G.add_edge(src, dst, weight=1)
            else:
                G.add_edge(src, dst, weight=1)

    return G


def compute_network_statistics(
        G: nx.Graph | nx.DiGraph,
        *,
        return_all_eigs: bool = False,
) -> dict[str, float | int | list[float]]:
    """
    Compute global metrics for the *communication* network.

    Parameters
    ----------
    G : nx.Graph or nx.DiGraph
        A (possibly weighted) NetworkX graph produced by
        ``build_communication_network``.
    return_all_eigs : bool, default **False**
        If ``True`` return the *full* spectrum of the symmetric Laplacian.
        Otherwise only λ₂, λ₃ and the largest eigenvalue are reported.

    Returns
    -------
    stats : dict
        {
          "diameter"               : float | None,
          "laplacian_radius"       : float,
          "laplacian_lambda_2"     : float,
          "laplacian_lambda_3"     : float | None,
          "laplacian_spectral_gap" : float,
          "n_connected_components" : int,
          "avg_clustering"         : float,
          "laplacian_eigenvalues"  : list[float] | None,
        }

    Notes
    -----
    * For disconnected graphs the diameter is returned for the *largest*
      connected component (the standard definition is ∞ otherwise).
    * “Spectral gap” = λ₂ – λ₁, where λ₁ = 0 for any Laplacian.
    """
    stats: dict[str, float | int | list[float] | None] = {}

    # 1) connected-component information ―――――――――――――――――――――――――――――――
    cc_subgraphs = (G.subgraph(c).copy() for c in nx.connected_components(G))
    largest_cc   = max(cc_subgraphs, key=len)
    stats["n_connected_components"] = nx.number_connected_components(G)

    # 2) diameter of the largest CC (undefined for single-node CCs)
    stats["diameter"] = (
        nx.diameter(largest_cc) if largest_cc.number_of_nodes() > 1 else 0
    )

    # 3) clustering coefficient (unweighted, undirected view)
    stats["avg_clustering"] = nx.average_clustering(G.to_undirected())

    # 4) Laplacian eigen-analysis ――――――――――――――――――――――――――――――――――――――
    #    Use the *symmetric* Laplacian so results match theory for both
    #    weighted and unweighted graphs.
    L = nx.normalized_laplacian_matrix(G).astype(float)

    n = G.number_of_nodes()
    # Compute λ₁ (=0), λ₂, λ₃ and λ_max efficiently
    # ------------------------------------------------
    # Small graphs: dense solve for convenience
    if n <= 500:
        eigvals = np.linalg.eigvalsh(L.toarray())
    else:
        # Large graphs: sparse solves
        # – smallest three eigenvalues
        eig_small = eigsh(L, k=3, which="SM", return_eigenvectors=False)
        # – largest eigenvalue
        eig_largest = eigsh(L, k=1, which="LA", return_eigenvectors=False)
        eigvals = np.concatenate([eig_small, eig_largest])

    eigvals.sort()
    λ1 = eigvals[0]          # should be ≈ 0
    λ2 = eigvals[1] if len(eigvals) > 1 else None
    λ3 = eigvals[2] if len(eigvals) > 2 else None
    λ_max = eigvals[-1]

    stats["laplacian_radius"]       = λ_max
    stats["laplacian_lambda_2"]     = λ2
    stats["laplacian_lambda_3"]     = λ3
    stats["laplacian_spectral_gap"] = (λ2 - λ1) if λ2 is not None else None
    stats["laplacian_eigenvalues"]  = eigvals.tolist() if return_all_eigs else None

    return stats


def aggregate_network_statistics_by_arena(
        df: pd.DataFrame,
        *,
        neighbors_col: str = "neighbors_list",
        id_col: str = "robot_id",
        weight: bool = True,
        directed: bool = False,
        filter_it: int | None = None,
        filter_time: float | None = None,
        verbose: bool = False,
) -> dict[str, dict[str, float | int]]:
    """
    Average communication-network metrics **run-wise** and return an arena-wise
    dictionary that also carries sample standard-deviations (suffix “_std”)
    plus *normalised* λ₂, λ₃ (value / max across arenas).

    Returns
    -------
    {
      arena_file → {
        '<metric>_mean' : float,
        '<metric>_std'  : float,
        'laplacian_lambda_2_norm': float,
        'laplacian_lambda_3_norm': float,
        ...
      }
    }
    """
    # ─── 1) gather per-run statistics ──────────────────────────────────
    arena_stats: dict[str, list[dict]] = {}

    for arena, df_a in df.groupby("arena_file", sort=False):
        arena_stats[arena] = []

        for run, df_r in df_a.groupby("run", sort=False):
            G = build_communication_network(
                    df_r,
                    neighbors_col=neighbors_col,
                    id_col=id_col,
                    weight=weight,
                    directed=directed,
                    filter_it=filter_it,
                    filter_time=filter_time,
            )
            try:
                arena_stats[arena].append(compute_network_statistics(G))
            except ValueError:            # empty slice / single node etc.
                if verbose:
                    print(f"skip arena={arena} run={run} (no data)")
                continue

    # ─── 2) compute per-arena mean & std ───────────────────────────────
    by_arena: dict[str, dict[str, float | int]] = {}

    for arena, run_stats in arena_stats.items():
        if not run_stats:
            continue

        # collect keys once
        keys = run_stats[0].keys()
        arena_dict: dict[str, float] = {}

        for k in keys:
            # ignore list-valued fields (full spectra) for mean/std
            if isinstance(run_stats[0][k], list):
                continue

            vals = np.asarray([s[k] for s in run_stats if s[k] is not None],
                              dtype=float)
            if vals.size == 0:
                continue
            arena_dict[f"{k}_mean"] = float(vals.mean())
            arena_dict[f"{k}_std"]  = float(vals.std(ddof=1)) \
                                       if vals.size > 1 else 0.0

        by_arena[arena] = arena_dict

    # ─── 3) normalise λ₂ and λ₃ across arenas ──────────────────────────
    lambda2_means = [d.get("laplacian_lambda_2_mean")
                     for d in by_arena.values()
                     if d.get("laplacian_lambda_2_mean") is not None]
    lambda3_means = [d.get("laplacian_lambda_3_mean")
                     for d in by_arena.values()
                     if d.get("laplacian_lambda_3_mean") is not None]

    λ2_max = max(lambda2_means) if lambda2_means else None
    λ3_max = max(lambda3_means) if lambda3_means else None

    for arena, stats in by_arena.items():
        if λ2_max and "laplacian_lambda_2_mean" in stats:
            stats["laplacian_lambda_2_norm"] = \
                stats["laplacian_lambda_2_mean"] / λ2_max
        if λ3_max and "laplacian_lambda_3_mean" in stats:
            stats["laplacian_lambda_3_norm"] = \
                stats["laplacian_lambda_3_mean"] / λ3_max

    return by_arena


############### MAIN ############### {{{1

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate network-related plots from feather files or CSV files (from log_parser.py)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
File Format Support:
  - Feather files (.feather): Original format with embedded metadata
  - CSV files (.csv): Generated by log_parser.py
  
Examples:
  # Feather file (original usage)
  %(prog)s -i results/result.feather -o plots/ -a arenas/
  
  # CSV files from log_parser.py
  %(prog)s -i combined_diffusion_data.csv -f final_lambdas_summary.csv -o plots/
  %(prog)s -i single_file_diffusion_data.csv -o plots/  # Auto-detect final lambdas
  
  # Additional options
  %(prog)s -i data.csv --max-iterations 10 --exclude-arenas star triangle
        """
    )
    
    # Primary input (support both old and new parameter names)
    parser.add_argument('-i', '--input-file', '--inputFile', required=True,
                       help='Path to input file (.feather or .csv)')
    
    # CSV-specific parameter
    parser.add_argument('-f', '--final-lambdas-csv', 
                       help='Path to final lambdas CSV file (for CSV input only)')
    
    # Output directory (support both parameter names)
    parser.add_argument('-o', '--output-dir', '--outputDir', default="plots", 
                       help='Directory for output plot files (default: plots)')
    
    # Arenas directory (support both parameter names)
    parser.add_argument('-a', '--arenas-dir', '--arenasDir', default="arenas", 
                       help='Directory containing arena icon files (default: arenas)')
    
    # Additional options
    parser.add_argument('--max-iterations', type=int,
                       help='Maximum number of iterations to plot')
    parser.add_argument('--exclude-arenas', nargs='+',
                       help='List of arena types to exclude from plots')
    parser.add_argument('--error-mode', choices=['sd', 'pi'], default='sd',
                       help='Error representation: sd (standard deviation) or pi (percentile intervals)')
    
    args = parser.parse_args()

    # Load data (automatically detects format)
    try:
        df, config = load_data(args.input_file, args.final_lambdas_csv)
    except Exception as e:
        print(f"Error loading data: {e}")
        exit(1)
    
    print(f"Loaded {len(df)} data points")
    print(f"Arenas found: {sorted(df['arena_file'].unique())}")
    print(f"Iterations: {df['current_it'].min()} to {df['current_it'].max()}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print("Computing network statistics...")
    stats_t0 = aggregate_network_statistics_by_arena(df, weight=False, directed=False, filter_it=0)
    pprint.pprint(stats_t0)

#    # Generate confusion matrix plot
#    print("Generating confusion matrix plot...")
#    confusion_mat_plot_df(df,
#                          output_dir=args.output_dir,
#                          colors_dict=colors_dict,
#                          icons_dir=args.arenas_dir,
#                          ordered_class_names=list(colors_dict.keys()))


# MODELINE "{{{1
# vim:expandtab:softtabstop=4:shiftwidth=4:fileencoding=utf-8
# vim:foldmethod=marker
