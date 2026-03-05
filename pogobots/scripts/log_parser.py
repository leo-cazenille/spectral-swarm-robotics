#!/usr/bin/env python3

import pandas as pd
import re
import os
import glob
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Union

def parse_log_content(content: str, filename: str, max_iterations: int = None) -> Dict:
    """
    Parse log file content and extract diffusion data and final lambda values.

    Args:
        content: Content of the log file as string
        filename: Name of the log file

    Returns:
        Dictionary containing:
        - 'diffusion_data': DataFrame with diffusion steps data
        - 'final_lambdas': List of final lambda values for each iteration
        - 'file_info': Dictionary with file metadata
    """

    # Extract file info from filename
    # Pattern: log-ARENA-DATE-ROBOT_ID.log
    #file_pattern = r'log-([^-]+)-([^-]+)-(\d+)\.log'
    file_pattern = r'log-([^-]+)-([^-]+)-P(\d+)\.log'
    match = re.match(file_pattern, filename)

    if match:
        arena, date, robot_id = match.groups()
        file_info = {
            'filename': filename,
            'arena': arena,
            'date': date,
            'robot_id': int(robot_id)
        }
    else:
        file_info = {'filename': filename, 'arena': None, 'date': None, 'robot_id': None}

    # Find all iterations
    iterations = re.findall(r'BEGIN ITERATION it=(\d+).*?END ITERATION: avg_lambda:([\d.]+)', content, re.DOTALL)

    # Apply max_iterations limit if specified
    if max_iterations is not None and max_iterations > 0:
        iterations = iterations[:max_iterations]

    diffusion_steps = []
    final_lambdas = []

    for iteration_num, final_lambda in iterations:
        iteration_num = int(iteration_num)
        final_lambda = float(final_lambda)
        final_lambdas.append(final_lambda)

        # Extract the diffusion section for this iteration
        diffusion_pattern = rf'BEGIN ITERATION it={iteration_num}.*?it={iteration_num} DIFFUSION(.*?)END DIFFUSION'
        diffusion_match = re.search(diffusion_pattern, content, re.DOTALL)

        if diffusion_match:
            diffusion_content = diffusion_match.group(1)

            # Extract step data using regex
            # Pattern: step X t=Y s_0=Z ls_nb_points_0=W stopped=A,B,C lambda=L
            step_pattern = r'step (\d+) t=([\d.]+) s_0=([-\d.]+) ls_nb_points_0=(\d+)\s+stopped=([0-9,]+)\s+lambda=([\d.]+)'

            steps = re.findall(step_pattern, diffusion_content)

            for step_data in steps:
                step_num, t_val, s0_val, nb_points, stopped_str, lambda_val = step_data

                # Extract nb_neighbors from the line before the step
                # Look for the line with next_s nb_neighbors=X that precedes this step
                step_context_pattern = rf'next_s nb_neighbors=(\d+).*?step {step_num} t={re.escape(t_val)}'
                nb_neighbors_match = re.search(step_context_pattern, diffusion_content, re.DOTALL)

                nb_neighbors = int(nb_neighbors_match.group(1)) if nb_neighbors_match else None

                diffusion_steps.append({
                    'iteration': iteration_num,
                    'step': int(step_num),
                    'nb_neighbors': nb_neighbors,
                    't': float(t_val),
                    's_0': float(s0_val),
                    'ls_nb_points_0': int(nb_points),
                    'stopped': stopped_str,
                    'lambda': float(lambda_val),
                    'filename': filename,
                    'arena': file_info['arena'],
                    'date': file_info['date'],
                    'robot_id': file_info['robot_id']
                })

    # Create DataFrame
    diffusion_df = pd.DataFrame(diffusion_steps)

    return {
        'diffusion_data': diffusion_df,
        'final_lambdas': final_lambdas,
        'file_info': file_info
    }

def parse_log_file(file_path: str, max_iterations: int = None) -> Dict:
    """
    Parse a single log file and extract diffusion data and final lambda values.

    Args:
        file_path: Path to the log file

    Returns:
        Dictionary containing parsed data
    """

    try:
        with open(file_path, 'r') as f:
            content = f.read()

        return parse_log_content(content, os.path.basename(file_path), max_iterations)

    except Exception as e:
        print(f"Error parsing file {file_path}: {e}")
        return {
            'diffusion_data': pd.DataFrame(),
            'final_lambdas': [],
            'file_info': {'filename': os.path.basename(file_path), 'arena': None, 'date': None, 'robot_id': None}
        }

def parse_directory(directory_path: str, max_iterations: int = None) -> Dict:
    """
    Parse all log files in a directory and combine the results.

    Args:
        directory_path: Path to directory containing log files

    Returns:
        Dictionary containing:
        - 'combined_diffusion_data': Combined DataFrame with all diffusion data
        - 'final_lambdas_summary': DataFrame with final lambdas per file and iteration
        - 'file_info_summary': DataFrame with file metadata
    """

    # Find all log files in directory
    log_pattern = os.path.join(directory_path, "log-*-*-*.log")
    log_files = glob.glob(log_pattern)

    if not log_files:
        print(f"No log files found in directory: {directory_path}")
        print(f"Looking for pattern: {log_pattern}")
        return {
            'combined_diffusion_data': pd.DataFrame(),
            'final_lambdas_summary': pd.DataFrame(),
            'file_info_summary': pd.DataFrame()
        }

    print(f"Found {len(log_files)} log files in {directory_path}")

    all_diffusion_data = []
    all_final_lambdas = []
    all_file_info = []

    for file_path in sorted(log_files):
        print(f"Processing: {os.path.basename(file_path)}")

        try:
            parsed_data = parse_log_file(file_path, max_iterations)

            # Collect diffusion data
            if not parsed_data['diffusion_data'].empty:
                all_diffusion_data.append(parsed_data['diffusion_data'])

            # Collect final lambdas with file info
            for i, final_lambda in enumerate(parsed_data['final_lambdas']):
                all_final_lambdas.append({
                    'filename': parsed_data['file_info']['filename'],
                    'arena': parsed_data['file_info']['arena'],
                    'date': parsed_data['file_info']['date'],
                    'robot_id': parsed_data['file_info']['robot_id'],
                    'iteration': i,
                    'final_lambda': final_lambda
                })

            # Collect file info
            all_file_info.append(parsed_data['file_info'])

        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            continue

    # Combine all data
    combined_diffusion_df = pd.concat(all_diffusion_data, ignore_index=True) if all_diffusion_data else pd.DataFrame()
    final_lambdas_df = pd.DataFrame(all_final_lambdas)
    file_info_df = pd.DataFrame(all_file_info)

    return {
        'combined_diffusion_data': combined_diffusion_df,
        'final_lambdas_summary': final_lambdas_df,
        'file_info_summary': file_info_df
    }

def create_summary_statistics(parsed_data: Dict) -> Dict:
    """
    Create summary statistics from parsed diffusion data.

    Args:
        parsed_data: Result from parse_directory or parse_log_file

    Returns:
        Dictionary with summary statistics
    """

    if 'combined_diffusion_data' in parsed_data:
        df = parsed_data['combined_diffusion_data']
        final_lambdas_df = parsed_data['final_lambdas_summary']
    else:
        df = parsed_data['diffusion_data']
        final_lambdas_df = pd.DataFrame({
            'final_lambda': parsed_data['final_lambdas'],
            'iteration': range(len(parsed_data['final_lambdas'])),
            'filename': parsed_data['file_info']['filename']
        })

    if df.empty:
        return {'error': 'No diffusion data found'}

    summary = {
        'general_stats': {
            'total_files': df['filename'].nunique(),
            'total_iterations': df['iteration'].nunique(),
            'total_steps': len(df),
            'unique_arenas': df['arena'].unique().tolist(),
            'date_range': [df['date'].min(), df['date'].max()],
            'robot_ids': sorted(df['robot_id'].dropna().unique().tolist())
        },
        'diffusion_stats': {
            't_range': [df['t'].min(), df['t'].max()],
            's_0_range': [df['s_0'].min(), df['s_0'].max()],
            'lambda_range': [df['lambda'].min(), df['lambda'].max()],
            'avg_steps_per_iteration': df.groupby(['filename', 'iteration']).size().mean(),
            'nb_neighbors_distribution': df['nb_neighbors'].value_counts().to_dict()
        },
        'final_lambda_stats': {
            'mean_final_lambda': final_lambdas_df['final_lambda'].mean(),
            'std_final_lambda': final_lambdas_df['final_lambda'].std(),
            'min_final_lambda': final_lambdas_df['final_lambda'].min(),
            'max_final_lambda': final_lambdas_df['final_lambda'].max(),
            'final_lambda_by_arena': final_lambdas_df.groupby('arena')['final_lambda'].agg(['mean', 'std', 'count']).to_dict() if 'arena' in final_lambdas_df.columns else {}
        }
    }

    return summary

def export_to_csv(parsed_data: Dict, output_dir: str = ".") -> Dict[str, str]:
    """
    Export parsed data to CSV files.

    Args:
        parsed_data: Result from parse_directory or parse_log_file
        output_dir: Directory to save CSV files

    Returns:
        Dictionary with file paths of exported CSV files
    """

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    exported_files = {}

    if 'combined_diffusion_data' in parsed_data:
        # Multiple files case
        diffusion_file = os.path.join(output_dir, "combined_diffusion_data.csv")
        parsed_data['combined_diffusion_data'].to_csv(diffusion_file, index=False)
        exported_files['diffusion_data'] = diffusion_file

        final_lambdas_file = os.path.join(output_dir, "final_lambdas_summary.csv")
        parsed_data['final_lambdas_summary'].to_csv(final_lambdas_file, index=False)
        exported_files['final_lambdas'] = final_lambdas_file

        file_info_file = os.path.join(output_dir, "file_info_summary.csv")
        parsed_data['file_info_summary'].to_csv(file_info_file, index=False)
        exported_files['file_info'] = file_info_file

    else:
        # Single file case
        filename_base = parsed_data['file_info']['filename'].replace('.log', '')

        diffusion_file = os.path.join(output_dir, f"{filename_base}_diffusion_data.csv")
        parsed_data['diffusion_data'].to_csv(diffusion_file, index=False)
        exported_files['diffusion_data'] = diffusion_file

        # Create final lambdas DataFrame for single file
        final_lambdas_df = pd.DataFrame({
            'iteration': range(len(parsed_data['final_lambdas'])),
            'final_lambda': parsed_data['final_lambdas'],
            'filename': parsed_data['file_info']['filename'],
            'arena': parsed_data['file_info']['arena'],
            'date': parsed_data['file_info']['date'],
            'robot_id': parsed_data['file_info']['robot_id']
        })

        final_lambdas_file = os.path.join(output_dir, f"{filename_base}_final_lambdas.csv")
        final_lambdas_df.to_csv(final_lambdas_file, index=False)
        exported_files['final_lambdas'] = final_lambdas_file

    return exported_files

def print_summary_statistics(summary: Dict):
    """Print summary statistics in a formatted way."""

    if 'error' in summary:
        print(f"Error: {summary['error']}")
        return

    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)

    for category, stats in summary.items():
        print(f"\n{category.replace('_', ' ').upper()}")
        print("-" * 40)

        for key, value in stats.items():
            if isinstance(value, dict):
                print(f"{key.replace('_', ' ').title()}:")
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, float):
                        print(f"  {subkey}: {subvalue:.6f}")
                    else:
                        print(f"  {subkey}: {subvalue}")
            elif isinstance(value, float):
                print(f"{key.replace('_', ' ').title()}: {value:.6f}")
            else:
                print(f"{key.replace('_', ' ').title()}: {value}")

def main():
    """Main function to handle command line arguments and execute parsing."""

    parser = argparse.ArgumentParser(
        description="Parse diffusion experiment log files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s ./logs/                          # Process all logs in directory
  %(prog)s log-disk-20250519_1418-13.log    # Process single file
  %(prog)s ./logs/ --output ./results/      # Specify output directory
  %(prog)s ./logs/ --summary                # Generate summary statistics
  %(prog)s ./logs/ --max-iterations 5           # Process only first 5 iterations per file
  %(prog)s log-disk-20250519_1418-13.log -m 3   # Process single file, max 3 iterations
        """
    )

    parser.add_argument(
        'input_path',
        help='Path to a directory containing log files or a single log file'
    )

    parser.add_argument(
        '--output', '-o',
        default='.',
        help='Output directory for CSV files (default: current directory)'
    )

    parser.add_argument(
        '--summary', '-s',
        action='store_true',
        help='Generate and display summary statistics'
    )

    parser.add_argument(
        '--no-export',
        action='store_true',
        help='Do not export CSV files, only process and optionally show summary'
    )

    parser.add_argument(
        '--max-iterations', '-m',
        type=int,
        default=None,
        help='Maximum number of iterations to process per file (default: process all)'
    )

    args = parser.parse_args()

    # Validate input path
    input_path = Path(args.input_path)
    if not input_path.exists():
        print(f"Error: Input path '{args.input_path}' does not exist.")
        sys.exit(1)

    if args.max_iterations is not None and args.max_iterations <= 0:
        print("Error: --max-iterations must be a positive integer.")
        sys.exit(1)

    # Process input
    if input_path.is_dir():
        print(f"Processing directory: {args.input_path}")
        parsed_data = parse_directory(args.input_path, args.max_iterations)

        if parsed_data['combined_diffusion_data'].empty:
            print("No data found in the directory.")
            sys.exit(1)

        print(f"\nProcessed {len(parsed_data['file_info_summary'])} files")
        print(f"Total diffusion steps: {len(parsed_data['combined_diffusion_data'])}")
        print(f"Total final lambda values: {len(parsed_data['final_lambdas_summary'])}")

    elif input_path.is_file():
        print(f"Processing single file: {args.input_path}")
        parsed_data = parse_log_file(args.input_path, args.max_iterations)

        if parsed_data['diffusion_data'].empty:
            print("No data found in the file.")
            sys.exit(1)

        print(f"\nProcessed 1 file")
        print(f"Total diffusion steps: {len(parsed_data['diffusion_data'])}")
        print(f"Total final lambda values: {len(parsed_data['final_lambdas'])}")

    else:
        print(f"Error: '{args.input_path}' is neither a file nor a directory.")
        sys.exit(1)

    # Generate summary statistics if requested
    if args.summary:
        summary = create_summary_statistics(parsed_data)
        print_summary_statistics(summary)

    # Export to CSV unless disabled
    if not args.no_export:
        print(f"\nExporting data to: {args.output}")
        exported_files = export_to_csv(parsed_data, args.output)

        print("\nExported files:")
        for key, filepath in exported_files.items():
            file_size = os.path.getsize(filepath)
            print(f"  {key}: {filepath} ({file_size:,} bytes)")

    print("\nProcessing completed successfully!")

if __name__ == "__main__":
    main()

