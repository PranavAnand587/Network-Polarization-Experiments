"""
Complete Analysis Pipeline
Runs all experiments and generates all visualizations in sequence.
"""

import subprocess
import sys
import os

def run_script(script_path, description):
    """Run a Python script and report status."""
    print(f"\n{'='*70}")
    print(f"Running: {description}")
    print(f"Script: {script_path}")
    print('='*70)
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=False,
            text=True
        )
        
        if result.returncode == 0:
            print(f"[OK] {description} completed successfully")
            return True
        else:
            print(f"[FAIL] {description} failed with exit code {result.returncode}")
            return False
    except Exception as e:
        print(f"[ERROR] Error running {description}: {e}")
        return False

def main():
    print("==================================================================")
    print("  Community Detection and Ideological Polarization                ")
    print("  Complete Analysis Pipeline                                      ")
    print("==================================================================")
    
    pipeline = [
        # Experiments
        ("experiments/experiment_1_enhanced.py", "Experiment 1: Enhanced Baseline (with metrics over time)"),
        ("experiments/experiment_2_topology.py", "Experiment 2: Topology Comparison"),
        ("experiments/experiment_3_intervention.py", "Experiment 3: Intervention Strategies"),
        
        # Visualizations
        ("scripts/plot_enhanced.py", "Enhanced Plots (diffusion, metrics, statistics)"),
        ("scripts/visualize_networks.py", "Network Visualizations (all topologies)"),
        ("scripts/statistical_analysis.py", "Statistical Analysis (hypothesis testing)"),
        ("scripts/create_summary_figure.py", "Summary Figure (4-panel publication figure)"),
    ]
    
    results = []
    
    for script, description in pipeline:
        success = run_script(script, description)
        results.append((description, success))
    
    # Summary
    print(f"\n{'='*70}")
    print("PIPELINE SUMMARY")
    print('='*70)
    
    for description, success in results:
        status = "[OK]" if success else "[FAIL]"
        print(f"{status}: {description}")
    
    total = len(results)
    successful = sum(1 for _, success in results if success)
    
    print(f"\n{successful}/{total} steps completed successfully")
    
    if successful == total:
        print("\nAll analysis steps finished successfully!")
        print("\nGenerated outputs:")
        print("  - data/experiment_1_enhanced_results.csv")
        print("  - data/experiment_1_enhanced_timeseries.csv")
        print("  - data/experiment_2_results.csv")
        print("  - data/*.png (all visualizations)")
        print("\nNext steps:")
        print("  - Review data/ folder for all outputs")
        print("  - Check walkthrough.md for detailed results")
        print("  - See README.md for documentation")
    else:
        print(f"\nWARNING: {total - successful} steps failed. Check output above for details.")
    
    print(f"\n{'='*70}\n")

if __name__ == "__main__":
    main()
