import sys
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.graph_generator import GraphGenerator
from src.opinion_model import OpinionInitializer
from src.diffusion import CompetingDiffusionModel
from src.metrics import MetricsCalculator

def parameter_sweep_beta():
    """Test how infection probability β affects polarization."""
    print("Running β parameter sweep...")
    
    beta_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    topologies = ['ER', 'BA', 'WS', 'SBM']
    repeats = 5
    n = 500  # Smaller for speed
    
    results = []
    
    for topo in topologies:
        print(f"\nTopology: {topo}")
        
        for beta in beta_values:
            print(f"  β = {beta:.1f}", end='')
            
            for rep in range(repeats):
                seed = 1000 + rep
                
                # Generate graph
                if topo == 'ER':
                    G = GraphGenerator.generate_erdos_renyi(n, p=0.02, seed=seed)
                elif topo == 'BA':
                    G = GraphGenerator.generate_barabasi_albert(n, m=5, seed=seed)
                elif topo == 'WS':
                    G = GraphGenerator.generate_watts_strogatz(n, k=10, p=0.1, seed=seed)
                elif topo == 'SBM':
                    G = GraphGenerator.generate_sbm(n, [n//2, n//2], p_in=0.04, p_out=0.005, seed=seed)
                
                # Seeds
                seeds_A = OpinionInitializer.assign_seeds(G, 25, strategy='random', seed=seed)
                remaining = list(set(G.nodes()) - set(seeds_A))
                rng = np.random.default_rng(seed)
                seeds_B = list(rng.choice(remaining, size=25, replace=False))
                
                # Diffusion
                final_state, _ = CompetingDiffusionModel.simulate_independent_cascade(
                    G, seeds_A, seeds_B, beta=beta, record_times=False, rng_seed=seed
                )
                
                # Metrics
                modularity = MetricsCalculator.calculate_modularity(G, final_state)
                rwc = MetricsCalculator.calculate_rwc(G, final_state, seed=seed)
                
                results.append({
                    'topology': topo,
                    'beta': beta,
                    'repeat': rep,
                    'modularity': modularity,
                    'rwc': rwc
                })
            
            print(' ✓')
    
    # Save results
    os.makedirs('data', exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv('data/parameter_sweep_beta.csv', index=False)
    print(f"\nSaved data/parameter_sweep_beta.csv")
    
    return df

def parameter_sweep_initial_skew():
    """Test how initial opinion distribution affects polarization."""
    print("\nRunning initial skew parameter sweep...")
    
    skew_values = [0.3, 0.4, 0.5, 0.6, 0.7]  # Fraction supporting A
    repeats = 5
    n = 500
    
    results = []
    
    for skew in skew_values:
        print(f"  Skew = {skew:.1f}", end='')
        
        for rep in range(repeats):
            seed = 2000 + rep
            
            # WS graph
            G = GraphGenerator.generate_watts_strogatz(n, k=10, p=0.1, seed=seed)
            
            # Skewed seeds
            num_A = int(50 * skew)
            num_B = 50 - num_A
            
            seeds_A = OpinionInitializer.assign_seeds(G, num_A, strategy='random', seed=seed)
            remaining = list(set(G.nodes()) - set(seeds_A))
            rng = np.random.default_rng(seed)
            seeds_B = list(rng.choice(remaining, size=num_B, replace=False))
            
            # Diffusion
            final_state, _ = CompetingDiffusionModel.simulate_independent_cascade(
                G, seeds_A, seeds_B, beta=0.3, record_times=False, rng_seed=seed
            )
            
            # Metrics
            modularity = MetricsCalculator.calculate_modularity(G, final_state)
            
            # Count final opinions
            counts = {1: 0, 2: 0}
            for op in final_state.values():
                if op in counts:
                    counts[op] += 1
            
            results.append({
                'initial_skew': skew,
                'repeat': rep,
                'modularity': modularity,
                'final_A': counts[1],
                'final_B': counts[2]
            })
        
        print(' ✓')
    
    df = pd.DataFrame(results)
    df.to_csv('data/parameter_sweep_skew.csv', index=False)
    print(f"Saved data/parameter_sweep_skew.csv")
    
    return df

def plot_parameter_sweeps():
    """Create visualizations for parameter sweeps."""
    
    # Beta sweep
    if os.path.exists('data/parameter_sweep_beta.csv'):
        df_beta = pd.read_csv('data/parameter_sweep_beta.csv')
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Modularity vs Beta
        ax = axes[0]
        for topo in df_beta['topology'].unique():
            data = df_beta[df_beta['topology'] == topo]
            grouped = data.groupby('beta')['modularity'].agg(['mean', 'std'])
            ax.plot(grouped.index, grouped['mean'], marker='o', label=topo, linewidth=2)
            ax.fill_between(grouped.index, 
                           grouped['mean'] - grouped['std'],
                           grouped['mean'] + grouped['std'],
                           alpha=0.2)
        
        ax.set_xlabel('Infection Probability (β)', fontsize=12)
        ax.set_ylabel('Modularity (Q)', fontsize=12)
        ax.set_title('Effect of β on Echo Chamber Formation', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # RWC vs Beta
        ax = axes[1]
        for topo in df_beta['topology'].unique():
            data = df_beta[df_beta['topology'] == topo]
            grouped = data.groupby('beta')['rwc'].agg(['mean', 'std'])
            ax.plot(grouped.index, grouped['mean'], marker='o', label=topo, linewidth=2)
            ax.fill_between(grouped.index, 
                           grouped['mean'] - grouped['std'],
                           grouped['mean'] + grouped['std'],
                           alpha=0.2)
        
        ax.set_xlabel('Infection Probability (β)', fontsize=12)
        ax.set_ylabel('RWC Score', fontsize=12)
        ax.set_title('Effect of β on Controversy', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('data/parameter_sweep_beta_plot.png', dpi=150, bbox_inches='tight')
        print("Saved data/parameter_sweep_beta_plot.png")
        plt.close()
    
    # Skew sweep
    if os.path.exists('data/parameter_sweep_skew.csv'):
        df_skew = pd.read_csv('data/parameter_sweep_skew.csv')
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Modularity vs Skew
        ax = axes[0]
        grouped = df_skew.groupby('initial_skew')['modularity'].agg(['mean', 'std'])
        ax.plot(grouped.index, grouped['mean'], marker='o', color='purple', linewidth=2)
        ax.fill_between(grouped.index, 
                       grouped['mean'] - grouped['std'],
                       grouped['mean'] + grouped['std'],
                       alpha=0.3, color='purple')
        
        ax.set_xlabel('Initial Opinion Skew (fraction for A)', fontsize=12)
        ax.set_ylabel('Modularity (Q)', fontsize=12)
        ax.set_title('Effect of Initial Skew on Polarization', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Final distribution
        ax = axes[1]
        grouped = df_skew.groupby('initial_skew').agg({
            'final_A': ['mean', 'std'],
            'final_B': ['mean', 'std']
        })
        
        x = grouped.index
        ax.plot(x, grouped['final_A']['mean'], marker='o', label='Final A', 
               color='#2E86AB', linewidth=2)
        ax.plot(x, grouped['final_B']['mean'], marker='s', label='Final B', 
               color='#A23B72', linewidth=2)
        
        ax.set_xlabel('Initial Opinion Skew (fraction for A)', fontsize=12)
        ax.set_ylabel('Final Adopter Count', fontsize=12)
        ax.set_title('Final Opinion Distribution', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('data/parameter_sweep_skew_plot.png', dpi=150, bbox_inches='tight')
        print("Saved data/parameter_sweep_skew_plot.png")
        plt.close()

if __name__ == "__main__":
    print("="*60)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("="*60)
    
    # Run sweeps
    df_beta = parameter_sweep_beta()
    df_skew = parameter_sweep_initial_skew()
    
    # Plot results
    print("\nGenerating plots...")
    plot_parameter_sweeps()
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)
