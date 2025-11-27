import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

def statistical_analysis_topologies():
    """
    Perform statistical tests comparing topologies.
    """
    data_path = 'data/experiment_2_results.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        print("Run experiment_2_topology.py first")
        return
    
    df = pd.read_csv(data_path)
    
    print("="*70)
    print("STATISTICAL ANALYSIS: TOPOLOGY COMPARISON")
    print("="*70)
    
    # Descriptive statistics
    print("\n1. DESCRIPTIVE STATISTICS")
    print("-"*70)
    
    for metric in ['modularity', 'rwc']:
        print(f"\n{metric.upper()}:")
        summary = df.groupby('topology')[metric].agg(['count', 'mean', 'std', 'min', 'max'])
        print(summary.to_string())
    
    # Kruskal-Wallis test (non-parametric ANOVA)
    print("\n\n2. KRUSKAL-WALLIS TEST (Overall difference)")
    print("-"*70)
    
    for metric in ['modularity', 'rwc']:
        groups = [df[df['topology'] == topo][metric].values 
                 for topo in df['topology'].unique()]
        
        h_stat, p_value = stats.kruskal(*groups)
        
        print(f"\n{metric.upper()}:")
        print(f"  H-statistic: {h_stat:.4f}")
        print(f"  p-value: {p_value:.6f}")
        
        if p_value < 0.001:
            print(f"  Result: Highly significant (p < 0.001) ***")
        elif p_value < 0.01:
            print(f"  Result: Very significant (p < 0.01) **")
        elif p_value < 0.05:
            print(f"  Result: Significant (p < 0.05) *")
        else:
            print(f"  Result: Not significant (p >= 0.05)")
    
    # Pairwise Mann-Whitney U tests
    print("\n\n3. PAIRWISE MANN-WHITNEY U TESTS")
    print("-"*70)
    
    topologies = df['topology'].unique()
    
    for metric in ['modularity', 'rwc']:
        print(f"\n{metric.upper()}:")
        print(f"{'Comparison':<20} {'U-stat':<12} {'p-value':<12} {'Significance':<15} {'Effect Size':<12}")
        print("-"*70)
        
        for i, topo1 in enumerate(topologies):
            for topo2 in topologies[i+1:]:
                data1 = df[df['topology'] == topo1][metric].values
                data2 = df[df['topology'] == topo2][metric].values
                
                u_stat, p_value = stats.mannwhitneyu(data1, data2, alternative='two-sided')
                
                # Calculate effect size (rank-biserial correlation)
                n1, n2 = len(data1), len(data2)
                r = 1 - (2*u_stat) / (n1 * n2)  # rank-biserial correlation
                
                sig = ''
                if p_value < 0.001:
                    sig = '***'
                elif p_value < 0.01:
                    sig = '**'
                elif p_value < 0.05:
                    sig = '*'
                else:
                    sig = 'ns'
                
                comparison = f"{topo1} vs {topo2}"
                print(f"{comparison:<20} {u_stat:<12.2f} {p_value:<12.6f} {sig:<15} {r:<12.4f}")
    
    # Create visualization
    create_statistical_plots(df)

def create_statistical_plots(df):
    """Create publication-quality statistical comparison plots."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Modularity comparison
    ax = axes[0]
    sns.boxplot(data=df, x='topology', y='modularity', ax=ax, palette='Set2')
    sns.swarmplot(data=df, x='topology', y='modularity', ax=ax, 
                  color='black', alpha=0.5, size=4)
    
    # Add mean markers
    means = df.groupby('topology')['modularity'].mean()
    positions = range(len(means))
    ax.scatter(positions, means, color='red', s=100, marker='D', 
              zorder=10, label='Mean')
    
    ax.set_xlabel('Network Topology', fontsize=12)
    ax.set_ylabel('Modularity (Q)', fontsize=12)
    ax.set_title('Modularity by Topology', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    # RWC comparison
    ax = axes[1]
    sns.boxplot(data=df, x='topology', y='rwc', ax=ax, palette='Set2')
    sns.swarmplot(data=df, x='topology', y='rwc', ax=ax, 
                  color='black', alpha=0.5, size=4)
    
    means = df.groupby('topology')['rwc'].mean()
    positions = range(len(means))
    ax.scatter(positions, means, color='red', s=100, marker='D', 
              zorder=10, label='Mean')
    
    ax.set_xlabel('Network Topology', fontsize=12)
    ax.set_ylabel('RWC Score', fontsize=12)
    ax.set_title('Random Walk Controversy by Topology', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('data/statistical_comparison.png', dpi=150, bbox_inches='tight')
    print("\n\nSaved data/statistical_comparison.png")
    plt.close()

def effect_size_analysis():
    """Calculate and visualize effect sizes."""
    data_path = 'data/experiment_2_results.csv'
    if not os.path.exists(data_path):
        return
    
    df = pd.read_csv(data_path)
    
    print("\n\n4. EFFECT SIZE ANALYSIS (Cohen's d)")
    print("-"*70)
    
    topologies = df['topology'].unique()
    
    for metric in ['modularity', 'rwc']:
        print(f"\n{metric.upper()}:")
        print(f"{'Comparison':<20} {'Mean Diff':<12} {'Cohen\'s d':<12} {'Interpretation':<20}")
        print("-"*70)
        
        for i, topo1 in enumerate(topologies):
            for topo2 in topologies[i+1:]:
                data1 = df[df['topology'] == topo1][metric].values
                data2 = df[df['topology'] == topo2][metric].values
                
                mean_diff = np.mean(data1) - np.mean(data2)
                
                # Cohen's d
                pooled_std = np.sqrt((np.std(data1, ddof=1)**2 + np.std(data2, ddof=1)**2) / 2)
                cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
                
                # Interpretation
                if abs(cohens_d) < 0.2:
                    interp = "Negligible"
                elif abs(cohens_d) < 0.5:
                    interp = "Small"
                elif abs(cohens_d) < 0.8:
                    interp = "Medium"
                else:
                    interp = "Large"
                
                comparison = f"{topo1} vs {topo2}"
                print(f"{comparison:<20} {mean_diff:<12.4f} {cohens_d:<12.4f} {interp:<20}")

if __name__ == "__main__":
    statistical_analysis_topologies()
    effect_size_analysis()
    
    print("\n" + "="*70)
    print("Statistical analysis complete!")
    print("="*70)
