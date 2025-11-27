import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150

def plot_metrics_over_time():
    """Plot how modularity, assortativity, and homophily evolve during diffusion."""
    data_path = 'data/experiment_1_enhanced_timeseries.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    # Check if metrics columns exist
    if 'modularity' not in df.columns:
        print("Metrics not tracked in timeseries. Run experiment with track_metrics=True")
        return
    
    # Aggregate over runs
    df_agg = df.groupby('step').agg({
        'modularity': ['mean', 'std'],
        'assortativity': ['mean', 'std'],
        'homophily': ['mean', 'std']
    }).reset_index()
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    
    # Plot Modularity
    ax = axes[0]
    ax.plot(df_agg['step'], df_agg['modularity']['mean'], color='purple', linewidth=2)
    ax.fill_between(df_agg['step'], 
                     df_agg['modularity']['mean'] - df_agg['modularity']['std'],
                     df_agg['modularity']['mean'] + df_agg['modularity']['std'],
                     alpha=0.3, color='purple')
    ax.set_ylabel('Modularity (Q)', fontsize=12)
    ax.set_title('Echo Chamber Formation Over Time', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot Assortativity
    ax = axes[1]
    ax.plot(df_agg['step'], df_agg['assortativity']['mean'], color='green', linewidth=2)
    ax.fill_between(df_agg['step'], 
                     df_agg['assortativity']['mean'] - df_agg['assortativity']['std'],
                     df_agg['assortativity']['mean'] + df_agg['assortativity']['std'],
                     alpha=0.3, color='green')
    ax.set_ylabel('Assortativity (r)', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Plot Homophily
    ax = axes[2]
    ax.plot(df_agg['step'], df_agg['homophily']['mean'], color='orange', linewidth=2)
    ax.fill_between(df_agg['step'], 
                     df_agg['homophily']['mean'] - df_agg['homophily']['std'],
                     df_agg['homophily']['mean'] + df_agg['homophily']['std'],
                     alpha=0.3, color='orange')
    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('Homophily', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/metrics_over_time.png', bbox_inches='tight')
    print("Saved data/metrics_over_time.png")
    plt.close()

def plot_diffusion_with_confidence():
    """Enhanced diffusion plot with confidence intervals."""
    data_path = 'data/experiment_1_enhanced_timeseries.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    df_agg = df.groupby('step').agg({
        'count_A': ['mean', 'std'],
        'count_B': ['mean', 'std'],
        'count_Neutral': ['mean', 'std']
    }).reset_index()
    
    plt.figure(figsize=(12, 7))
    
    # Plot A
    plt.plot(df_agg['step'], df_agg['count_A']['mean'], label='Narrative A', 
             color='#2E86AB', linewidth=2.5)
    plt.fill_between(df_agg['step'], 
                     df_agg['count_A']['mean'] - df_agg['count_A']['std'],
                     df_agg['count_A']['mean'] + df_agg['count_A']['std'],
                     alpha=0.25, color='#2E86AB')
                     
    # Plot B
    plt.plot(df_agg['step'], df_agg['count_B']['mean'], label='Narrative B', 
             color='#A23B72', linewidth=2.5)
    plt.fill_between(df_agg['step'], 
                     df_agg['count_B']['mean'] - df_agg['count_B']['std'],
                     df_agg['count_B']['mean'] + df_agg['count_B']['std'],
                     alpha=0.25, color='#A23B72')
    
    # Plot Neutral
    plt.plot(df_agg['step'], df_agg['count_Neutral']['mean'], label='Neutral', 
             color='#CCCCCC', linewidth=2, linestyle='--')
    plt.fill_between(df_agg['step'], 
                     df_agg['count_Neutral']['mean'] - df_agg['count_Neutral']['std'],
                     df_agg['count_Neutral']['mean'] + df_agg['count_Neutral']['std'],
                     alpha=0.15, color='#CCCCCC')
                     
    plt.xlabel('Time Step', fontsize=14)
    plt.ylabel('Number of Adopters', fontsize=14)
    plt.title('Competing Information Diffusion Dynamics', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('data/diffusion_enhanced.png', bbox_inches='tight')
    print("Saved data/diffusion_enhanced.png")
    plt.close()

def plot_summary_statistics():
    """Create summary boxplots with statistical annotations."""
    data_path = 'data/experiment_1_enhanced_results.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = [
        ('modularity', 'Modularity (Q)', axes[0, 0]),
        ('rwc', 'Random Walk Controversy', axes[0, 1]),
        ('assortativity', 'Assortativity (r)', axes[1, 0]),
        ('nmi', 'NMI (Opinion vs Structure)', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        data = df[metric].dropna()
        
        # Boxplot
        bp = ax.boxplot([data], widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor='lightblue', alpha=0.7),
                        medianprops=dict(color='red', linewidth=2))
        
        # Add individual points
        x = np.random.normal(1, 0.04, size=len(data))
        ax.scatter(x, data, alpha=0.5, s=50, color='darkblue')
        
        # Add statistics
        mean_val = data.mean()
        std_val = data.std()
        ax.axhline(mean_val, color='green', linestyle='--', linewidth=1.5, 
                   label=f'Mean: {mean_val:.4f}')
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel('Value', fontsize=11)
        ax.set_xticks([])
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add text annotation
        ax.text(1.3, mean_val, f'μ={mean_val:.4f}\nσ={std_val:.4f}', 
                fontsize=9, verticalalignment='center')
    
    plt.suptitle('Distribution of Polarization Metrics', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig('data/summary_statistics.png', bbox_inches='tight')
    print("Saved data/summary_statistics.png")
    plt.close()

def plot_null_model_comparison():
    """Compare observed metrics against null model."""
    data_path = 'data/experiment_1_enhanced_results.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    if 'modularity_null' not in df.columns:
        print("Null model data not available")
        return
    
    plt.figure(figsize=(10, 6))
    
    x = np.arange(len(df))
    width = 0.35
    
    plt.bar(x - width/2, df['modularity'], width, label='Observed', 
            color='#2E86AB', alpha=0.8)
    plt.bar(x + width/2, df['modularity_null'], width, label='Null Model', 
            color='#CCCCCC', alpha=0.8)
    
    plt.xlabel('Run ID', fontsize=12)
    plt.ylabel('Modularity', fontsize=12)
    plt.title('Observed vs Null Model Modularity', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add significance annotation
    obs_mean = df['modularity'].mean()
    null_mean = df['modularity_null'].mean()
    fold_change = obs_mean / null_mean if null_mean > 0 else 0
    
    plt.text(0.5, 0.95, f'Observed: {obs_mean:.4f}\nNull: {null_mean:.4f}\nFold Change: {fold_change:.2f}×',
             transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('data/null_model_comparison.png', bbox_inches='tight')
    print("Saved data/null_model_comparison.png")
    plt.close()

if __name__ == "__main__":
    print("Generating enhanced plots...")
    plot_diffusion_with_confidence()
    plot_metrics_over_time()
    plot_summary_statistics()
    plot_null_model_comparison()
    print("\nAll plots generated successfully!")
