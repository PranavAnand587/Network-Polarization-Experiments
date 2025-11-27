import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.graph_generator import GraphGenerator
from src.opinion_model import OpinionInitializer
from src.diffusion import CompetingDiffusionModel
import networkx as nx

def create_summary_figure():
    """
    Create a comprehensive 4-panel summary figure:
    A) Network visualization (before/after)
    B) Diffusion timeseries
    C) Metrics evolution over time
    D) Topology comparison
    """
    
    # Check for required data
    if not os.path.exists('data/experiment_1_enhanced_timeseries.csv'):
        print("Missing data files. Run experiments first.")
        return
    
    # Create figure with custom layout
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
    
    # ========== PANEL A: Network Visualization ==========
    ax_net = fig.add_subplot(gs[0, 0])
    
    # Generate a small network for visualization
    n = 100
    G = GraphGenerator.generate_watts_strogatz(n, k=6, p=0.1, seed=42)
    
    seeds_A = OpinionInitializer.assign_seeds(G, 5, strategy='random', seed=42)
    rng = np.random.default_rng(42)
    remaining = list(set(G.nodes()) - set(seeds_A))
    seeds_B = list(rng.choice(remaining, size=5, replace=False))
    
    final_state, _ = CompetingDiffusionModel.simulate_independent_cascade(
        G, seeds_A, seeds_B, beta=0.3, rng_seed=42
    )
    
    pos = nx.spring_layout(G, k=0.8, iterations=50, seed=42)
    
    node_colors = []
    for node in G.nodes():
        opinion = final_state.get(node, 0)
        if opinion == 1:
            node_colors.append('#2E86AB')
        elif opinion == 2:
            node_colors.append('#A23B72')
        else:
            node_colors.append('#EEEEEE')
    
    node_sizes = [30 + 5 * G.degree(node) for node in G.nodes()]
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.8, ax=ax_net)
    nx.draw_networkx_edges(G, pos, alpha=0.15, width=0.5, ax=ax_net)
    
    ax_net.set_title('A) Echo Chamber Formation', fontsize=14, fontweight='bold', loc='left')
    ax_net.axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E86AB', label='Narrative A'),
        Patch(facecolor='#A23B72', label='Narrative B'),
        Patch(facecolor='#EEEEEE', label='Neutral')
    ]
    ax_net.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    # ========== PANEL B: Diffusion Timeseries ==========
    ax_diff = fig.add_subplot(gs[0, 1])
    
    df_ts = pd.read_csv('data/experiment_1_enhanced_timeseries.csv')
    df_agg = df_ts.groupby('step').agg({
        'count_A': ['mean', 'std'],
        'count_B': ['mean', 'std']
    }).reset_index()
    
    ax_diff.plot(df_agg['step'], df_agg['count_A']['mean'], 
                label='Narrative A', color='#2E86AB', linewidth=2.5)
    ax_diff.fill_between(df_agg['step'], 
                        df_agg['count_A']['mean'] - df_agg['count_A']['std'],
                        df_agg['count_A']['mean'] + df_agg['count_A']['std'],
                        alpha=0.25, color='#2E86AB')
    
    ax_diff.plot(df_agg['step'], df_agg['count_B']['mean'], 
                label='Narrative B', color='#A23B72', linewidth=2.5)
    ax_diff.fill_between(df_agg['step'], 
                        df_agg['count_B']['mean'] - df_agg['count_B']['std'],
                        df_agg['count_B']['mean'] + df_agg['count_B']['std'],
                        alpha=0.25, color='#A23B72')
    
    ax_diff.set_xlabel('Time Step', fontsize=11)
    ax_diff.set_ylabel('Number of Adopters', fontsize=11)
    ax_diff.set_title('B) Competing Diffusion Dynamics', fontsize=14, fontweight='bold', loc='left')
    ax_diff.legend(fontsize=10)
    ax_diff.grid(True, alpha=0.3)
    
    # ========== PANEL C: Metrics Evolution ==========
    ax_metrics = fig.add_subplot(gs[1, 0])
    
    if 'modularity' in df_ts.columns:
        df_metrics = df_ts.groupby('step').agg({
            'modularity': ['mean', 'std'],
            'assortativity': ['mean', 'std']
        }).reset_index()
        
        ax_metrics_twin = ax_metrics.twinx()
        
        # Modularity
        line1 = ax_metrics.plot(df_metrics['step'], df_metrics['modularity']['mean'], 
                               color='purple', linewidth=2.5, label='Modularity (Q)')
        ax_metrics.fill_between(df_metrics['step'], 
                               df_metrics['modularity']['mean'] - df_metrics['modularity']['std'],
                               df_metrics['modularity']['mean'] + df_metrics['modularity']['std'],
                               alpha=0.25, color='purple')
        
        # Assortativity
        line2 = ax_metrics_twin.plot(df_metrics['step'], df_metrics['assortativity']['mean'], 
                                     color='green', linewidth=2.5, label='Assortativity (r)')
        ax_metrics_twin.fill_between(df_metrics['step'], 
                                     df_metrics['assortativity']['mean'] - df_metrics['assortativity']['std'],
                                     df_metrics['assortativity']['mean'] + df_metrics['assortativity']['std'],
                                     alpha=0.25, color='green')
        
        ax_metrics.set_xlabel('Time Step', fontsize=11)
        ax_metrics.set_ylabel('Modularity (Q)', fontsize=11, color='purple')
        ax_metrics_twin.set_ylabel('Assortativity (r)', fontsize=11, color='green')
        ax_metrics.tick_params(axis='y', labelcolor='purple')
        ax_metrics_twin.tick_params(axis='y', labelcolor='green')
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax_metrics.legend(lines, labels, fontsize=10, loc='upper left')
    else:
        ax_metrics.text(0.5, 0.5, 'Metrics not tracked\n(run with track_metrics=True)', 
                       ha='center', va='center', fontsize=12)
    
    ax_metrics.set_title('C) Polarization Metrics Over Time', fontsize=14, fontweight='bold', loc='left')
    ax_metrics.grid(True, alpha=0.3)
    
    # ========== PANEL D: Topology Comparison ==========
    ax_topo = fig.add_subplot(gs[1, 1])
    
    if os.path.exists('data/experiment_2_results.csv'):
        df_topo = pd.read_csv('data/experiment_2_results.csv')
        
        # Create grouped boxplot
        positions = []
        data_mod = []
        data_rwc = []
        labels = []
        
        for i, topo in enumerate(['ER', 'BA', 'WS', 'SBM']):
            topo_data = df_topo[df_topo['topology'] == topo]
            if len(topo_data) > 0:
                positions.append(i * 2)
                positions.append(i * 2 + 0.8)
                data_mod.append(topo_data['modularity'].values)
                data_rwc.append(topo_data['rwc'].values)
                if i == 0:
                    labels.extend(['Mod', 'RWC'])
                else:
                    labels.extend(['', ''])
        
        # Plot modularity
        bp1 = ax_topo.boxplot([d for i, d in enumerate(data_mod)], 
                              positions=[p for i, p in enumerate(positions) if i % 2 == 0],
                              widths=0.6, patch_artist=True,
                              boxprops=dict(facecolor='#2E86AB', alpha=0.7),
                              medianprops=dict(color='red', linewidth=2))
        
        # Plot RWC (scaled to similar range)
        rwc_scaled = [d * 2 for d in data_rwc]  # Scale for visibility
        bp2 = ax_topo.boxplot(rwc_scaled, 
                              positions=[p for i, p in enumerate(positions) if i % 2 == 1],
                              widths=0.6, patch_artist=True,
                              boxprops=dict(facecolor='#A23B72', alpha=0.7),
                              medianprops=dict(color='red', linewidth=2))
        
        ax_topo.set_xticks([0.4, 2.4, 4.4, 6.4])
        ax_topo.set_xticklabels(['ER', 'BA', 'WS', 'SBM'])
        ax_topo.set_ylabel('Metric Value', fontsize=11)
        
        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#2E86AB', alpha=0.7, label='Modularity'),
            Patch(facecolor='#A23B72', alpha=0.7, label='RWC (×2)')
        ]
        ax_topo.legend(handles=legend_elements, fontsize=10)
    else:
        ax_topo.text(0.5, 0.5, 'Topology comparison data not available', 
                    ha='center', va='center', fontsize=12)
    
    ax_topo.set_title('D) Topology Comparison', fontsize=14, fontweight='bold', loc='left')
    ax_topo.grid(True, alpha=0.3, axis='y')
    
    # ========== Save Figure ==========
    plt.suptitle('Community Detection and Ideological Polarization: Summary Results', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig('data/summary_figure.png', dpi=200, bbox_inches='tight')
    print("Saved data/summary_figure.png")
    plt.close()

if __name__ == "__main__":
    print("Creating comprehensive summary figure...")
    create_summary_figure()
    print("Complete!")
