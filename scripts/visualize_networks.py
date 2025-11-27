import sys
import os
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.graph_generator import GraphGenerator
from src.opinion_model import OpinionInitializer
from src.diffusion import CompetingDiffusionModel

def visualize_network_evolution(topology='WS', n=300, seed=42):
    """
    Visualize network before and after diffusion.
    
    Args:
        topology: 'ER', 'BA', 'WS', or 'SBM'
        n: Number of nodes (keep small for visualization)
        seed: Random seed
    """
    print(f"Generating {topology} network with {n} nodes...")
    
    # Generate graph
    if topology == 'ER':
        G = GraphGenerator.generate_erdos_renyi(n, p=0.02, seed=seed)
    elif topology == 'BA':
        G = GraphGenerator.generate_barabasi_albert(n, m=3, seed=seed)
    elif topology == 'WS':
        G = GraphGenerator.generate_watts_strogatz(n, k=6, p=0.1, seed=seed)
    elif topology == 'SBM':
        sizes = [n//2, n//2]
        G = GraphGenerator.generate_sbm(n, sizes, p_in=0.04, p_out=0.005, seed=seed)
    else:
        raise ValueError(f"Unknown topology: {topology}")
    
    # Initialize seeds
    seeds_per_side = max(5, n // 20)
    seeds_A = OpinionInitializer.assign_seeds(G, seeds_per_side, strategy='random', seed=seed)
    
    rng = np.random.default_rng(seed)
    remaining = list(set(G.nodes()) - set(seeds_A))
    seeds_B = list(rng.choice(remaining, size=seeds_per_side, replace=False))
    
    # Run diffusion
    print("Running diffusion...")
    final_state, history = CompetingDiffusionModel.simulate_independent_cascade(
        G, seeds_A, seeds_B, beta=0.3, record_times=True, rng_seed=seed
    )
    
    # Create layout (same for both plots)
    print("Computing layout...")
    pos = nx.spring_layout(G, k=0.5, iterations=50, seed=seed)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # BEFORE: Show initial seeds
    ax = axes[0]
    node_colors_before = []
    for node in G.nodes():
        if node in seeds_A:
            node_colors_before.append('#2E86AB')  # Blue for A
        elif node in seeds_B:
            node_colors_before.append('#A23B72')  # Purple for B
        else:
            node_colors_before.append('#EEEEEE')  # Gray for neutral
    
    # Node sizes based on degree
    node_sizes = [50 + 10 * G.degree(node) for node in G.nodes()]
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors_before, 
                          node_size=node_sizes, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5, ax=ax)
    
    ax.set_title(f'Before Diffusion\n({seeds_per_side} seeds per narrative)', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E86AB', label='Narrative A Seeds'),
        Patch(facecolor='#A23B72', label='Narrative B Seeds'),
        Patch(facecolor='#EEEEEE', label='Neutral')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # AFTER: Show final opinions
    ax = axes[1]
    node_colors_after = []
    for node in G.nodes():
        opinion = final_state.get(node, 0)
        if opinion == 1:
            node_colors_after.append('#2E86AB')  # Blue for A
        elif opinion == 2:
            node_colors_after.append('#A23B72')  # Purple for B
        else:
            node_colors_after.append('#EEEEEE')  # Gray for neutral
    
    nx.draw_networkx_nodes(G, pos, node_color=node_colors_after, 
                          node_size=node_sizes, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5, ax=ax)
    
    # Count final opinions
    counts = {0: 0, 1: 0, 2: 0}
    for opinion in final_state.values():
        counts[opinion] = counts.get(opinion, 0) + 1
    
    ax.set_title(f'After Diffusion\n(A: {counts[1]}, B: {counts[2]}, Neutral: {counts[0]})', 
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    
    legend_elements = [
        Patch(facecolor='#2E86AB', label=f'Narrative A ({counts[1]})'),
        Patch(facecolor='#A23B72', label=f'Narrative B ({counts[2]})'),
        Patch(facecolor='#EEEEEE', label=f'Neutral ({counts[0]})')
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    plt.suptitle(f'{topology} Network: Echo Chamber Formation', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    os.makedirs('data', exist_ok=True)
    filename = f'data/network_viz_{topology}.png'
    plt.savefig(filename, bbox_inches='tight', dpi=150)
    print(f"Saved {filename}")
    plt.close()

def visualize_all_topologies():
    """Generate visualizations for all topology types."""
    topologies = ['ER', 'BA', 'WS', 'SBM']
    
    for topo in topologies:
        print(f"\n{'='*50}")
        visualize_network_evolution(topology=topo, n=300, seed=42)
    
    print(f"\n{'='*50}")
    print("All network visualizations complete!")

if __name__ == "__main__":
    visualize_all_topologies()
