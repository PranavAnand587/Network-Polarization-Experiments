import sys
import os
import json
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.graph_generator import GraphGenerator
from src.opinion_model import OpinionInitializer
from src.diffusion import CompetingDiffusionModel
from src.metrics import MetricsCalculator

def run_intervention_experiment():
    print("=== Experiment 3: Intervention Strategies ===")
    
    # Configuration
    n = 1000
    k = 10
    p = 0.1
    seed = 42
    beta = 0.3
    seeds_per_side = 50
    
    # 1. Generate Polarized Network (WS with Confirmation Bias)
    print("Generating polarized network...")
    G = GraphGenerator.generate_watts_strogatz(n, k, p, seed=seed)
    
    # Assign latent opinions based on structure
    latent_opinions = OpinionInitializer.assign_latent_opinions(G, seed=seed)
    
    # Seeds (pick from latent groups to ensure alignment)
    # We can use 'community' strategy or just pick from latent groups
    nodes_1 = [n for n, op in latent_opinions.items() if op == 1]
    nodes_2 = [n for n, op in latent_opinions.items() if op == 2]
    
    rng = np.random.default_rng(seed)
    seeds_A = list(rng.choice(nodes_1, size=seeds_per_side, replace=False))
    seeds_B = list(rng.choice(nodes_2, size=seeds_per_side, replace=False))
    
    # Run Diffusion with Confirmation Bias
    print("Running diffusion with confirmation bias...")
    final_state, _ = CompetingDiffusionModel.simulate_independent_cascade(
        G, seeds_A, seeds_B, beta, 
        rng_seed=seed, 
        latent_opinions=latent_opinions
    )
    
    initial_modularity = MetricsCalculator.calculate_modularity(G, final_state)
    print(f"Initial Modularity: {initial_modularity:.4f}")
    
    # 2. Intervention: Add Bridging Edges
    print("\nRunning intervention: Adding random cross-cutting edges...")
    
    intervention_levels = [0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20] # Fraction of total edges
    results = []
    
    original_edges = G.number_of_edges()
    
    for level in intervention_levels:
        # Create a copy of the graph
        G_int = G.copy()
        
        num_new_edges = int(original_edges * level)
        
        # Add random edges between nodes of DIFFERENT opinions
        nodes_A = [n for n, op in final_state.items() if op == 1]
        nodes_B = [n for n, op in final_state.items() if op == 2]
        
        added = 0
        attempts = 0
        max_attempts = num_new_edges * 10
        
        while added < num_new_edges and attempts < max_attempts:
            u = rng.choice(nodes_A)
            v = rng.choice(nodes_B)
            
            if not G_int.has_edge(u, v):
                G_int.add_edge(u, v)
                added += 1
            attempts += 1
            
        # Recalculate Modularity
        # Note: Modularity depends on the graph structure. Adding edges changes the structure.
        # We want to see if the *community structure* (polarization) is reduced.
        # Ideally, we'd re-run diffusion, but the feedback says "After diffusion, add... Re-measure modularity".
        # This measures structural polarization reduction.
        
        mod = MetricsCalculator.calculate_modularity(G_int, final_state)
        rwc = MetricsCalculator.calculate_rwc(G_int, final_state, walk_len=5, seed=seed)
        
        print(f"  Level {level*100}%: +{added} edges -> Modularity={mod:.4f}, RWC={rwc:.4f}")
        
        results.append({
            'intervention_level': level,
            'modularity': mod,
            'rwc': rwc
        })
        
    # Save results
    os.makedirs('data', exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv('data/experiment_3_intervention.csv', index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(df['intervention_level']*100, df['modularity'], marker='o', linewidth=2, color='#2E86AB')
    plt.xlabel('Added Cross-Cutting Edges (%)', fontsize=12)
    plt.ylabel('Modularity (Q)', fontsize=12)
    plt.title('Impact of Bridging Edges on Polarization', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/intervention_results.png', dpi=150)
    print("Saved data/intervention_results.png")

if __name__ == "__main__":
    run_intervention_experiment()
