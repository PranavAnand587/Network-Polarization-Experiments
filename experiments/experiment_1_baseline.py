import sys
import os
import json
import pandas as pd
import numpy as np
import networkx as nx
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.graph_generator import GraphGenerator
from src.opinion_model import OpinionInitializer
from src.diffusion import CompetingDiffusionModel
from src.metrics import MetricsCalculator
from src.validation import ValidationEngine

def run_experiment(config):
    results = []
    timeseries_data = []
    
    timestamp = datetime.now().isoformat()
    
    for run_id in range(config['repeats']):
        seed = config['base_seed'] + run_id
        
        # 1. Graph Construction
        G = GraphGenerator.generate_watts_strogatz(
            n=config['n'], 
            k=config['k'], 
            p=config['p_rewire'], 
            seed=seed
        )
        
        # 2. Opinion Initialization
        # Seeds
        seeds_A = OpinionInitializer.assign_seeds(G, config['seeds_per_side'], strategy='random', seed=seed)
        # Avoid overlap for B
        remaining_nodes = list(set(G.nodes()) - set(seeds_A))
        rng = np.random.default_rng(seed)
        seeds_B = list(rng.choice(remaining_nodes, size=config['seeds_per_side'], replace=False))
        
        # 3. Diffusion
        final_state, history = CompetingDiffusionModel.simulate_independent_cascade(
            G, seeds_A, seeds_B, beta=config['beta'], record_times=True, rng_seed=seed
        )
        
        # 4. Metrics
        # Convert final_state to partition format for modularity
        # 0: Neutral, 1: A, 2: B. We might only consider 1 and 2 for modularity?
        # Louvain expects a partition of all nodes.
        
        # Calculate Modularity
        modularity = MetricsCalculator.calculate_modularity(G, final_state)
        
        # Calculate Assortativity
        assortativity = MetricsCalculator.calculate_assortativity(G, final_state)
        
        # Calculate Homophily
        homophily = MetricsCalculator.calculate_homophily(G, final_state)
        
        # Calculate RWC
        rwc = MetricsCalculator.calculate_rwc(G, final_state, seed=seed)
        
        # Validation: NMI with Louvain
        louvain_partition = ValidationEngine.detect_communities_louvain(G, seed=seed)
        
        # Align labels for NMI
        true_labels = [final_state[n] for n in G.nodes()]
        pred_labels = [louvain_partition[n] for n in G.nodes()]
        nmi = ValidationEngine.calculate_nmi(true_labels, pred_labels)
        
        # Null Model Comparison
        G_null = ValidationEngine.generate_null_model(G, seed=seed)
        modularity_null = MetricsCalculator.calculate_modularity(G_null, final_state)
        
        # Store Result
        result = {
            'run_id': run_id,
            'seed': seed,
            'timestamp': timestamp,
            'modularity': modularity,
            'modularity_null': modularity_null,
            'assortativity': assortativity,
            'homophily': homophily,
            'rwc': rwc,
            'nmi': nmi,
            'final_count_A': history[-1]['count_A'],
            'final_count_B': history[-1]['count_B']
        }
        results.append(result)
        
        # Store Timeseries
        for step_data in history:
            step_data['run_id'] = run_id
            timeseries_data.append(step_data)
            
        print(f"Run {run_id+1}/{config['repeats']} completed. Modularity: {modularity:.4f}, RWC: {rwc:.4f}")

    # Save Results
    os.makedirs('data', exist_ok=True)
    
    df_results = pd.DataFrame(results)
    df_results.to_csv('data/experiment_1_results.csv', index=False)
    
    df_timeseries = pd.DataFrame(timeseries_data)
    df_timeseries.to_csv('data/experiment_1_timeseries.csv', index=False)
    
    # Save Config
    with open('data/experiment_1_config.json', 'w') as f:
        json.dump(config, f, indent=4)

if __name__ == "__main__":
    config = {
        'n': 1000,
        'k': 10,
        'p_rewire': 0.1,
        'seeds_per_side': 50,
        'beta': 0.3,
        'repeats': 10,
        'base_seed': 42
    }
    run_experiment(config)
