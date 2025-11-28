import sys
import os
import json
import pandas as pd
import numpy as np
import networkx as nx
from datetime import datetime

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
        print(f"\n=== Run {run_id+1}/{config['repeats']} (seed={seed}) ===")
        
        # 1. Graph Construction
        G = GraphGenerator.generate_watts_strogatz(
            n=config['n'], 
            k=config['k'], 
            p=config['p_rewire'], 
            seed=seed
        )
        
        # 2. Opinion Initialization
        # Assign latent opinions for confirmation bias
        latent_opinions = OpinionInitializer.assign_latent_opinions(G, seed=seed)
        
        # Pick seeds aligned with latent opinions
        nodes_1 = [n for n, op in latent_opinions.items() if op == 1]
        nodes_2 = [n for n, op in latent_opinions.items() if op == 2]
        
        rng = np.random.default_rng(seed)
        seeds_A = list(rng.choice(nodes_1, size=config['seeds_per_side'], replace=False))
        seeds_B = list(rng.choice(nodes_2, size=config['seeds_per_side'], replace=False))
        
        # Save seed sets for reproducibility
        seed_info = {
            'run_id': run_id,
            'seeds_A': seeds_A,
            'seeds_B': seeds_B
        }
        
        # 3. Diffusion with metrics tracking
        final_state, history = CompetingDiffusionModel.simulate_independent_cascade(
            G, seeds_A, seeds_B, 
            beta=config['beta'], 
            record_times=True, 
            rng_seed=seed,
            track_metrics=True,  # Track metrics at each timestep
            latent_opinions=latent_opinions # Enable confirmation bias
        )
        
        # 4. Final Metrics
        modularity = MetricsCalculator.calculate_modularity(G, final_state)
        assortativity = MetricsCalculator.calculate_assortativity(G, final_state)
        homophily = MetricsCalculator.calculate_homophily(G, final_state)
        
        # Debug RWC on first run
        debug_rwc = (run_id == 0)
        rwc = MetricsCalculator.calculate_rwc(G, final_state, seed=seed, debug=debug_rwc, walk_len=5)
        
        # Validation: NMI with Louvain
        louvain_partition = ValidationEngine.detect_communities_louvain(G, seed=seed)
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
            'final_count_B': history[-1]['count_B'],
            'final_count_Neutral': history[-1]['count_Neutral'],
            'total_steps': len(history) - 1
        }
        results.append(result)
        
        # Store Timeseries with metrics
        for step_data in history:
            step_data['run_id'] = run_id
            timeseries_data.append(step_data)
            
        print(f"Completed: Modularity={modularity:.4f}, RWC={rwc:.4f}, Steps={result['total_steps']}")

    # Save Results
    os.makedirs('data', exist_ok=True)
    
    df_results = pd.DataFrame(results)
    df_results.to_csv('data/experiment_1_enhanced_results.csv', index=False)
    
    df_timeseries = pd.DataFrame(timeseries_data)
    df_timeseries.to_csv('data/experiment_1_enhanced_timeseries.csv', index=False)
    
    # Save Config
    with open('data/experiment_1_enhanced_config.json', 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"\n=== Summary ===")
    print(f"Average Modularity: {df_results['modularity'].mean():.4f} ± {df_results['modularity'].std():.4f}")
    print(f"Average RWC: {df_results['rwc'].mean():.4f} ± {df_results['rwc'].std():.4f}")
    print(f"Average NMI: {df_results['nmi'].mean():.4f} ± {df_results['nmi'].std():.4f}")

if __name__ == "__main__":
    config = {
        'n': 1000,
        'k': 10,
        'p_rewire': 0.1,
        'seeds_per_side': 50,
        'beta': 0.3,
        'repeats': 5,  # Reduced for faster testing with metrics tracking
        'base_seed': 42
    }
    run_experiment(config)
