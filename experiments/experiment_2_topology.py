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

def run_experiment(config):
    results = []
    timestamp = datetime.now().isoformat()
    
    topologies = ['ER', 'BA', 'WS', 'SBM']
    
    for topo in topologies:
        print(f"Testing Topology: {topo}")
        
        for run_id in range(config['repeats']):
            seed = config['base_seed'] + run_id
            
            # 1. Graph Construction
            if topo == 'ER':
                # Match avg degree ~ 10 -> p = 10/1000 = 0.01
                G = GraphGenerator.generate_erdos_renyi(n=config['n'], p=0.01, seed=seed)
            elif topo == 'BA':
                # m = 5 -> avg degree ~ 10
                G = GraphGenerator.generate_barabasi_albert(n=config['n'], m=5, seed=seed)
            elif topo == 'WS':
                G = GraphGenerator.generate_watts_strogatz(n=config['n'], k=10, p=0.1, seed=seed)
            elif topo == 'SBM':
                # 2 communities of 500
                sizes = [500, 500]
                # High internal connectivity, low external
                # p_in = 0.018, p_out = 0.002 -> avg deg ~ 10
                G = GraphGenerator.generate_sbm(n=config['n'], sizes=sizes, p_in=0.018, p_out=0.002, seed=seed)
            
            # 2. Opinion Initialization
            # Assign latent opinions for confirmation bias
            latent_opinions = OpinionInitializer.assign_latent_opinions(G, seed=seed)
            
            # Pick seeds aligned with latent opinions
            nodes_1 = [n for n, op in latent_opinions.items() if op == 1]
            nodes_2 = [n for n, op in latent_opinions.items() if op == 2]
            
            # print(f"DEBUG: {topo} run {run_id}: nodes_1={len(nodes_1)}, nodes_2={len(nodes_2)}")
            
            if len(nodes_1) < config['seeds_per_side'] or len(nodes_2) < config['seeds_per_side']:
                print(f"WARNING: Not enough nodes for seeds in {topo}. n1={len(nodes_1)}, n2={len(nodes_2)}")
                # Fallback: take all available or fill with random
                # For now, just take what we have
                seeds_A = list(nodes_1)
                seeds_B = list(nodes_2)
            else:
                rng = np.random.default_rng(seed)
                seeds_A = list(rng.choice(nodes_1, size=config['seeds_per_side'], replace=False))
                seeds_B = list(rng.choice(nodes_2, size=config['seeds_per_side'], replace=False))
            
            # 3. Diffusion
            final_state, _ = CompetingDiffusionModel.simulate_independent_cascade(
                G, seeds_A, seeds_B, beta=config['beta'], record_times=False, rng_seed=seed,
                latent_opinions=latent_opinions
            )
            
            # 4. Metrics
            modularity = MetricsCalculator.calculate_modularity(G, final_state)
            rwc = MetricsCalculator.calculate_rwc(G, final_state, seed=seed, walk_len=5)
            
            results.append({
                'topology': topo,
                'run_id': run_id,
                'seed': seed,
                'modularity': modularity,
                'rwc': rwc
            })
            
    # Save Results
    os.makedirs('data', exist_ok=True)
    df_results = pd.DataFrame(results)
    df_results.to_csv('data/experiment_2_results.csv', index=False)
    
    with open('data/experiment_2_config.json', 'w') as f:
        json.dump(config, f, indent=4)

if __name__ == "__main__":
    config = {
        'n': 1000,
        'seeds_per_side': 50,
        'beta': 0.3,
        'repeats': 10,
        'base_seed': 100
    }
    run_experiment(config)
