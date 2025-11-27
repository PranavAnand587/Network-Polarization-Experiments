import networkx as nx
import numpy as np
import copy

class CompetingDiffusionModel:
    """
    Simulates competing information diffusion on a network.
    """
    
    @staticmethod
    def simulate_independent_cascade(G, seeds_A, seeds_B, beta, record_times=True, rng_seed=None, track_metrics=False):
        """
        Simulates Independent Cascade with two competing narratives A and B.
        
        Args:
            G (nx.Graph): The network.
            seeds_A (list): Initial adopters of narrative A.
            seeds_B (list): Initial adopters of narrative B.
            beta (float): Infection probability.
            record_times (bool): Whether to return history of spread.
            rng_seed (int, optional): Random seed.
            track_metrics (bool): If True, calculate metrics at each step (slower).
            
        Returns:
            tuple: (final_state, history)
                final_state (dict): node_id -> status (0: Neutral, 1: A, 2: B)
                history (list): List of dicts containing counts/metrics at each step.
        """
        rng = np.random.default_rng(rng_seed)
        
        # Status: 0 = Neutral, 1 = A, 2 = B
        status = {node: 0 for node in G.nodes()}
        
        # Initialize seeds
        # If a node is in both, we can flip a coin or prioritize one. 
        # For simplicity, let's assume disjoint or A wins ties (or random).
        # Let's handle overlap by random assignment if needed, but usually inputs are disjoint.
        
        active_A = set(seeds_A)
        active_B = set(seeds_B)
        
        # Handle potential overlap in seeds (first come first served or random?)
        # Let's assign A then B, overwriting if B claims it? 
        # Better: strictly disjoint sets for simulation logic.
        
        for node in active_A:
            status[node] = 1
        for node in active_B:
            if status[node] == 1:
                # Conflict! Randomly assign
                if rng.random() < 0.5:
                    status[node] = 2
                    active_A.remove(node)
                else:
                    active_B.remove(node)
            else:
                status[node] = 2
                
        history = []
        
        step = 0
        while active_A or active_B:
            # Record history
            if record_times:
                counts = {0: 0, 1: 0, 2: 0}
                for s in status.values():
                    counts[s] += 1
                
                step_data = {
                    'step': step,
                    'count_A': counts[1],
                    'count_B': counts[2],
                    'count_Neutral': counts[0]
                }
                
                # Calculate metrics if requested (expensive)
                if track_metrics:
                    from src.metrics import MetricsCalculator
                    step_data['modularity'] = MetricsCalculator.calculate_modularity(G, status)
                    step_data['assortativity'] = MetricsCalculator.calculate_assortativity(G, status)
                    step_data['homophily'] = MetricsCalculator.calculate_homophily(G, status)
                
                history.append(step_data)
            
            new_active_A = set()
            new_active_B = set()
            
            # Candidates for activation
            # We need to handle the case where a node is exposed to BOTH A and B in the same step.
            # It should adopt one based on some probability (e.g. 0.5).
            
            potential_activations = {} # node -> list of 'A' or 'B' exposures
            
            # Process A spread
            for node in active_A:
                for neighbor in G.neighbors(node):
                    if status[neighbor] == 0:
                        if rng.random() < beta:
                            if neighbor not in potential_activations:
                                potential_activations[neighbor] = []
                            potential_activations[neighbor].append(1)
                            
            # Process B spread
            for node in active_B:
                for neighbor in G.neighbors(node):
                    if status[neighbor] == 0:
                        if rng.random() < beta:
                            if neighbor not in potential_activations:
                                potential_activations[neighbor] = []
                            potential_activations[neighbor].append(2)
            
            # Resolve activations
            for node, exposures in potential_activations.items():
                if status[node] != 0: continue # Already activated in this step (shouldn't happen with logic above)
                
                has_A = 1 in exposures
                has_B = 2 in exposures
                
                if has_A and has_B:
                    # Exposed to both, pick one randomly
                    choice = 1 if rng.random() < 0.5 else 2
                    status[node] = choice
                    if choice == 1:
                        new_active_A.add(node)
                    else:
                        new_active_B.add(node)
                elif has_A:
                    status[node] = 1
                    new_active_A.add(node)
                elif has_B:
                    status[node] = 2
                    new_active_B.add(node)
            
            active_A = new_active_A
            active_B = new_active_B
            step += 1
            
        # Final record
        if record_times:
            counts = {0: 0, 1: 0, 2: 0}
            for s in status.values():
                counts[s] += 1
            
            step_data = {
                'step': step,
                'count_A': counts[1],
                'count_B': counts[2],
                'count_Neutral': counts[0]
            }
            
            if track_metrics:
                from src.metrics import MetricsCalculator
                step_data['modularity'] = MetricsCalculator.calculate_modularity(G, status)
                step_data['assortativity'] = MetricsCalculator.calculate_assortativity(G, status)
                step_data['homophily'] = MetricsCalculator.calculate_homophily(G, status)
            
            history.append(step_data)
            
        return status, history
