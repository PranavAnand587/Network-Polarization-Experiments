import networkx as nx
import numpy as np
import copy

class CompetingDiffusionModel:
    """
    Simulates competing information diffusion on a network.
    """
    
    @staticmethod
    def simulate_independent_cascade(G, seeds_A, seeds_B, beta, record_times=True, rng_seed=None, track_metrics=False, latent_opinions=None):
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
            latent_opinions (dict, optional): node_id -> opinion (1 or 2). If provided,
                                            nodes resist opposing narratives (beta reduced by 50%).
            
        Returns:
            tuple: (final_state, history)
                final_state (dict): node_id -> status (0: Neutral, 1: A, 2: B)
                history (list): List of dicts containing counts/metrics at each step.
        """
        rng = np.random.default_rng(rng_seed)
        
        # Status: 0 = Neutral, 1 = A, 2 = B
        status = {node: 0 for node in G.nodes()}
        
        # Initialize seeds
        active_A = set(seeds_A)
        active_B = set(seeds_B)
        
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
            
            potential_activations = {} # node -> list of 'A' or 'B' exposures
            
            # Process A spread
            for node in active_A:
                for neighbor in G.neighbors(node):
                    if status[neighbor] == 0:
                        # Confirmation bias check
                        prob = beta
                        if latent_opinions and latent_opinions.get(neighbor) == 2:
                            prob *= 0.5  # Resist opposing narrative
                            
                        if rng.random() < prob:
                            if neighbor not in potential_activations:
                                potential_activations[neighbor] = []
                            potential_activations[neighbor].append(1)
                            
            # Process B spread
            for node in active_B:
                for neighbor in G.neighbors(node):
                    if status[neighbor] == 0:
                        # Confirmation bias check
                        prob = beta
                        if latent_opinions and latent_opinions.get(neighbor) == 1:
                            prob *= 0.5  # Resist opposing narrative
                            
                        if rng.random() < prob:
                            if neighbor not in potential_activations:
                                potential_activations[neighbor] = []
                            potential_activations[neighbor].append(2)
            
            # Resolve activations
            for node, exposures in potential_activations.items():
                if status[node] != 0: continue
                
                has_A = 1 in exposures
                has_B = 2 in exposures
                
                if has_A and has_B:
                    # Exposed to both
                    # If latent opinion exists, bias the choice
                    p_A = 0.5
                    if latent_opinions:
                        bias = latent_opinions.get(node)
                        if bias == 1:
                            p_A = 0.8
                        elif bias == 2:
                            p_A = 0.2
                            
                    choice = 1 if rng.random() < p_A else 2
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
