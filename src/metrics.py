import networkx as nx
import numpy as np
import community as community_louvain

class MetricsCalculator:
    """
    Calculates polarization and echo chamber metrics.
    """
    
    @staticmethod
    def calculate_modularity(G, partition):
        """
        Calculates modularity of the partition.
        
        Args:
            G (nx.Graph): The network.
            partition (dict): node_id -> community_id.
            
        Returns:
            float: Modularity score.
        """
        try:
            return community_louvain.modularity(partition, G)
        except ValueError:
            # Handle case where graph has no edges or other edge cases
            return 0.0

    @staticmethod
    def calculate_assortativity(G, attribute_dict):
        """
        Calculates attribute assortativity coefficient.
        
        Args:
            G (nx.Graph): The network.
            attribute_dict (dict): node_id -> attribute value.
            
        Returns:
            float: Assortativity coefficient.
        """
        nx.set_node_attributes(G, attribute_dict, 'opinion')
        return nx.attribute_assortativity_coefficient(G, 'opinion')

    @staticmethod
    def calculate_homophily(G, opinion_dict):
        """
        Calculates average node homophily (fraction of same-opinion neighbors).
        
        Args:
            G (nx.Graph): The network.
            opinion_dict (dict): node_id -> opinion.
            
        Returns:
            float: Average homophily.
        """
        total_homophily = 0
        count = 0
        
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            if not neighbors:
                continue
                
            same_opinion = 0
            my_opinion = opinion_dict.get(node)
            
            # Skip neutral nodes if we only care about polarized ones?
            # Or treat neutral as a separate group?
            # Let's assume we calculate for everyone.
            
            for neighbor in neighbors:
                if opinion_dict.get(neighbor) == my_opinion:
                    same_opinion += 1
            
            total_homophily += same_opinion / len(neighbors)
            count += 1
            
        return total_homophily / count if count > 0 else 0

    @staticmethod
    def calculate_rwc(G, opinion_dict, num_walks=1000, walk_len=20, seed=None, debug=False):
        """
        Calculates Random Walk Controversy (RWC) score using Monte Carlo sampling.
        RWC = P(start=end group) - P(cross)
        
        Args:
            G (nx.Graph): The network.
            opinion_dict (dict): node_id -> opinion (1 or 2).
            num_walks (int): Number of random walks to simulate.
            walk_len (int): Length of each walk.
            seed (int, optional): Random seed.
            debug (bool): If True, print debugging information.
            
        Returns:
            float: RWC score.
        """
        rng = np.random.default_rng(seed)
        nodes = list(G.nodes())
        
        # Filter nodes that have an opinion (1 or 2)
        active_nodes = [n for n in nodes if opinion_dict.get(n) in [1, 2]]
        if not active_nodes:
            if debug:
                print("WARNING: No active nodes with opinions 1 or 2")
            return 0.0
        
        # Count opinions for debugging
        if debug:
            opinion_counts = {0: 0, 1: 0, 2: 0}
            for node in nodes:
                op = opinion_dict.get(node, 0)
                opinion_counts[op] = opinion_counts.get(op, 0) + 1
            print(f"Opinion distribution: Neutral={opinion_counts.get(0, 0)}, A={opinion_counts.get(1, 0)}, B={opinion_counts.get(2, 0)}")
            
        stay_count = 0
        cross_count = 0
        neutral_end_count = 0
        
        for i in range(num_walks):
            start_node = rng.choice(active_nodes)
            start_opinion = opinion_dict[start_node]
            
            current_node = start_node
            for step in range(walk_len):
                neighbors = list(G.neighbors(current_node))
                if not neighbors:
                    break
                current_node = rng.choice(neighbors)
                
                if debug and i == 0:  # Debug first walk
                    print(f"  Step {step}: node {current_node}, opinion {opinion_dict.get(current_node)}")
                
            end_node = current_node
            end_opinion = opinion_dict.get(end_node, 0)
            
            if end_opinion == start_opinion:
                stay_count += 1
            elif end_opinion != 0 and end_opinion in [1, 2]:  # Crossed to other group
                cross_count += 1
            else:  # Ended in neutral
                neutral_end_count += 1
            
        total_valid = stay_count + cross_count
        if total_valid == 0:
            if debug:
                print(f"WARNING: All walks ended in neutral nodes ({neutral_end_count} walks)")
            return 0.0
        
        prob_stay = stay_count / total_valid
        prob_cross = cross_count / total_valid
        
        if debug:
            print(f"RWC Debug: stay={stay_count}, cross={cross_count}, neutral_end={neutral_end_count}")
            print(f"  P(stay)={prob_stay:.4f}, P(cross)={prob_cross:.4f}, RWC={prob_stay - prob_cross:.4f}")
        
        return prob_stay - prob_cross
