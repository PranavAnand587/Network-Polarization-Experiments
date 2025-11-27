import networkx as nx
import community as community_louvain
from sklearn.metrics import normalized_mutual_info_score

class ValidationEngine:
    """
    Handles validation of echo chambers against structural communities.
    """
    
    @staticmethod
    def detect_communities_louvain(G, seed=None):
        """
        Detects communities using the Louvain method.
        
        Args:
            G (nx.Graph): The network.
            seed (int, optional): Random seed.
            
        Returns:
            dict: node_id -> community_id.
        """
        return community_louvain.best_partition(G, random_state=seed)

    @staticmethod
    def calculate_nmi(true_labels, predicted_labels):
        """
        Calculates Normalized Mutual Information between two clusterings.
        
        Args:
            true_labels (list): List of true labels (e.g., opinions).
            predicted_labels (list): List of predicted labels (e.g., communities).
            
        Returns:
            float: NMI score.
        """
        return normalized_mutual_info_score(true_labels, predicted_labels)

    @staticmethod
    def generate_null_model(G, seed=None):
        """
        Generates a degree-preserving randomized null model (configuration model).
        
        Args:
            G (nx.Graph): The original network.
            seed (int, optional): Random seed.
            
        Returns:
            nx.Graph: Randomized graph with same degree sequence.
        """
        # configuration_model can result in parallel edges and self-loops.
        # usually we want a simple graph. 
        # nx.expected_degree_graph is an option, or double_edge_swap.
        # double_edge_swap preserves exact degrees and connectivity if carefully done.
        
        G_null = G.copy()
        # Perform edge swaps to randomize while preserving degrees
        # nswap = 10 * num_edges is a common heuristic
        nswap = 10 * G.number_of_edges()
        try:
            nx.double_edge_swap(G_null, nswap=nswap, max_tries=nswap*10, seed=seed)
        except nx.NetworkXError:
            # Fallback if graph is too small or constrained
            pass
            
        return G_null
