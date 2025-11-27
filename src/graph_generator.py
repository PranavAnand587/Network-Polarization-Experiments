import networkx as nx
import numpy as np

class GraphGenerator:
    """
    Generates various network topologies for polarization experiments.
    """
    
    @staticmethod
    def generate_erdos_renyi(n, p, seed=None):
        """
        Generates an Erdos-Renyi random graph.
        
        Args:
            n (int): Number of nodes.
            p (float): Probability of edge creation.
            seed (int, optional): Random seed.
            
        Returns:
            nx.Graph: Generated graph.
        """
        return nx.erdos_renyi_graph(n, p, seed=seed)

    @staticmethod
    def generate_barabasi_albert(n, m, seed=None):
        """
        Generates a Barabasi-Albert scale-free graph.
        
        Args:
            n (int): Number of nodes.
            m (int): Number of edges to attach from a new node to existing nodes.
            seed (int, optional): Random seed.
            
        Returns:
            nx.Graph: Generated graph.
        """
        return nx.barabasi_albert_graph(n, m, seed=seed)

    @staticmethod
    def generate_watts_strogatz(n, k, p, seed=None):
        """
        Generates a Watts-Strogatz small-world graph.
        
        Args:
            n (int): Number of nodes.
            k (int): Each node is joined with its k nearest neighbors in a ring topology.
            p (float): The probability of rewiring each edge.
            seed (int, optional): Random seed.
            
        Returns:
            nx.Graph: Generated graph.
        """
        return nx.watts_strogatz_graph(n, k, p, seed=seed)

    @staticmethod
    def generate_sbm(n, sizes, p_in, p_out, seed=None):
        """
        Generates a Stochastic Block Model (SBM) graph.
        
        Args:
            n (int): Total number of nodes (unused if sizes is provided, but kept for API consistency).
            sizes (list): List containing the size of each community.
            p_in (float): Probability of edges within communities.
            p_out (float): Probability of edges between communities.
            seed (int, optional): Random seed.
            
        Returns:
            nx.Graph: Generated graph.
        """
        # Create probability matrix
        k = len(sizes)
        probs = np.full((k, k), p_out)
        np.fill_diagonal(probs, p_in)
        
        return nx.stochastic_block_model(sizes, probs, seed=seed)
