import networkx as nx
import numpy as np
import community as community_louvain

class OpinionInitializer:
    """
    Handles initialization of opinions and seed selection.
    """
    
    @staticmethod
    def assign_binary_opinions(G, phi, seed=None):
        """
        Assigns binary opinions (-1, +1) to all nodes based on skew phi.
        
        Args:
            G (nx.Graph): The network.
            phi (float): Fraction of nodes with opinion +1 (0 <= phi <= 1).
            seed (int, optional): Random seed.
            
        Returns:
            dict: Dictionary mapping node_id -> opinion (-1 or +1).
        """
        rng = np.random.default_rng(seed)
        opinions = {}
        nodes = list(G.nodes())
        
        # Determine number of +1 nodes
        num_pos = int(len(nodes) * phi)
        
        # Randomly shuffle nodes to assign opinions
        shuffled_nodes = rng.permutation(nodes)
        
        for i, node in enumerate(shuffled_nodes):
            if i < num_pos:
                opinions[node] = 1
            else:
                opinions[node] = -1
                
        return opinions

    @staticmethod
    def assign_seeds(G, num_seeds, strategy='random', seed=None):
        """
        Selects seed nodes based on the specified strategy.
        
        Args:
            G (nx.Graph): The network.
            num_seeds (int): Number of seeds to select.
            strategy (str): 'random', 'high_degree', 'community', 'low_degree', 'betweenness'.
            seed (int, optional): Random seed.
            
        Returns:
            list: List of selected seed node IDs.
        """
        rng = np.random.default_rng(seed)
        nodes = list(G.nodes())
        
        if strategy == 'random':
            return list(rng.choice(nodes, size=num_seeds, replace=False))
            
        elif strategy == 'high_degree':
            # Sort nodes by degree descending
            sorted_nodes = sorted(G.degree, key=lambda x: x[1], reverse=True)
            return [n for n, d in sorted_nodes[:num_seeds]]
            
        elif strategy == 'low_degree':
            # Sort nodes by degree ascending
            sorted_nodes = sorted(G.degree, key=lambda x: x[1])
            return [n for n, d in sorted_nodes[:num_seeds]]
            
        elif strategy == 'betweenness':
            # Calculate betweenness centrality (expensive for large graphs)
            # Use k=min(n, 100) for approximation on large graphs if needed, 
            # but for <5000 nodes exact is usually okay-ish, though slow.
            # Let's stick to exact for now as n=1000 is manageable.
            bc = nx.betweenness_centrality(G)
            sorted_nodes = sorted(bc.items(), key=lambda x: x[1], reverse=True)
            return [n for n, score in sorted_nodes[:num_seeds]]
            
        elif strategy == 'community':
            # Select seeds proportionally from Louvain communities
            partition = community_louvain.best_partition(G, random_state=seed)
            communities = {}
            for node, comm_id in partition.items():
                if comm_id not in communities:
                    communities[comm_id] = []
                communities[comm_id].append(node)
            
            seeds = []
            # Simple approach: round-robin selection from communities until num_seeds reached
            # Or proportional to community size? Let's do round-robin for diversity.
            comm_ids = list(communities.keys())
            while len(seeds) < num_seeds:
                for cid in comm_ids:
                    if communities[cid]:
                        # Pick a random node from this community
                        chosen = rng.choice(communities[cid])
                        seeds.append(chosen)
                        communities[cid].remove(chosen) # Don't pick same node twice
                        if len(seeds) >= num_seeds:
                            break
            return seeds
            
        else:
            raise ValueError(f"Unknown seeding strategy: {strategy}")

    @staticmethod
    def assign_latent_opinions(G, seed=None):
        """
        Assigns latent opinions (1 or 2) to nodes based on community structure.
        This simulates homophily: connected nodes are likely to share latent biases.
        
        Args:
            G (nx.Graph): The network.
            seed (int, optional): Random seed.
            
        Returns:
            dict: node_id -> latent_opinion (1 or 2)
        """
        rng = np.random.default_rng(seed)
        
        # Detect communities
        try:
            partition = community_louvain.best_partition(G, random_state=seed)
        except:
            # Fallback for empty/disconnected graphs
            partition = {n: 0 for n in G.nodes()}
            
        # Group communities
        communities = {}
        for node, comm_id in partition.items():
            if comm_id not in communities:
                communities[comm_id] = []
            communities[comm_id].append(node)
            
        # Assign opinions to communities
        comm_ids = list(communities.keys())
        rng.shuffle(comm_ids)
        
        latent_opinions = {}
        split_idx = len(comm_ids) // 2
        
        # First half gets opinion 1, second half gets opinion 2
        # If only 1 community, split nodes randomly
        if len(comm_ids) == 1:
            nodes = list(G.nodes())
            rng.shuffle(nodes)
            split = len(nodes) // 2
            for i, node in enumerate(nodes):
                latent_opinions[node] = 1 if i < split else 2
        else:
            for i, cid in enumerate(comm_ids):
                op = 1 if i < split_idx else 2
                for node in communities[cid]:
                    latent_opinions[node] = op
                    
        return latent_opinions
