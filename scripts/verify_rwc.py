import networkx as nx
import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.metrics import MetricsCalculator

def verify_rwc():
    print("=== RWC Verification on Toy Polarized Graph ===")
    
    # Create two cliques of size 10 connected by a single edge
    G = nx.Graph()
    clique_size = 10
    
    # Clique A (0-9)
    for i in range(clique_size):
        for j in range(i+1, clique_size):
            G.add_edge(i, j)
            
    # Clique B (10-19)
    for i in range(clique_size, 2*clique_size):
        for j in range(i+1, 2*clique_size):
            G.add_edge(i, j)
            
    # Bridge
    G.add_edge(clique_size-1, clique_size)
    
    # Opinions
    opinion_dict = {}
    for i in range(clique_size):
        opinion_dict[i] = 1
    for i in range(clique_size, 2*clique_size):
        opinion_dict[i] = 2
        
    print(f"Graph: 2 cliques of size {clique_size} connected by 1 edge.")
    print("This represents EXTREME polarization.")
    
    # Test different walk lengths
    for length in [5, 10, 20, 50, 100]:
        rwc = MetricsCalculator.calculate_rwc(G, opinion_dict, num_walks=2000, walk_len=length, seed=42)
        print(f"Walk Length {length}: RWC = {rwc:.4f}")
        
    print("\nInterpretation:")
    print("If RWC is close to 1.0, it detects the polarization.")
    print("If RWC is close to 0.0, it fails to detect it.")

if __name__ == "__main__":
    verify_rwc()
