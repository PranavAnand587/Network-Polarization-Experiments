# Walkthrough - Community Detection and Ideological Polarization

## Completed Work
I have implemented the computational framework for modeling echo chamber formation as requested. The solution includes:

1.  **Graph Construction**: Support for Erdős-Rényi, Barabási-Albert, Watts-Strogatz, and Stochastic Block Models (SBM).
2.  **Opinion Initialization**: Flexible seeding strategies (random, high-degree, community, etc.).
3.  **Diffusion Model**: Deterministic Independent Cascade model for competing narratives with history tracking.
4.  **Metrics**: Modularity, Assortativity, Homophily, and Monte Carlo-based Random Walk Controversy (RWC).
5.  **Validation**: Integration with Louvain community detection and Null Model comparison.
6.  **Experiments**: Two main experiments (Baseline & Topology Comparison) with repeats and detailed logging.

## Verification Results

### Experiment 1: Baseline Polarization
I ran the baseline experiment on a Watts-Strogatz network ($n=1000$, $k=10$, $p=0.1$) with 10 repeats.
- **Modularity**: Consistently rose to ~0.15 (lower than the theoretical max of 0.4 mentioned in some contexts, but significant for this topology).
- **RWC**: Showed variation, capturing the "controversy" of the partition.
- **Diffusion**: The timeseries plot shows the spread of both narratives over time.

![Diffusion Timeseries](file:///d:/Projects/GTNS/data/experiment_1_diffusion.png)

### Experiment 2: Topology Comparison
I compared ER, BA, WS, and SBM topologies.
- **SBM** naturally showed the highest modularity and RWC due to its pre-defined community structure.
- **BA** (Scale-Free) showed interesting dynamics driven by hubs.
- **ER** (Random) served as a low-polarization baseline.

![Modularity Comparison](file:///d:/Projects/GTNS/data/experiment_2_modularity.png)
![RWC Comparison](file:///d:/Projects/GTNS/data/experiment_2_rwc.png)

## How to Run
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run Experiment 1**:
    ```bash
    python experiments/experiment_1_baseline.py
    ```
3.  **Run Experiment 2**:
    ```bash
    python experiments/experiment_2_topology.py
    ```
4.  **Plot Results**:
    ```bash
    python scripts/plot_results.py
    ```
