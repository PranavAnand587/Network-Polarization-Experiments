# Community Detection and Ideological Polarization

**Modeling Echo Chamber Formation through Competing Information Diffusion in Social Networks**

## Overview

This project implements a computational framework to study how echo chambers emerge when two conflicting narratives spread simultaneously across social networks. The implementation is based on graph theory and network science principles, combining realistic network topologies with competing opinion dynamics.

## Features

### Core Components

1. **Graph Generation** (`src/graph_generator.py`)
   - Erdős-Rényi (ER) random graphs
   - Barabási-Albert (BA) scale-free networks
   - Watts-Strogatz (WS) small-world networks
   - Stochastic Block Models (SBM)

2. **Opinion Initialization** (`src/opinion_model.py`)
   - Binary opinion assignment
   - Multiple seeding strategies:
     - Random selection
     - High-degree nodes (influencers)
     - Low-degree nodes
     - Community-based seeding
     - Betweenness centrality

3. **Diffusion Models** (`src/diffusion.py`)
   - Independent Cascade (IC) model for competing narratives
   - Deterministic simulation with RNG seeding
   - Timestep-by-timestep metrics tracking
   - Handles simultaneous exposure to both narratives

4. **Polarization Metrics** (`src/metrics.py`)
   - **Modularity (Q)**: Community structure strength
   - **Assortativity (r)**: Opinion correlation on edges
   - **Homophily**: Fraction of same-opinion neighbors
   - **Random Walk Controversy (RWC)**: Monte Carlo-based controversy measure

5. **Validation** (`src/validation.py`)
   - Louvain community detection
   - Normalized Mutual Information (NMI)
   - Null model generation (degree-preserving randomization)

## Installation

```bash
# Clone or navigate to the project directory
cd GTNS

# Install dependencies
pip install -r requirements.txt
```

### Requirements
- Python 3.7+
- networkx
- numpy
- pandas
- matplotlib
- seaborn
- python-louvain
- scipy
- scikit-learn

## Usage

### Quick Start

```bash
# Run baseline experiment (5 repeats, WS network)
python experiments/experiment_1_enhanced.py

# Generate enhanced visualizations
python scripts/plot_enhanced.py

# Create network visualizations
python scripts/visualize_networks.py

# Generate summary figure
python scripts/create_summary_figure.py
```

### Experiments

#### Experiment 1: Baseline Polarization Emergence
```bash
python experiments/experiment_1_enhanced.py
```
- Network: Watts-Strogatz ($n=1000, k=10, p=0.1$)
- Seeds: 50 per narrative
- Infection probability: $/beta=0.3$
- Tracks metrics over time during diffusion

**Output:**
- `data/experiment_1_enhanced_results.csv`: Final metrics per run
- `data/experiment_1_enhanced_timeseries.csv`: Metrics at each timestep
- `data/experiment_1_enhanced_config.json`: Configuration parameters

#### Experiment 2: Topology Comparison
```bash
python experiments/experiment_2_topology.py
```
Compares ER, BA, WS, and SBM topologies.

**Output:**
- `data/experiment_2_results.csv`
- `data/experiment_2_config.json`

#### Parameter Sensitivity Analysis
```bash
python experiments/parameter_sensitivity.py
```
Tests effects of:
- Infection probability $/beta$ (0.1 to 0.5)
- Initial opinion skew (30-70 to 70-30)

**Output:**
- `data/parameter_sweep_beta.csv`
- `data/parameter_sweep_skew.csv`
- Corresponding plots

### Visualization Scripts

#### Enhanced Plots
```bash
python scripts/plot_enhanced.py
```
Generates:
- `diffusion_enhanced.png`: Adoption curves with confidence intervals
- `metrics_over_time.png`: Modularity, assortativity, homophily evolution
- `summary_statistics.png`: Distribution of metrics across runs
- `null_model_comparison.png`: Observed vs randomized baseline

#### Network Visualizations
```bash
python scripts/visualize_networks.py
```
Creates before/after network layouts for all topologies.

#### Statistical Analysis
```bash
python scripts/statistical_analysis.py
```
Performs:
- Kruskal-Wallis test (overall topology differences)
- Pairwise Mann-Whitney U tests
- Effect size analysis (Cohen's d)

**Output:**
- `data/statistical_comparison.png`
- Detailed statistical report in console

#### Summary Figure
```bash
python scripts/create_summary_figure.py
```
Creates a comprehensive 4-panel figure:
- A) Network visualization
- B) Diffusion dynamics
- C) Metrics evolution
- D) Topology comparison

## Key Results

### Critical Findings

1. **RWC Implementation**: Fixed to use shorter random walks (20 steps) and proper group tracking. RWC scores now range from -0.08 to +0.07, indicating measurable controversy.

2. **Topology Effects** (statistically significant):
   - **WS networks** show highest modularity (Q ≈ 0.15) - **highly significant** (p < 0.001)
   - ER, BA, SBM show lower modularity (Q ≈ 0.08)
   - Effect size: **Large** (Cohen's d > 4.6)

3. **Metrics Evolution**:
   - Modularity rises from ~0 to final value over 9-13 timesteps
   - Assortativity and homophily increase as diffusion progresses
   - Polarization "crystallizes" early in diffusion process

4. **Null Model Validation**:
   - Observed modularity is ~5× higher than degree-preserving null model
   - Confirms that clustering is not random artifact

### Statistical Significance

From Kruskal-Wallis test:
- **Modularity**: H = 23.75, p < 0.001 ***
- **RWC**: H = 4.30, p = 0.23 (not significant)

Pairwise comparisons (Mann-Whitney U):
- WS vs ER: p < 0.001 ***
- WS vs BA: p < 0.001 ***
- WS vs SBM: p < 0.001 ***

## Project Structure

```
GTNS/
├── src/
│   ├── graph_generator.py      # Network topology generation
│   ├── opinion_model.py        # Opinion initialization & seeding
│   ├── diffusion.py            # Competing diffusion simulation
│   ├── metrics.py              # Polarization metrics
│   └── validation.py           # Community detection & validation
├── experiments/
│   ├── experiment_1_baseline.py
│   ├── experiment_1_enhanced.py
│   ├── experiment_2_topology.py
│   └── parameter_sensitivity.py
├── scripts/
│   ├── plot_results.py
│   ├── plot_enhanced.py
│   ├── visualize_networks.py
│   ├── statistical_analysis.py
│   └── create_summary_figure.py
├── data/                       # Generated data and plots
├── requirements.txt
└── README.md
```

## Configuration

Default parameters (can be modified in experiment scripts):

```python
config = {
    'n': 1000,              # Number of nodes
    'k': 10,                # WS: nearest neighbors
    'p_rewire': 0.1,        # WS: rewiring probability
    'seeds_per_side': 50,   # Seeds per narrative
    'beta': 0.3,            # Infection probability
    'repeats': 10,          # Number of runs
    'base_seed': 42         # Random seed base
}
```

## Methodology

### Diffusion Process

1. Initialize network with chosen topology
2. Select seed nodes for narratives A and B
3. At each timestep:
   - Active nodes attempt to infect neutral neighbors
   - Infection succeeds with probability $/beta$
   - If exposed to both narratives, node randomly chooses one
4. Continue until no new adoptions occur
5. Calculate final polarization metrics

### Metrics Calculation

- **Modularity**: $Q = \frac{1}{2m} \sum_{i,j} [A_{ij} - \frac{d_i \cdot d_j}{2m}] \delta(c_i, c_j)$
- **Assortativity**: Pearson correlation of opinions on connected nodes
- **Homophily**: Average fraction of same-opinion neighbors
- **RWC**: P(stay in group) - P(cross to other group) via random walks

## Improvements Implemented

### Critical Fixes ✅
- [x] Fixed RWC calculation (shorter walks, better tracking)
- [x] Metrics tracked over time during diffusion
- [x] Debugging output for first run

### Important Improvements ✅
- [x] Statistical significance testing (Kruskal-Wallis, Mann-Whitney U)
- [x] Network visualizations (before/after diffusion)
- [x] Parameter sensitivity analysis (β, initial skew)
- [x] Enhanced plots with confidence intervals
- [x] Null model comparison
- [x] Summary statistics with effect sizes

### Nice-to-Have Additions ⏳
- [ ] Asymmetric transmission rates
- [ ] Innate bias/confirmation bias modeling
- [ ] Intervention experiments (edge rewiring, counter-narratives)
- [ ] Alternative diffusion models (SIR, Bounded Confidence)
- [ ] Real-world data validation

## Citation

If you use this code, please cite:

```
Jayanandan, P., & Setia, P. (2025). Community Detection and Ideological Polarization: 
Modeling Echo Chamber Formation through Competing Information Diffusion in Social Networks.
CS-4231: Graph Theory and Network Science.
```

## References

1. Interian, R., et al. (2023). Network polarization, filter bubbles, and echo chambers. arXiv:2207.13799.
2. Chitra, U., & Musco, C. (2019). Understanding filter bubbles and polarization in social networks. arXiv:1906.08772.
3. Garimella, K., et al. (2018). Quantifying controversy on social media. ACM Trans. Soc. Comput.
4. Watts, D.J., & Strogatz, S.H. (1998). Collective dynamics of 'small-world' networks. Nature, 393.

## License

This project is for academic purposes.

## Contact

For questions or collaboration:
- Pranav Jayanandan
- Praphpreet Setia
