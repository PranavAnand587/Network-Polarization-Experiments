import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_experiment_1():
    data_path = 'data/experiment_1_timeseries.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    # Aggregate over runs
    df_agg = df.groupby('step').agg({
        'count_A': ['mean', 'std'],
        'count_B': ['mean', 'std']
    }).reset_index()
    
    plt.figure(figsize=(10, 6))
    
    # Plot A
    plt.plot(df_agg['step'], df_agg['count_A']['mean'], label='Narrative A', color='blue')
    plt.fill_between(df_agg['step'], 
                     df_agg['count_A']['mean'] - df_agg['count_A']['std'],
                     df_agg['count_A']['mean'] + df_agg['count_A']['std'],
                     alpha=0.2, color='blue')
                     
    # Plot B
    plt.plot(df_agg['step'], df_agg['count_B']['mean'], label='Narrative B', color='red')
    plt.fill_between(df_agg['step'], 
                     df_agg['count_B']['mean'] - df_agg['count_B']['std'],
                     df_agg['count_B']['mean'] + df_agg['count_B']['std'],
                     alpha=0.2, color='red')
                     
    plt.xlabel('Time Step')
    plt.ylabel('Number of Adopters')
    plt.title('Diffusion of Competing Narratives (Experiment 1)')
    plt.legend()
    plt.grid(True)
    plt.savefig('data/experiment_1_diffusion.png')
    print("Saved data/experiment_1_diffusion.png")

def plot_experiment_2():
    data_path = 'data/experiment_2_results.csv'
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
        
    df = pd.read_csv(data_path)
    
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='topology', y='modularity', data=df)
    plt.title('Modularity by Topology')
    plt.savefig('data/experiment_2_modularity.png')
    print("Saved data/experiment_2_modularity.png")
    
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='topology', y='rwc', data=df)
    plt.title('RWC Score by Topology')
    plt.savefig('data/experiment_2_rwc.png')
    print("Saved data/experiment_2_rwc.png")

if __name__ == "__main__":
    plot_experiment_1()
    plot_experiment_2()
