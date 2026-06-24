import os
import subprocess
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
 
def run_experiments():
    buildings = {
        "Benito Juarez": ("output_Benito_Juarez/graph_data.json", "Benito Juarez.png", "output_Benito_Juarez"),
        "Mongar": ("output_Mongar/graph_data.json", "Mongar.png", "output_Mongar"),
        "RIAU": ("output_RIAU/graph_data.json", "RIAU.png", "output_RIAU")
    }
    
    seeds = [42, 123, 999]
    conditions = [("baseline", "--baseline"), ("proposed", "")]
    
    results = []
    
    for b_name, (graph, img, out_dir) in buildings.items():
        for cond_name, flag in conditions:
            for seed in seeds:
                print(f"Running {b_name} | {cond_name} | Seed {seed}")
                
                seed_out_dir = os.path.join(out_dir, f"seed_{seed}")
                os.makedirs(seed_out_dir, exist_ok=True)
                # Changed python3 to python for Windows compatibility
                cmd = f"python simulation_equity_gcn.py \"{graph}\" \"{img}\" --output_dir \"{seed_out_dir}\" --seed {seed}"
                if flag:
                    cmd += f" {flag}"
                    
                subprocess.run(cmd, shell=True, check=True)
                
                report_file = f"equity_gcn_report{'_baseline' if cond_name == 'baseline' else ''}.json"
                report_path = os.path.join(seed_out_dir, report_file)
                
                with open(report_path, "r") as f:
                    data = json.load(f)
                    
                metrics = data.get("group_metrics", {})
                
                row = {
                    "building": b_name,
                    "routing_method": cond_name,
                    "seed": seed,
                    "evac_time_able": metrics.get("able_bodied", {}).get("avg_evac_time"),
                    "evac_time_elderly": metrics.get("elderly", {}).get("avg_evac_time"),
                    "evac_time_wheelchair": metrics.get("wheelchair", {}).get("avg_evac_time"),
                    "evac_time_injured": metrics.get("injured", {}).get("avg_evac_time"),
                    "fed_peak_able": metrics.get("able_bodied", {}).get("peak_fed"),
                    "fed_peak_elderly": metrics.get("elderly", {}).get("peak_fed"),
                    "fed_peak_wheelchair": metrics.get("wheelchair", {}).get("peak_fed"),
                    "fed_peak_injured": metrics.get("injured", {}).get("peak_fed"),
                    "incap_rate_able": metrics.get("able_bodied", {}).get("incap_rate"),
                    "incap_rate_elderly": metrics.get("elderly", {}).get("incap_rate"),
                    "incap_rate_wheelchair": metrics.get("wheelchair", {}).get("incap_rate"),
                    "incap_rate_injured": metrics.get("injured", {}).get("incap_rate"),
                    "equity_gap": data.get("equity_gap_score"),
                    "resilience_score": data.get("overall_resilience_score")
                }
                results.append(row)
                
                # Incremental save (keeping the optimization I added earlier)
                df = pd.DataFrame(results)
                df.to_csv("equity_experiments_summary.csv", index=False)
                
    generate_figures(df)
 
def generate_figures(df):
    os.makedirs("results", exist_ok=True)
    
    # Average across seeds
    df_mean = df.groupby(['building', 'routing_method']).mean(numeric_only=True).reset_index()
 
    # 1. Grouped bar chart - Evacuation Time
    metrics_evac = ['evac_time_able', 'evac_time_elderly', 'evac_time_wheelchair', 'evac_time_injured']
    df_evac = pd.melt(df_mean, id_vars=['building', 'routing_method'], value_vars=metrics_evac,
                      var_name='Agent Type', value_name='Evacuation Time')
    df_evac['Agent Type'] = df_evac['Agent Type'].str.replace('evac_time_', '').str.title()
    
    g = sns.catplot(data=df_evac, x='Agent Type', y='Evacuation Time', hue='routing_method', col='building', 
                    kind='bar', height=5, aspect=1.2)
    g.fig.suptitle('Evacuation Time per Agent Type: Baseline vs Proposed', y=1.05)
    g.savefig('results/fig1_evacuation_time.png', dpi=300)
    
    # 2. Grouped bar chart - Incapacitation rate
    metrics_incap = ['incap_rate_able', 'incap_rate_elderly', 'incap_rate_wheelchair', 'incap_rate_injured']
    df_incap = pd.melt(df_mean, id_vars=['building', 'routing_method'], value_vars=metrics_incap,
                       var_name='Agent Type', value_name='Incapacitation Rate')
    df_incap['Agent Type'] = df_incap['Agent Type'].str.replace('incap_rate_', '').str.title()
    
    g = sns.catplot(data=df_incap, x='Agent Type', y='Incapacitation Rate', hue='routing_method', col='building', 
                    kind='bar', height=5, aspect=1.2)
    g.fig.suptitle('Incapacitation Rate per Agent Type: Baseline vs Proposed', y=1.05)
    g.savefig('results/fig2_incapacitation_rate.png', dpi=300)
    
    # 3. Line chart - Equity gap score across buildings
    plt.figure(figsize=(8, 5))
    sns.pointplot(data=df_mean, x='building', y='equity_gap', hue='routing_method', markers=['o', 's'])
    plt.title('Equity Gap Score across Buildings')
    plt.ylabel('Equity Gap Score (Standard Deviation of Evac Times)')
    plt.grid(True, alpha=0.3)
    plt.savefig('results/fig3_equity_gap.png', dpi=300)
    plt.close()
    
    # 4. Heatmap - percentage improvement
    # We want (Baseline - Proposed) / Baseline for Incap Rate and Equity Gap
    # Positive means Proposed is better
    pivot_baseline = df_mean[df_mean['routing_method'] == 'baseline'].set_index('building')
    pivot_proposed = df_mean[df_mean['routing_method'] == 'proposed'].set_index('building')
    
    improvement = pd.DataFrame(index=pivot_baseline.index)
    for col in metrics_incap + ['equity_gap', 'evac_time_able']:
        base_val = pivot_baseline[col]
        prop_val = pivot_proposed[col]
        # Avoid division by zero
        improvement[col] = np.where(base_val > 0, ((base_val - prop_val) / base_val) * 100, 0)
        
    plt.figure(figsize=(10, 6))
    sns.heatmap(improvement, annot=True, cmap='RdYlGn', fmt='.1f', center=0)
    plt.title('Percentage Improvement of Proposed over Baseline (%)')
    plt.tight_layout()
    plt.savefig('results/fig4_improvement_heatmap.png', dpi=300)
    plt.close()
    
if __name__ == "__main__":
    run_experiments()
