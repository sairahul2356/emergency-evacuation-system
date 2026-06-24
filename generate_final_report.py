import pandas as pd
import numpy as np
import os

def generate_report():
    if not os.path.exists("equity_experiments_summary.csv"):
        print("Summary CSV not found.")
        return
        
    df = pd.read_csv("equity_experiments_summary.csv")
    
    # Average across seeds
    df_mean = df.groupby(['building', 'routing_method']).mean(numeric_only=True).reset_index()
    
    pivot = df_mean.pivot(index='building', columns='routing_method')
    
    report = "# Equity-Aware Evacuation Simulation Results\n\n"
    report += "## Performance Comparison\n\n"
    
    for building in df['building'].unique():
        report += f"### {building}\n"
        b_data = df_mean[df_mean['building'] == building]
        baseline = b_data[b_data['routing_method'] == 'baseline'].iloc[0]
        proposed = b_data[b_data['routing_method'] == 'proposed'].iloc[0]
        
        eg_imp = ((baseline['equity_gap'] - proposed['equity_gap']) / baseline['equity_gap']) * 100
        res_imp = proposed['resilience_score'] - baseline['resilience_score']
        
        report += "| Metric | Baseline | Proposed | Improvement |\n"
        report += "| :--- | :---: | :---: | :---: |\n"
        report += f"| Equity Gap Score | {baseline['equity_gap']:.2f} | {proposed['equity_gap']:.2f} | {eg_imp:+.1f}% |\n"
        report += f"| Resilience Score | {baseline['resilience_score']:.2f} | {proposed['resilience_score']:.2f} | {res_imp:+.1f} pts |\n"
        
        report += "\n#### Inequity Analysis (Evacuation Times)\n"
        report += "| Agent Type | Baseline (Avg) | Proposed (Avg) | Delta |\n"
        report += "| :--- | :---: | :---: | :---: |\n"
        report += f"| Able-bodied | {baseline['evac_time_able']:.1f} | {proposed['evac_time_able']:.1f} | {proposed['evac_time_able'] - baseline['evac_time_able']:+.1f} |\n"
        report += f"| Elderly | {baseline['evac_time_elderly']:.1f} | {proposed['evac_time_elderly']:.1f} | {proposed['evac_time_elderly'] - baseline['evac_time_elderly']:+.1f} |\n"
        report += f"| Wheelchair | {baseline['evac_time_wheelchair']:.1f} | {proposed['evac_time_wheelchair']:.1f} | {proposed['evac_time_wheelchair'] - baseline['evac_time_wheelchair']:+.1f} |\n"
        report += f"| Injured | {baseline['evac_time_injured']:.1f} | {proposed['evac_time_injured']:.1f} | {proposed['evac_time_injured'] - baseline['evac_time_injured']:+.1f} |\n"
        report += "\n"

    with open("results/final_summary.md", "w") as f:
        f.write(report)
    print("Final summary report generated in results/final_summary.md")

if __name__ == "__main__":
    generate_report()
