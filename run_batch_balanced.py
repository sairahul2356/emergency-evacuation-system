import os
import subprocess

MAPS = [
    {"name": "Mongar", "img": "Mongar.png"},
    {"name": "RIAU", "img": "RIAU.png"},
    {"name": "Benito_Juarez", "img": "Benito Juarez.png"}
]

def run_pipeline():
    for m in MAPS:
        name = m['name']
        img = m['img']
        
        print(f"\n=== Running Balanced Simulation for {name} ===")
        
        output_dir = f"output_{name}"
        if not os.path.exists(output_dir):
            print(f"Directory {output_dir} not found. Skipping.")
            continue
            
        json_path = os.path.join(output_dir, "graph_data.json")
        
        # Run Simulation
        print(f"Executing two-stage exit balancing protocol for {name}...")
        cmd_sim = [
            "python", "simulation_balanced.py",
            json_path,
            img,
            "--output_dir", output_dir
        ]
        
        cmd_sim.extend(["--agent_count", "1000"])
             
        subprocess.run(cmd_sim, check=True)
        print(f"Completed balanced run for {name}.\n\n")

if __name__ == "__main__":
    run_pipeline()
