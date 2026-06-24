import os
import subprocess

MAPS = [
    {"name": "Mongar", "img": "Mongar.png"},
    {"name": "RIAU", "img": "RIAU.png"},
    {"name": "Benito_Juarez", "img": "Benito Juarez.png"}
]

def run_firefighter_sims():
    for m in MAPS:
        name = m['name']
        img = m['img']
        output_dir = f"output_{name}"
        graph_path = os.path.join(output_dir, "graph_data.json")
        
        print(f"\n=== Running Firefighter Simulation for {name} ===")
        
        if not os.path.exists(output_dir):
            print(f"Skipping {name}: Output directory {output_dir} not found.")
            continue
            
        if not os.path.exists(graph_path):
            print(f"Skipping {name}: Graph data {graph_path} not found.")
            continue

        cmd = [
            "python", "simulation_firefighter.py",
            graph_path,
            img,
            "--output_dir", output_dir
        ]
        
        try:
            subprocess.run(cmd, check=True)
            print(f"Successfully completed {name}.")
        except subprocess.CalledProcessError as e:
            print(f"Error running simulation for {name}: {e}")

if __name__ == "__main__":
    run_firefighter_sims()
