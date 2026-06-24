import os
import subprocess

MAPS = [
    # {"name": "Mongar", "img": "Mongar.png"},
    {"name": "RIAU", "img": "RIAU.png"},
    # {"name": "Benito_Juarez", "img": "Benito Juarez.png"}
]

def run_pipeline():
    for m in MAPS:
        name = m['name']
        img = m['img']
        
        print(f"\n=== Processing {name} ===")
        
        if not os.path.exists(img):
            print(f"Skipping {name}: Image {img} not found.")
            continue
            
        output_dir = f"output_{name}"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        json_path = os.path.join(output_dir, "graph_data.json")
        overlay_path = os.path.join(output_dir, "graph_overlay.png")
        
        # 1. Extract Graph
        print(f"Extracting graph for {name}...")
        cmd_extract = [
            "python", "extract_graph.py",
            img,
            "--output_json", json_path,
            "--output_img", overlay_path
        ]
        subprocess.run(cmd_extract, check=True)
        
        # 2. Run Simulation
        print(f"Running simulation for {name}...")
        cmd_sim = [
            "python", "simulation.py",
            json_path,
            img,
            "--output_dir", output_dir
        ]
        
        if "RIAU" in name:
             # More users for RIAU, still moving freely (1000 on 5121 nodes = ~20% occupancy)
             cmd_sim.extend(["--agent_count", "1000", "--signboard_count", "400"])
        else:
             cmd_sim.extend(["--agent_count", "500", "--signboard_count", "400"])
             
        subprocess.run(cmd_sim, check=True)
        print(f"Completed {name}.\n\n")

if __name__ == "__main__":
    run_pipeline()
