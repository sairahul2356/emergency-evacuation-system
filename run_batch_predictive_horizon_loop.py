import os
import subprocess


MAPS = [
    {"name": "Mongar", "img": "Mongar.png"},
    {"name": "RIAU", "img": "RIAU.png"},
    {"name": "Benito_Juarez", "img": "Benito Juarez.png"},
]


def run_pipeline():
    for m in MAPS:
        name = m["name"]
        img = m["img"]
        output_dir = f"output_{name}"
        graph_path = os.path.join(output_dir, "graph_data.json")

        print(f"\n=== Running predictive horizon loop for {name} ===")
        if not os.path.exists(output_dir):
            print(f"Directory {output_dir} not found. Skipping.")
            continue
        if not os.path.exists(graph_path):
            print(f"{graph_path} not found. Skipping.")
            continue
        if not os.path.exists(img):
            print(f"{img} not found. Skipping.")
            continue

        cmd = [
            "python",
            "simulation_predictive_horizon_loop.py",
            graph_path,
            img,
            "--output_dir",
            output_dir,
            "--max_frames",
            "300",
            "--horizon_frames",
            "30",
            "--seed",
            "42",
        ]
        if "RIAU" in name:
            cmd.extend(["--agent_count", "900"])
        else:
            cmd.extend(["--agent_count", "450"])

        subprocess.run(cmd, check=True)
        print(f"Completed predictive horizon loop for {name}.")


if __name__ == "__main__":
    run_pipeline()
