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

        print(f"\n=== Running Periodic Dynamic Rerouting for {name} ===")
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
            "simulation_periodic_dynamic_rerouting.py",
            graph_path,
            img,
            "--output_dir",
            output_dir,
            "--frames",
            "450",
            "--seed",
            "42",
            "--reroute_interval",
            "20",
        ]

        if "RIAU" in name:
            cmd.extend(["--agent_count", "1000"])
        else:
            cmd.extend(["--agent_count", "500"])

        subprocess.run(cmd, check=True)
        print(f"Completed periodic dynamic rerouting for {name}.")


if __name__ == "__main__":
    run_pipeline()
