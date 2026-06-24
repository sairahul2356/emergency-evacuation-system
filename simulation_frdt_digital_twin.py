import argparse
import json
import os
import random
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


class FRDTSystem:
    def __init__(self, graph_path, output_dir, seed=42):
        self.output_dir = output_dir
        self.rng = random.Random(seed)
        self.G = nx.Graph()
        self.pos = {}
        self.exits = []
        self.non_exits = []
        self.fire_origins = []
        self.fire_vec = np.array([2.0, 0.5], dtype=np.float32)
        self.fire_radius_start = 35.0
        self.fire_growth = 0.04
        self.hazard_decay = 0.55
        self.hazard_cap = 0.60
        self.fed_threshold = 1.2
        self.k_fed = 0.016

        self._load_graph(graph_path)
        self._precompute_routes()

    def _load_graph(self, graph_path):
        with open(graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for n in data["nodes"]:
            nid = n["id"]
            self.G.add_node(nid, x=n["x"], y=n["y"], type=n.get("type"))
            self.pos[nid] = (n["x"], n["y"])
        for e in data["edges"]:
            self.G.add_edge(e["source"], e["target"], weight=float(e["weight"]))
        exp = [n for n, d in self.G.nodes(data=True) if d.get("type") == "exit"]
        self.exits = exp if exp else [n for n, deg in self.G.degree() if deg == 1]
        self.non_exits = [n for n in self.G.nodes() if n not in self.exits]

    def _precompute_routes(self):
        # Smart Platform routing cache: node -> exit best path/distance map.
        self.path_cache = {n: {} for n in self.G.nodes()}
        self.dist_cache = {n: {} for n in self.G.nodes()}
        for ex in self.exits:
            paths = nx.single_source_dijkstra_path(self.G, ex, weight="weight")
            dists = nx.single_source_dijkstra_path_length(self.G, ex, weight="weight")
            for n in self.G.nodes():
                if n in paths:
                    p = list(reversed(paths[n]))  # from n to ex
                    self.path_cache[n][ex] = p
                    self.dist_cache[n][ex] = float(dists[n])

    def spawn_fire(self):
        c = self.non_exits[:]
        if not c:
            self.fire_origins = []
            return
        picks = self.rng.sample(c, min(2, len(c)))
        self.fire_origins = [self.pos[p] for p in picks]

    def hazard_grid(self, frame):
        # Fire prediction module
        grid = {}
        if not self.fire_origins:
            for n in self.G.nodes():
                grid[n] = 0.0
            return grid
        radius = self.fire_radius_start + self.fire_growth * frame
        origins = np.array(self.fire_origins, dtype=np.float32) + self.fire_vec * frame
        for n in self.G.nodes():
            p = np.array(self.pos[n], dtype=np.float32)
            d = float(np.min(np.linalg.norm(origins - p, axis=1)))
            if d <= radius:
                h = 1.0
            else:
                h = min(1.0, float(np.exp(-max(0.0, d - radius) / 220.0)))
            grid[n] = float(min(self.hazard_cap, h * self.hazard_decay))
        return grid

    def spawn_agents(self, count):
        if not self.non_exits:
            return []
        nodes = []
        full = count // len(self.non_exits)
        rem = count % len(self.non_exits)
        for _ in range(full):
            c = self.non_exits[:]
            self.rng.shuffle(c)
            nodes.extend(c)
        if rem:
            c = self.non_exits[:]
            self.rng.shuffle(c)
            nodes.extend(c[:rem])
        occ = []
        for i, n in enumerate(nodes):
            occ.append(
                {
                    "id": i,
                    "start_node": n,
                    "curr_node": n,
                    "target_exit": None,
                    "path": [],
                    "path_i": 0,
                    "state": "active",
                    "fed": 0.0,
                }
            )
        return occ

    def projected_fed(self, start_fed, path, hazard):
        fed = float(start_fed)
        for n in path:
            fed += self.k_fed * float(hazard.get(n, 0.0))
        return fed

    def stage1_individual_opt(self, occ, hazard, exit_counts):
        # Stage-1 individual optimization (hazard-weighted cost)
        for o in occ:
            if o["state"] != "active":
                continue
            n = o["curr_node"]
            best = None
            for ex in self.exits:
                p = self.path_cache.get(n, {}).get(ex, [])
                if not p:
                    continue
                dist = self.dist_cache[n][ex]
                proj = self.projected_fed(o["fed"], p, hazard)
                if proj >= self.fed_threshold:
                    continue
                cong = float(exit_counts.get(ex, 0))
                score = (dist / 100.0) + 30.0 * (proj ** 2) + 0.25 * cong
                if best is None or score < best["score"]:
                    best = {"exit": ex, "path": p, "score": score}
            if best:
                o["target_exit"] = best["exit"]
                o["path"] = best["path"]
                o["path_i"] = 0

    def stage2_balance(self, occ, hazard, pct=0.10):
        # Stage-2 community balancing
        active = [o for o in occ if o["state"] == "active" and o.get("target_exit") is not None]
        if not active:
            return {"moved": 0, "most_congested_exit": None}
        counts = Counter(o["target_exit"] for o in active)
        heavy = max(counts, key=lambda e: counts[e])
        cands = [o for o in active if o["target_exit"] == heavy]
        move_n = max(1, int(round(len(cands) * pct))) if cands else 0
        scored = []
        for o in cands:
            n = o["curr_node"]
            cur_d = self.dist_cache.get(n, {}).get(heavy, float("inf"))
            best_alt = None
            for ex in self.exits:
                if ex == heavy:
                    continue
                p = self.path_cache.get(n, {}).get(ex, [])
                if not p:
                    continue
                proj = self.projected_fed(o["fed"], p, hazard)
                if proj >= self.fed_threshold:
                    continue
                d = self.dist_cache[n][ex]
                benefit = cur_d - d - 80.0 * (proj ** 2)
                if best_alt is None or benefit > best_alt["benefit"]:
                    best_alt = {"exit": ex, "benefit": benefit}
            if best_alt:
                scored.append((best_alt["benefit"], o["id"], best_alt["exit"]))
        scored.sort(reverse=True, key=lambda x: x[0])
        picked = {sid: ex for _, sid, ex in scored[:move_n]}
        moved = 0
        for o in occ:
            if o["id"] in picked and o["target_exit"] != picked[o["id"]]:
                o["target_exit"] = picked[o["id"]]
                o["path"] = self.path_cache[o["curr_node"]][o["target_exit"]]
                o["path_i"] = 0
                moved += 1
        return {"moved": moved, "most_congested_exit": heavy}

    def simulate(self, agent_count=500, frames=220, rebalance_every=20):
        os.makedirs(self.output_dir, exist_ok=True)
        self.spawn_fire()
        occ = self.spawn_agents(agent_count)
        hist = {"frame": [], "active": [], "exited": [], "incapacitated": [], "avg_hazard": []}
        stage2_log = []

        for frame in range(frames):
            active = [o for o in occ if o["state"] == "active"]
            if not active:
                break

            # Pipeline: fire state -> hazard prediction -> FED computation ->
            # route optimization -> route assignment -> simulation update
            hazard = self.hazard_grid(frame)
            counts = Counter(o["target_exit"] for o in active if o.get("target_exit") is not None)
            self.stage1_individual_opt(occ, hazard, counts)
            if frame > 0 and frame % rebalance_every == 0:
                stage2_log.append({"frame": frame, **self.stage2_balance(occ, hazard, pct=0.10)})

            self.rng.shuffle(active)
            exits_used = {e: 0 for e in self.exits}
            node_incoming = {}
            node_capacity = 9
            for o in active:
                o["fed"] += self.k_fed * float(hazard.get(o["curr_node"], 0.0))
                if o["fed"] >= self.fed_threshold:
                    o["state"] = "incapacitated"
                    continue
                if o.get("target_exit") is None:
                    continue
                if not o["path"]:
                    p = self.path_cache.get(o["curr_node"], {}).get(o["target_exit"], [])
                    if not p:
                        continue
                    o["path"] = p
                    o["path_i"] = 0
                if o["path_i"] + 1 >= len(o["path"]):
                    nxt = o["curr_node"]
                else:
                    nxt = o["path"][o["path_i"] + 1]
                if node_incoming.get(nxt, 0) >= node_capacity:
                    continue
                node_incoming[nxt] = node_incoming.get(nxt, 0) + 1
                o["curr_node"] = nxt
                o["path_i"] = min(o["path_i"] + 1, max(0, len(o["path"]) - 1))
                o["fed"] += self.k_fed * float(hazard.get(o["curr_node"], 0.0))
                if o["fed"] >= self.fed_threshold:
                    o["state"] = "incapacitated"
                    continue
                if o["curr_node"] in self.exits and exits_used[o["curr_node"]] < 10:
                    exits_used[o["curr_node"]] += 1
                    o["state"] = "exited"

            active = sum(1 for o in occ if o["state"] == "active")
            exited = sum(1 for o in occ if o["state"] == "exited")
            incap = sum(1 for o in occ if o["state"] == "incapacitated")
            avg_h = float(np.mean([hazard.get(o["curr_node"], 0.0) for o in occ if o["state"] == "active"])) if active else 0.0
            hist["frame"].append(frame)
            hist["active"].append(active)
            hist["exited"].append(exited)
            hist["incapacitated"].append(incap)
            hist["avg_hazard"].append(avg_h)

        exit_usage = Counter(o.get("target_exit") for o in occ if o.get("target_exit") is not None)
        return {
            "td_total": int(hist["frame"][-1]) if hist["frame"] else 0,
            "exited": int(sum(1 for o in occ if o["state"] == "exited")),
            "incapacitated": int(sum(1 for o in occ if o["state"] == "incapacitated")),
            "active": int(sum(1 for o in occ if o["state"] == "active")),
            "exit_usage": {e: int(exit_usage.get(e, 0)) for e in self.exits},
            "stage2_log": stage2_log,
            "history": hist,
        }

    def _draw_architecture(self, ax):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        layers = [
            (0.4, 7.2, 2.2, 1.8, "Physical Layer\nbuilding/fire/occupants"),
            (3.1, 7.2, 2.2, 1.8, "Monitoring Layer\nhazard + tracking"),
            (5.8, 7.2, 3.2, 1.8, "Smart Platform\nprediction/FED/\nS1+S2 optimization"),
            (3.8, 4.7, 2.4, 1.5, "Feedback Layer\nroute communication"),
        ]
        for x, y, w, h, t in layers:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, linewidth=1.5))
            ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
        for s, t in [((2.6, 8.1), (3.1, 8.1)), ((5.3, 8.1), (5.8, 8.1)), ((7.3, 7.2), (5.0, 6.2)), ((5.0, 4.7), (1.5, 7.2))]:
            ax.add_patch(FancyArrowPatch(s, t, arrowstyle="->", mutation_scale=10, linewidth=1.2))
        ax.text(
            0.4,
            2.6,
            "Pipeline:\nfire state -> hazard prediction -> FED computation\n-> route optimization -> route assignment -> simulation update",
            fontsize=8,
            va="top",
        )

    def export(self, result):
        report = {
            "system": "Fire Resilience Digital Twin (FRDT)",
            "layers": {
                "physical": "Building, fire, occupants",
                "monitoring": "Hazard detection and occupant tracking",
                "smart_platform": {
                    "fire_prediction": "Hazard map forecast",
                    "resilience_calculation": "FED accumulation",
                    "stage1_individual_route_optimization": "Per-occupant hazard-weighted route selection",
                    "stage2_community_balancing": "Congestion balancing",
                    "evacuation_simulation": "Time-step simulation update",
                },
                "feedback": "Real-time route communication",
            },
            "data_flow_pipeline": [
                "fire state",
                "hazard prediction",
                "FED computation",
                "route optimization",
                "route assignment",
                "simulation update",
            ],
            "metrics": result,
        }
        with open(os.path.join(self.output_dir, "frdt_digital_twin_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        self._draw_architecture(axes[0])
        h = result["history"]
        axes[1].plot(h["frame"], h["active"], label="Active", color="#1d3557")
        axes[1].plot(h["frame"], h["exited"], label="Exited", color="#2a9d8f")
        axes[1].plot(h["frame"], h["incapacitated"], label="Incapacitated", color="#e76f51")
        axes[1].plot(h["frame"], h["avg_hazard"], label="Avg hazard", color="#f4a261", alpha=0.8)
        axes[1].set_title("FRDT Evacuation Dynamics")
        axes[1].set_xlabel("Frame")
        axes[1].set_ylabel("Count / Intensity")
        axes[1].legend(loc="best", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "frdt_digital_twin_summary.jpg"), dpi=150, bbox_inches="tight")
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--agent_count", type=int, default=500)
    parser.add_argument("--frames", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    frdt = FRDTSystem(args.graph_path, args.output_dir, seed=args.seed)
    result = frdt.simulate(agent_count=args.agent_count, frames=args.frames, rebalance_every=20)
    frdt.export(result)
    print("FRDT result:", result["td_total"], result["incapacitated"])


if __name__ == "__main__":
    main()
