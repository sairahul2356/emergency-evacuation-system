import argparse
import json
import os
import random
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class PredictiveHorizonSimulation:
    """
    Real-time predictive horizon control loop:
    1) Fire state update
    2) Hazard prediction over next horizon
    3) Two-stage route optimization (individual + community balancing)
    4) Route assignment
    5) Simulation update over horizon window
    Repeat until evacuation completes or max frames reached.
    """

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

        self.fed_threshold = 1.0
        self.k_co = 0.010
        self.k_heat = 0.006
        self.k_smoke = 0.005
        self.hazard_decay = 0.55
        self.hazard_cap = 0.70

        self._load_graph(graph_path)
        self._precompute_paths()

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

    def _precompute_paths(self):
        self.path_cache = {n: {} for n in self.G.nodes()}
        self.dist_cache = {n: {} for n in self.G.nodes()}
        for ex in self.exits:
            paths = nx.single_source_dijkstra_path(self.G, ex, weight="weight")
            dists = nx.single_source_dijkstra_path_length(self.G, ex, weight="weight")
            for n in self.G.nodes():
                if n in paths:
                    self.path_cache[n][ex] = list(reversed(paths[n]))
                    self.dist_cache[n][ex] = float(dists[n])

    def spawn_fire(self):
        candidates = self.non_exits[:]
        if not candidates:
            self.fire_origins = []
            return
        picks = self.rng.sample(candidates, min(2, len(candidates)))
        self.fire_origins = [self.pos[p] for p in picks]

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

        agents = []
        for i, n in enumerate(nodes):
            agents.append(
                {
                    "id": i,
                    "start_node": n,
                    "curr_node": n,
                    "target_exit": None,
                    "path": [],
                    "path_i": 0,
                    "state": "active",
                    "fed_total": 0.0,
                    "fed_co": 0.0,
                    "fed_heat": 0.0,
                    "fed_smoke": 0.0,
                    "exit_frame": None,
                    "incap_frame": None,
                }
            )
        return agents

    def _fire_field(self, frame):
        radius = self.fire_radius_start + self.fire_growth * frame
        origins = np.array(self.fire_origins, dtype=np.float32) + self.fire_vec * frame
        return radius, origins

    def hazard_components_grid(self, frame):
        co_grid, heat_grid, smoke_grid = {}, {}, {}
        if not self.fire_origins:
            for n in self.G.nodes():
                co_grid[n] = 0.0
                heat_grid[n] = 0.0
                smoke_grid[n] = 0.0
            return co_grid, heat_grid, smoke_grid

        radius, origins = self._fire_field(frame)
        for n in self.G.nodes():
            p = np.array(self.pos[n], dtype=np.float32)
            d = float(np.min(np.linalg.norm(origins - p, axis=1)))
            if d <= radius:
                co = heat = smoke = 1.0
            else:
                decay = float(np.exp(-max(0.0, d - radius) / 220.0))
                co = min(1.0, 0.9 * decay)
                heat = min(1.0, 1.0 * decay)
                smoke = min(1.0, 0.95 * decay)
            co_grid[n] = min(self.hazard_cap, co * self.hazard_decay)
            heat_grid[n] = min(self.hazard_cap, heat * self.hazard_decay)
            smoke_grid[n] = min(self.hazard_cap, smoke * self.hazard_decay)
        return co_grid, heat_grid, smoke_grid

    def predict_hazard_window(self, frame, horizon_frames):
        # Predict hazard for next horizon and average it for route planning.
        co_acc = {n: 0.0 for n in self.G.nodes()}
        heat_acc = {n: 0.0 for n in self.G.nodes()}
        smoke_acc = {n: 0.0 for n in self.G.nodes()}
        steps = max(1, horizon_frames)
        for k in range(steps):
            co, heat, smoke = self.hazard_components_grid(frame + k)
            for n in self.G.nodes():
                co_acc[n] += co[n]
                heat_acc[n] += heat[n]
                smoke_acc[n] += smoke[n]
        co_pred = {n: co_acc[n] / steps for n in self.G.nodes()}
        heat_pred = {n: heat_acc[n] / steps for n in self.G.nodes()}
        smoke_pred = {n: smoke_acc[n] / steps for n in self.G.nodes()}
        return co_pred, heat_pred, smoke_pred

    def fed_increment(self, node, co_grid, heat_grid, smoke_grid):
        co = float(co_grid.get(node, 0.0))
        heat = float(heat_grid.get(node, 0.0))
        smoke = float(smoke_grid.get(node, 0.0))
        d_co = self.k_co * co
        d_heat = self.k_heat * max(0.0, heat - 0.1)
        d_smoke = self.k_smoke * smoke
        return d_co, d_heat, d_smoke

    def projected_path_fed(self, start_fed, path, co_grid, heat_grid, smoke_grid):
        fed = float(start_fed)
        for n in path:
            d_co, d_heat, d_smoke = self.fed_increment(n, co_grid, heat_grid, smoke_grid)
            fed += d_co + d_heat + d_smoke
            if fed >= self.fed_threshold:
                return fed
        return fed

    def stage1_assign(self, agents, co_pred, heat_pred, smoke_pred, exit_counts):
        for a in agents:
            if a["state"] != "active":
                continue
            node = a["curr_node"]
            best = None
            for ex in self.exits:
                path = self.path_cache.get(node, {}).get(ex, [])
                if not path:
                    continue
                proj_fed = self.projected_path_fed(a["fed_total"], path, co_pred, heat_pred, smoke_pred)
                if proj_fed >= self.fed_threshold:
                    continue
                dist = self.dist_cache[node][ex]
                cong = float(exit_counts.get(ex, 0))
                score = (dist / 100.0) + 28.0 * (proj_fed ** 2) + 0.22 * cong
                if best is None or score < best["score"]:
                    best = {"exit": ex, "path": path, "score": score}
            if best:
                a["target_exit"] = best["exit"]
                a["path"] = best["path"]
                a["path_i"] = 0

    def stage2_rebalance(self, agents, co_pred, heat_pred, smoke_pred, pct=0.10):
        active = [a for a in agents if a["state"] == "active" and a.get("target_exit") is not None]
        if not active:
            return {"most_congested_exit": None, "moved": 0}
        counts = Counter(a["target_exit"] for a in active)
        heavy = max(counts, key=lambda e: counts[e])
        heavy_agents = [a for a in active if a["target_exit"] == heavy]
        move_n = max(1, int(round(len(heavy_agents) * pct))) if heavy_agents else 0

        candidates = []
        for a in heavy_agents:
            node = a["curr_node"]
            cur_d = self.dist_cache.get(node, {}).get(heavy, float("inf"))
            best_alt = None
            for ex in self.exits:
                if ex == heavy:
                    continue
                path = self.path_cache.get(node, {}).get(ex, [])
                if not path:
                    continue
                proj_fed = self.projected_path_fed(a["fed_total"], path, co_pred, heat_pred, smoke_pred)
                if proj_fed >= self.fed_threshold:
                    continue
                d = self.dist_cache[node][ex]
                gain = cur_d - d - 85.0 * (proj_fed ** 2)
                if best_alt is None or gain > best_alt["gain"]:
                    best_alt = {"exit": ex, "gain": gain}
            if best_alt:
                candidates.append((best_alt["gain"], a["id"], best_alt["exit"]))

        candidates.sort(reverse=True, key=lambda x: x[0])
        selected = {aid: ex for _, aid, ex in candidates[:move_n]}
        moved = 0
        for a in agents:
            if a["id"] in selected and a["target_exit"] != selected[a["id"]]:
                a["target_exit"] = selected[a["id"]]
                a["path"] = self.path_cache[a["curr_node"]][a["target_exit"]]
                a["path_i"] = 0
                moved += 1
        return {"most_congested_exit": heavy, "moved": moved}

    def _step_frame(self, agents, frame):
        co_grid, heat_grid, smoke_grid = self.hazard_components_grid(frame)
        active_agents = [a for a in agents if a["state"] == "active"]
        self.rng.shuffle(active_agents)
        exits_used = {e: 0 for e in self.exits}
        node_incoming = {}
        node_capacity = 9

        for a in active_agents:
            d_co, d_heat, d_smoke = self.fed_increment(a["curr_node"], co_grid, heat_grid, smoke_grid)
            a["fed_co"] += d_co
            a["fed_heat"] += d_heat
            a["fed_smoke"] += d_smoke
            a["fed_total"] = a["fed_co"] + a["fed_heat"] + a["fed_smoke"]
            if a["fed_total"] >= self.fed_threshold:
                a["state"] = "incapacitated"
                a["incap_frame"] = frame
                continue

            if a.get("target_exit") is None:
                continue
            if not a["path"]:
                p = self.path_cache.get(a["curr_node"], {}).get(a["target_exit"], [])
                if not p:
                    continue
                a["path"] = p
                a["path_i"] = 0

            if a["path_i"] + 1 >= len(a["path"]):
                nxt = a["curr_node"]
            else:
                nxt = a["path"][a["path_i"] + 1]

            if node_incoming.get(nxt, 0) >= node_capacity:
                continue
            node_incoming[nxt] = node_incoming.get(nxt, 0) + 1
            a["curr_node"] = nxt
            a["path_i"] = min(a["path_i"] + 1, max(0, len(a["path"]) - 1))

            d_co, d_heat, d_smoke = self.fed_increment(a["curr_node"], co_grid, heat_grid, smoke_grid)
            a["fed_co"] += d_co
            a["fed_heat"] += d_heat
            a["fed_smoke"] += d_smoke
            a["fed_total"] = a["fed_co"] + a["fed_heat"] + a["fed_smoke"]
            if a["fed_total"] >= self.fed_threshold:
                a["state"] = "incapacitated"
                a["incap_frame"] = frame
                continue

            if a["curr_node"] in self.exits and exits_used[a["curr_node"]] < 10:
                exits_used[a["curr_node"]] += 1
                a["state"] = "exited"
                a["exit_frame"] = frame

        return co_grid, heat_grid, smoke_grid

    def run(self, agent_count=500, max_frames=300, horizon_frames=30):
        self.spawn_fire()
        agents = self.spawn_agents(agent_count)

        history = {
            "frame": [],
            "active": [],
            "exited": [],
            "incapacitated": [],
            "avg_co": [],
            "avg_heat": [],
            "avg_smoke": [],
        }
        horizon_log = []

        frame = 0
        while frame < max_frames:
            active_agents = [a for a in agents if a["state"] == "active"]
            if not active_agents:
                break

            co_pred, heat_pred, smoke_pred = self.predict_hazard_window(frame, horizon_frames)
            exit_counts = Counter(a["target_exit"] for a in active_agents if a.get("target_exit") is not None)
            self.stage1_assign(agents, co_pred, heat_pred, smoke_pred, exit_counts)
            stage2 = self.stage2_rebalance(agents, co_pred, heat_pred, smoke_pred, pct=0.10)

            cycle_start = frame
            cycle_end = min(max_frames, frame + horizon_frames)
            for f in range(cycle_start, cycle_end):
                co_grid, heat_grid, smoke_grid = self._step_frame(agents, f)
                active = sum(1 for a in agents if a["state"] == "active")
                exited = sum(1 for a in agents if a["state"] == "exited")
                incap = sum(1 for a in agents if a["state"] == "incapacitated")
                live = [a for a in agents if a["state"] == "active"]
                history["frame"].append(f)
                history["active"].append(active)
                history["exited"].append(exited)
                history["incapacitated"].append(incap)
                history["avg_co"].append(float(np.mean([co_grid.get(a["curr_node"], 0.0) for a in live])) if live else 0.0)
                history["avg_heat"].append(float(np.mean([heat_grid.get(a["curr_node"], 0.0) for a in live])) if live else 0.0)
                history["avg_smoke"].append(float(np.mean([smoke_grid.get(a["curr_node"], 0.0) for a in live])) if live else 0.0)
                if active == 0:
                    break

            horizon_log.append(
                {
                    "cycle_start_frame": int(cycle_start),
                    "prediction_horizon_frames": int(horizon_frames),
                    "stage2_most_congested_exit": stage2["most_congested_exit"],
                    "stage2_redistributed_occupants": int(stage2["moved"]),
                    "active_after_cycle": int(sum(1 for a in agents if a["state"] == "active")),
                    "exited_after_cycle": int(sum(1 for a in agents if a["state"] == "exited")),
                    "incapacitated_after_cycle": int(sum(1 for a in agents if a["state"] == "incapacitated")),
                }
            )

            frame += horizon_frames

        td_total = int(history["frame"][-1]) if history["frame"] else 0
        exit_usage = Counter(a.get("target_exit") for a in agents if a.get("target_exit") is not None)
        result = {
            "history": history,
            "predictive_horizon_log": horizon_log,
            "community_metrics": {
                "total_evacuation_time_td_total": td_total,
                "exited": int(sum(1 for a in agents if a["state"] == "exited")),
                "incapacitated": int(sum(1 for a in agents if a["state"] == "incapacitated")),
                "active": int(sum(1 for a in agents if a["state"] == "active")),
                "exit_usage": {e: int(exit_usage.get(e, 0)) for e in self.exits},
            },
        }
        return result

    def export(self, result):
        os.makedirs(self.output_dir, exist_ok=True)
        report = {
            "system": "FRDT real-time predictive horizon control loop",
            "pipeline": [
                "fire state update",
                "hazard prediction over next horizon",
                "stage-1 individual route optimization",
                "stage-2 community balancing",
                "route assignment",
                "simulation update for horizon window",
            ],
            "result": result,
        }
        report_path = os.path.join(self.output_dir, "predictive_horizon_control_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        hist = result["history"]
        ph = result["predictive_horizon_log"]
        cm = result["community_metrics"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        axes[0, 0].plot(hist["frame"], hist["active"], label="Active", color="#1d3557")
        axes[0, 0].plot(hist["frame"], hist["exited"], label="Exited", color="#2a9d8f")
        axes[0, 0].plot(hist["frame"], hist["incapacitated"], label="Incapacitated", color="#e76f51")
        axes[0, 0].set_title("Evacuation Dynamics")
        axes[0, 0].set_xlabel("Frame")
        axes[0, 0].set_ylabel("Occupants")
        axes[0, 0].legend(loc="best", fontsize=8)

        axes[0, 1].plot(hist["frame"], hist["avg_co"], label="CO", color="#264653")
        axes[0, 1].plot(hist["frame"], hist["avg_heat"], label="Heat", color="#e76f51")
        axes[0, 1].plot(hist["frame"], hist["avg_smoke"], label="Smoke", color="#f4a261")
        axes[0, 1].set_title("Predicted/Observed Hazard Evolution")
        axes[0, 1].set_xlabel("Frame")
        axes[0, 1].set_ylabel("Normalized Intensity")
        axes[0, 1].legend(loc="best", fontsize=8)

        cycles = list(range(1, len(ph) + 1))
        redistributed = [x["stage2_redistributed_occupants"] for x in ph]
        axes[1, 0].bar(cycles, redistributed, color="#457b9d")
        axes[1, 0].set_title("Stage-2 Redistribution per Horizon Cycle")
        axes[1, 0].set_xlabel("Cycle")
        axes[1, 0].set_ylabel("Occupants Reassigned")

        bars = ["Td,total", "Exited", "Incapacitated"]
        vals = [cm["total_evacuation_time_td_total"], cm["exited"], cm["incapacitated"]]
        axes[1, 1].bar(bars, vals, color=["#1d3557", "#2a9d8f", "#e76f51"])
        axes[1, 1].set_title("Final Community Metrics")
        axes[1, 1].set_ylabel("Value")

        plt.tight_layout()
        jpg_path = os.path.join(self.output_dir, "predictive_horizon_control_summary.jpg")
        plt.savefig(jpg_path, dpi=150, bbox_inches="tight")
        plt.close()
        return report_path, jpg_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--agent_count", type=int, default=500)
    parser.add_argument("--max_frames", type=int, default=300)
    parser.add_argument("--horizon_frames", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    sim = PredictiveHorizonSimulation(args.graph_path, args.output_dir, seed=args.seed)
    result = sim.run(
        agent_count=args.agent_count,
        max_frames=args.max_frames,
        horizon_frames=args.horizon_frames,
    )
    report_path, jpg_path = sim.export(result)
    print("Predictive horizon output:", report_path, jpg_path)


if __name__ == "__main__":
    main()
