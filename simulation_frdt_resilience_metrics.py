import argparse
import json
import os
import random
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class ResilienceSimulation:
    """
    FRDT resilience-focused simulation:
    - Proper FED components: asphyxiants (CO), heat, smoke/visibility
    - Dynamic cumulative individual exposure
    - Route infeasible when projected FED >= 1.0
    - Individual + community resilience metrics
    """

    def __init__(self, graph_path, output_dir, seed=42):
        self.output_dir = output_dir
        self.rng = random.Random(seed)
        self.G = nx.Graph()
        self.pos = {}
        self.exits = []
        self.non_exits = []
        self.fire_origins = []

        # Fire field dynamics
        self.fire_vec = np.array([2.0, 0.5], dtype=np.float32)
        self.fire_radius_start = 35.0
        self.fire_growth = 0.04

        # Hazard scaling
        self.hazard_decay = 0.55
        self.hazard_cap = 0.70

        # FED model constants
        self.fed_threshold = 1.0
        self.k_co = 0.010
        self.k_heat = 0.006
        self.k_smoke_vis = 0.005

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
        c = self.non_exits[:]
        if not c:
            self.fire_origins = []
            return
        picks = self.rng.sample(c, min(2, len(c)))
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
        # Monitoring + fire prediction for CO, heat, smoke intensity.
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
            co = min(self.hazard_cap, co * self.hazard_decay)
            heat = min(self.hazard_cap, heat * self.hazard_decay)
            smoke = min(self.hazard_cap, smoke * self.hazard_decay)
            co_grid[n], heat_grid[n], smoke_grid[n] = co, heat, smoke
        return co_grid, heat_grid, smoke_grid

    def fed_increment(self, node, co_grid, heat_grid, smoke_grid):
        co = float(co_grid.get(node, 0.0))
        heat = float(heat_grid.get(node, 0.0))
        smoke = float(smoke_grid.get(node, 0.0))

        # Visibility impact represented by smoke concentration proxy.
        d_co = self.k_co * co
        d_heat = self.k_heat * max(0.0, heat - 0.1)
        d_smoke = self.k_smoke_vis * smoke
        return d_co, d_heat, d_smoke

    def projected_path_fed(self, start_fed, path, co_grid, heat_grid, smoke_grid):
        fed = float(start_fed)
        for n in path:
            d_co, d_heat, d_smoke = self.fed_increment(n, co_grid, heat_grid, smoke_grid)
            fed += d_co + d_heat + d_smoke
            if fed >= self.fed_threshold:
                return fed
        return fed

    def stage1_route_optimization(self, agents, co_grid, heat_grid, smoke_grid, exit_counts):
        # Individual safe route choice with FED constraint.
        for a in agents:
            if a["state"] != "active":
                continue
            n = a["curr_node"]
            best = None
            for ex in self.exits:
                p = self.path_cache.get(n, {}).get(ex, [])
                if not p:
                    continue
                proj_fed = self.projected_path_fed(a["fed_total"], p, co_grid, heat_grid, smoke_grid)
                if proj_fed >= self.fed_threshold:
                    # infeasible route
                    continue
                dist = self.dist_cache[n][ex]
                cong = float(exit_counts.get(ex, 0))
                score = (dist / 100.0) + 28.0 * (proj_fed ** 2) + 0.22 * cong
                if best is None or score < best["score"]:
                    best = {"exit": ex, "path": p, "score": score}
            if best:
                a["target_exit"] = best["exit"]
                a["path"] = best["path"]
                a["path_i"] = 0

    def stage2_community_balance(self, agents, co_grid, heat_grid, smoke_grid, pct=0.10):
        active = [a for a in agents if a["state"] == "active" and a.get("target_exit") is not None]
        if not active:
            return {"moved": 0, "most_congested_exit": None}
        counts = Counter(a["target_exit"] for a in active)
        heavy = max(counts, key=lambda e: counts[e])
        candidates = [a for a in active if a["target_exit"] == heavy]
        move_n = max(1, int(round(len(candidates) * pct))) if candidates else 0

        scored = []
        for a in candidates:
            n = a["curr_node"]
            cur_dist = self.dist_cache.get(n, {}).get(heavy, float("inf"))
            best_alt = None
            for ex in self.exits:
                if ex == heavy:
                    continue
                p = self.path_cache.get(n, {}).get(ex, [])
                if not p:
                    continue
                proj = self.projected_path_fed(a["fed_total"], p, co_grid, heat_grid, smoke_grid)
                if proj >= self.fed_threshold:
                    continue
                d = self.dist_cache[n][ex]
                benefit = cur_dist - d - 85.0 * (proj ** 2)
                if best_alt is None or benefit > best_alt["benefit"]:
                    best_alt = {"exit": ex, "benefit": benefit}
            if best_alt:
                scored.append((best_alt["benefit"], a["id"], best_alt["exit"]))

        scored.sort(reverse=True, key=lambda x: x[0])
        picked = {sid: ex for _, sid, ex in scored[:move_n]}
        moved = 0
        for a in agents:
            if a["id"] in picked and a["target_exit"] != picked[a["id"]]:
                a["target_exit"] = picked[a["id"]]
                a["path"] = self.path_cache[a["curr_node"]][a["target_exit"]]
                a["path_i"] = 0
                moved += 1
        return {"moved": moved, "most_congested_exit": heavy}

    def run(self, agent_count=500, frames=260, rebalance_every=20):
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
        stage2_log = []

        for frame in range(frames):
            active_agents = [a for a in agents if a["state"] == "active"]
            if not active_agents:
                break

            # fire state -> hazard prediction
            co_grid, heat_grid, smoke_grid = self.hazard_components_grid(frame)

            # monitoring counts
            exit_counts = Counter(a["target_exit"] for a in active_agents if a.get("target_exit") is not None)

            # stage-1 individual route optimization
            self.stage1_route_optimization(agents, co_grid, heat_grid, smoke_grid, exit_counts)

            # stage-2 community balancing
            if frame > 0 and frame % rebalance_every == 0:
                stage2_log.append(
                    {"frame": int(frame), **self.stage2_community_balance(agents, co_grid, heat_grid, smoke_grid, pct=0.10)}
                )

            self.rng.shuffle(active_agents)
            exits_used = {e: 0 for e in self.exits}
            node_incoming = {}
            node_capacity = 9

            for a in active_agents:
                # FED computation dynamic update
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
                    if self.projected_path_fed(a["fed_total"], p, co_grid, heat_grid, smoke_grid) >= self.fed_threshold:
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

            active = sum(1 for a in agents if a["state"] == "active")
            exited = sum(1 for a in agents if a["state"] == "exited")
            incap = sum(1 for a in agents if a["state"] == "incapacitated")

            live = [a for a in agents if a["state"] == "active"]
            history["frame"].append(frame)
            history["active"].append(active)
            history["exited"].append(exited)
            history["incapacitated"].append(incap)
            history["avg_co"].append(float(np.mean([co_grid.get(a["curr_node"], 0.0) for a in live])) if live else 0.0)
            history["avg_heat"].append(float(np.mean([heat_grid.get(a["curr_node"], 0.0) for a in live])) if live else 0.0)
            history["avg_smoke"].append(float(np.mean([smoke_grid.get(a["curr_node"], 0.0) for a in live])) if live else 0.0)

        # Individual-level resilience metrics
        individual = []
        for a in agents:
            disruption = (
                int(a["exit_frame"]) if a.get("exit_frame") is not None else
                int(a["incap_frame"]) if a.get("incap_frame") is not None else
                int(history["frame"][-1]) if history["frame"] else 0
            )
            health_damage = float(a["fed_total"])
            impact = float(0.7 * min(1.5, health_damage) + 0.3 * (disruption / max(1, (history["frame"][-1] if history["frame"] else 1))))
            individual.append(
                {
                    "id": int(a["id"]),
                    "state": a["state"],
                    "fed_total": float(a["fed_total"]),
                    "fed_co": float(a["fed_co"]),
                    "fed_heat": float(a["fed_heat"]),
                    "fed_smoke_visibility": float(a["fed_smoke"]),
                    "health_damage": health_damage,
                    "disruption_duration": disruption,
                    "impact": impact,
                }
            )

        # Community-level metrics
        td_total = int(history["frame"][-1]) if history["frame"] else 0
        aggregated_damage = float(sum(x["health_damage"] for x in individual))
        exit_usage = Counter(a.get("target_exit") for a in agents if a.get("target_exit") is not None)
        community = {
            "total_evacuation_time_td_total": td_total,
            "aggregated_damage": aggregated_damage,
            "mean_individual_damage": float(np.mean([x["health_damage"] for x in individual])) if individual else 0.0,
            "incapacitated": int(sum(1 for a in agents if a["state"] == "incapacitated")),
            "exited": int(sum(1 for a in agents if a["state"] == "exited")),
            "active": int(sum(1 for a in agents if a["state"] == "active")),
            "exit_usage": {e: int(exit_usage.get(e, 0)) for e in self.exits},
        }

        return {"history": history, "stage2_log": stage2_log, "individual_metrics": individual, "community_metrics": community}

    def export(self, result):
        os.makedirs(self.output_dir, exist_ok=True)
        report = {
            "system": "FRDT with scientifically grounded resilience metrics",
            "fed_model": {
                "threshold_infeasible": self.fed_threshold,
                "components": {
                    "asphyxiant_co": self.k_co,
                    "heat": self.k_heat,
                    "smoke_visibility": self.k_smoke_vis,
                },
                "rule": "Any projected route with FED >= 1 is infeasible",
            },
            "data_flow_pipeline": [
                "fire state",
                "hazard prediction",
                "FED computation",
                "route optimization",
                "route assignment",
                "simulation update",
            ],
            **result,
        }
        report_path = os.path.join(self.output_dir, "frdt_resilience_metrics_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        h = result["history"]
        cm = result["community_metrics"]
        ind = result["individual_metrics"]
        fed_vals = [x["fed_total"] for x in ind]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        axes[0, 0].plot(h["frame"], h["active"], label="Active", color="#1d3557")
        axes[0, 0].plot(h["frame"], h["exited"], label="Exited", color="#2a9d8f")
        axes[0, 0].plot(h["frame"], h["incapacitated"], label="Incapacitated", color="#e76f51")
        axes[0, 0].set_title("Evacuation Dynamics")
        axes[0, 0].set_xlabel("Frame")
        axes[0, 0].set_ylabel("Occupants")
        axes[0, 0].legend(loc="best", fontsize=8)

        axes[0, 1].plot(h["frame"], h["avg_co"], label="CO", color="#264653")
        axes[0, 1].plot(h["frame"], h["avg_heat"], label="Heat", color="#e76f51")
        axes[0, 1].plot(h["frame"], h["avg_smoke"], label="Smoke/Visibility", color="#f4a261")
        axes[0, 1].set_title("Hazard Zone Evolution")
        axes[0, 1].set_xlabel("Frame")
        axes[0, 1].set_ylabel("Normalized Intensity")
        axes[0, 1].legend(loc="best", fontsize=8)

        axes[1, 0].hist(fed_vals, bins=20, color="#457b9d", alpha=0.9)
        axes[1, 0].axvline(1.0, color="red", linestyle="--", linewidth=1.2, label="FED=1 threshold")
        axes[1, 0].set_title("Individual Cumulative FED Distribution")
        axes[1, 0].set_xlabel("FED")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].legend(loc="best", fontsize=8)

        bars = ["Td,total", "AggDamage", "Incapacitated"]
        vals = [cm["total_evacuation_time_td_total"], cm["aggregated_damage"], cm["incapacitated"]]
        axes[1, 1].bar(bars, vals, color=["#1d3557", "#457b9d", "#e76f51"])
        axes[1, 1].set_title("Community Resilience Metrics")
        axes[1, 1].set_ylabel("Value")

        plt.tight_layout()
        jpg_path = os.path.join(self.output_dir, "frdt_resilience_metrics_summary.jpg")
        plt.savefig(jpg_path, dpi=150, bbox_inches="tight")
        plt.close()
        return report_path, jpg_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--agent_count", type=int, default=500)
    parser.add_argument("--frames", type=int, default=260)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    sim = ResilienceSimulation(args.graph_path, args.output_dir, seed=args.seed)
    result = sim.run(agent_count=args.agent_count, frames=args.frames, rebalance_every=20)
    report_path, jpg_path = sim.export(result)
    print("Resilience metrics output:", report_path, jpg_path)


if __name__ == "__main__":
    main()
