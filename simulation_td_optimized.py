import argparse
import json
import os
import random
from copy import deepcopy

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class TdTotalOptimizer:
    def __init__(self, graph_path, image_path, output_dir="output"):
        self.graph_path = graph_path
        self.image_path = image_path
        self.output_dir = output_dir

        self.G = nx.Graph()
        self.pos = {}
        self.exits = []
        self.non_exit_nodes = []

        self.load_graph()

    def load_graph(self):
        with open(self.graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for n in data["nodes"]:
            nid = n["id"]
            y, x = n["y"], n["x"]
            self.G.add_node(nid, y=y, x=x, type=n.get("type"))
            self.pos[nid] = (x, y)

        for e in data["edges"]:
            self.G.add_edge(e["source"], e["target"], weight=float(e["weight"]))

        explicit_exits = [n for n, d in self.G.nodes(data=True) if d.get("type") == "exit"]
        if explicit_exits:
            self.exits = explicit_exits
        else:
            self.exits = [n for n, deg in self.G.degree() if deg == 1]

        self.non_exit_nodes = [n for n in self.G.nodes() if n not in self.exits]

    def spawn_agents(self, agent_count, rng):
        agents = []
        candidates = [n for n in self.non_exit_nodes]
        if not candidates:
            return agents

        spawn_locs = []
        full_cycles = agent_count // len(candidates)
        remainder = agent_count % len(candidates)

        for _ in range(full_cycles):
            c = candidates[:]
            rng.shuffle(c)
            spawn_locs.extend(c)

        if remainder > 0:
            c = candidates[:]
            rng.shuffle(c)
            spawn_locs.extend(c[:remainder])

        for i, start in enumerate(spawn_locs):
            agents.append(
                {
                    "id": i,
                    "start_node": start,
                    "curr_node": start,
                    "state": "active",
                    "target_exit": None,
                    "path": [],
                }
            )
        return agents

    def assign_exits_balanced(self, agents, alpha=5.0):
        """
        Basic balancing: nearest-exit distance + load penalty.
        """
        loads = {e: 0 for e in self.exits}

        for a in agents:
            start = a["start_node"]
            best_exit = None
            best_cost = float("inf")

            for e in self.exits:
                try:
                    dist = nx.shortest_path_length(self.G, start, e, weight="weight")
                except nx.NetworkXNoPath:
                    continue
                cost = dist + alpha * loads[e]
                if cost < best_cost:
                    best_cost = cost
                    best_exit = e

            a["target_exit"] = best_exit
            if best_exit is not None:
                loads[best_exit] += 1

        return loads

    def apply_redistribution_strategy(self, agents, base_loads, move_percent):
        """
        Move a percentage of occupants from most congested exit to other exits.
        """
        strategy_agents = deepcopy(agents)
        loads = {k: int(v) for k, v in base_loads.items()}

        if not loads:
            return strategy_agents, loads

        most_congested_exit = max(loads, key=loads.get)
        total_on_exit = loads[most_congested_exit]
        move_count = int(round(total_on_exit * move_percent))

        if move_count <= 0:
            return strategy_agents, loads

        candidates = [a for a in strategy_agents if a["target_exit"] == most_congested_exit]
        moved = 0

        for a in candidates:
            if moved >= move_count:
                break

            alternatives = [e for e in self.exits if e != most_congested_exit]
            alternatives = sorted(alternatives, key=lambda e: loads.get(e, 0))

            reassigned = False
            for alt in alternatives:
                try:
                    nx.shortest_path(self.G, a["start_node"], alt, weight="weight")
                except nx.NetworkXNoPath:
                    continue
                a["target_exit"] = alt
                loads[most_congested_exit] -= 1
                loads[alt] = loads.get(alt, 0) + 1
                moved += 1
                reassigned = True
                break

            if not reassigned:
                continue

        return strategy_agents, loads

    def calc_path(self, curr, target_exit):
        if target_exit is None or curr not in self.G or target_exit not in self.G:
            return []
        try:
            return nx.shortest_path(self.G, curr, target_exit, weight="weight")
        except nx.NetworkXNoPath:
            return []

    def run_strategy_simulation(
        self,
        agents,
        frames=400,
        exit_capacity_per_frame=3,
    ):
        """
        Discrete evacuation simulation:
        - 1 edge movement per frame
        - node contention (one incoming agent per node per frame)
        - finite exit throughput per frame (congestion bottleneck)
        """
        sim_agents = deepcopy(agents)
        td_total = None
        active_ids = set()

        # Precompute each agent's route to assigned exit.
        for a in sim_agents:
            path = self.calc_path(a["start_node"], a["target_exit"])
            if not path:
                a["state"] = "stuck"
                continue
            a["path"] = path
            a["path_idx"] = 0
            active_ids.add(a["id"])

        for frame in range(frames):
            if not active_ids:
                td_total = frame
                break

            by_id = {a["id"]: a for a in sim_agents}
            order = list(active_ids)
            random.shuffle(order)

            reserved_next_nodes = set()
            exit_used_this_frame = {e: 0 for e in self.exits}
            to_remove = []

            for aid in order:
                a = by_id[aid]
                if a["state"] != "active":
                    to_remove.append(aid)
                    continue

                path = a["path"]
                idx = a["path_idx"]
                curr = path[idx]

                # If at assigned exit, process limited exit throughput.
                if curr == a["target_exit"]:
                    if exit_used_this_frame[curr] < exit_capacity_per_frame:
                        exit_used_this_frame[curr] += 1
                        a["state"] = "exited"
                        to_remove.append(aid)
                    continue

                # Move one step if next node is not already reserved this frame.
                next_idx = idx + 1
                if next_idx >= len(path):
                    a["state"] = "stuck"
                    to_remove.append(aid)
                    continue

                next_node = path[next_idx]
                if next_node in reserved_next_nodes:
                    continue

                reserved_next_nodes.add(next_node)
                a["path_idx"] = next_idx
                a["curr_node"] = next_node

                # If reached exit after move, can exit this same frame if capacity remains.
                if next_node == a["target_exit"]:
                    if exit_used_this_frame[next_node] < exit_capacity_per_frame:
                        exit_used_this_frame[next_node] += 1
                        a["state"] = "exited"
                        to_remove.append(aid)

            for aid in to_remove:
                active_ids.discard(aid)

        if td_total is None:
            # Penalize unfinished evacuation so complete strategies win.
            td_total = frames + len(active_ids)

        exited = sum(1 for a in sim_agents if a["state"] == "exited")
        stuck = sum(1 for a in sim_agents if a["state"] == "stuck")

        return {
            "td_total": int(td_total),
            "exited": int(exited),
            "stuck": int(stuck),
            "agents_total": int(len(sim_agents)),
        }

    def optimize(self, agent_count=500, frames=400, seed=42):
        os.makedirs(self.output_dir, exist_ok=True)
        rng = random.Random(seed)

        agents = self.spawn_agents(agent_count=agent_count, rng=rng)

        base_loads = self.assign_exits_balanced(agents, alpha=5.0)

        strategies = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        results = []

        for move_percent in strategies:
            strategy_agents, loads = self.apply_redistribution_strategy(
                agents=agents,
                base_loads=base_loads,
                move_percent=move_percent,
            )
            sim_result = self.run_strategy_simulation(
                agents=strategy_agents,
                frames=frames,
                exit_capacity_per_frame=3,
            )
            sim_result["move_percent"] = move_percent
            sim_result["loads"] = loads
            results.append(sim_result)

        best = min(results, key=lambda r: r["td_total"])

        # New JPG output only (does not modify existing files).
        plt.figure(figsize=(10, 6))
        xs = [int(r["move_percent"] * 100) for r in results]
        ys = [r["td_total"] for r in results]
        plt.plot(xs, ys, marker="o")
        plt.xlabel("Redistribution from Most Congested Exit (%)")
        plt.ylabel("Td_total (frames)")
        plt.title("Community Evacuation Time Minimization")
        plt.grid(True, alpha=0.3)
        best_x = int(best["move_percent"] * 100)
        best_y = best["td_total"]
        plt.scatter([best_x], [best_y], color="red", zorder=3, label="Best Strategy")
        plt.legend()
        plot_path = os.path.join(self.output_dir, "td_total_strategy_comparison.jpg")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()

        return {
            "best_strategy": best,
            "strategies": results,
            "base_balanced_loads": base_loads,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--agent_count", type=int, default=500)
    parser.add_argument("--frames", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    opt = TdTotalOptimizer(
        graph_path=args.graph_path,
        image_path=args.image_path,
        output_dir=args.output_dir,
    )
    report = opt.optimize(
        agent_count=args.agent_count,
        frames=args.frames,
        seed=args.seed,
    )
    print("Best strategy:", report["best_strategy"])


if __name__ == "__main__":
    main()
