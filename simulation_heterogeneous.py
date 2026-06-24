import argparse
import json
import os
import random
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class HeterogeneousEvacuationSim:
    def __init__(self, graph_path, image_path, output_dir="output", seed=42):
        self.graph_path = graph_path
        self.image_path = image_path
        self.output_dir = output_dir
        self.rng = random.Random(seed)

        self.G = nx.Graph()
        self.pos = {}
        self.exits = []
        self.non_exit_nodes = []
        self.agents = []
        self.history = {"frame": [], "exited": [], "active": []}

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
        self.exits = explicit_exits if explicit_exits else [n for n, deg in self.G.degree() if deg == 1]
        self.non_exit_nodes = [n for n in self.G.nodes() if n not in self.exits]

    def spawn_agents(self, count=500):
        if not self.non_exit_nodes:
            return

        candidates = self.non_exit_nodes[:]
        spawn_locs = []
        full_cycles = count // len(candidates)
        remainder = count % len(candidates)

        for _ in range(full_cycles):
            tmp = candidates[:]
            self.rng.shuffle(tmp)
            spawn_locs.extend(tmp)

        if remainder > 0:
            tmp = candidates[:]
            self.rng.shuffle(tmp)
            spawn_locs.extend(tmp[:remainder])

        speed_profiles = [
            ("slow", 0.7),
            ("normal", 1.0),
            ("fast", 1.35),
        ]
        speed_probs = [0.25, 0.55, 0.20]

        behavior_profiles = [
            "optimal_route_follower",
            "nearest_exit_follower",
            "crowd_follower",
            "delayed_responder",
        ]
        behavior_probs = [0.40, 0.25, 0.20, 0.15]

        for i, start in enumerate(spawn_locs):
            speed_idx = np.random.choice(len(speed_profiles), p=speed_probs)
            behavior_idx = np.random.choice(len(behavior_profiles), p=behavior_probs)
            speed_label, speed_multiplier = speed_profiles[int(speed_idx)]
            behavior = behavior_profiles[int(behavior_idx)]

            delay_frames = 0
            if behavior == "delayed_responder":
                delay_frames = self.rng.randint(8, 35)

            self.agents.append(
                {
                    "id": i,
                    "curr_node": start,
                    "start_node": start,
                    "state": "active",
                    "path": [],
                    "target_exit": None,
                    "speed_label": speed_label,
                    "speed_multiplier": speed_multiplier,
                    "behavior_type": behavior,
                    "delay_frames": delay_frames,
                    "move_budget": 0.0,
                    "exit_frame": None,
                }
            )

    def _nearest_exit(self, node):
        best_exit = None
        best_dist = float("inf")
        for e in self.exits:
            try:
                dist = nx.shortest_path_length(self.G, node, e, weight="weight")
            except nx.NetworkXNoPath:
                continue
            if dist < best_dist:
                best_dist = dist
                best_exit = e
        return best_exit

    def _balanced_assignment(self, alpha=6.0):
        loads = {e: 0 for e in self.exits}
        for a in self.agents:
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

    def _shortest_path(self, src, dst):
        if src is None or dst is None:
            return []
        try:
            return nx.shortest_path(self.G, src, dst, weight="weight")
        except nx.NetworkXNoPath:
            return []

    def _choose_behavior_target(self, agent, active_exit_loads):
        behavior = agent["behavior_type"]
        curr = agent["curr_node"]

        if behavior == "nearest_exit_follower":
            return self._nearest_exit(curr)
        if behavior == "crowd_follower":
            if not active_exit_loads:
                return agent["target_exit"]
            return max(active_exit_loads, key=active_exit_loads.get)
        # optimal_route_follower + delayed_responder use balanced assignment target
        return agent["target_exit"]

    def _recalculate_path(self, agent, active_exit_loads):
        target = self._choose_behavior_target(agent, active_exit_loads)
        path = self._shortest_path(agent["curr_node"], target)
        if path:
            agent["path"] = path
            if target is not None:
                agent["target_exit"] = target
        else:
            agent["path"] = []

    def run(self, frames=450, exit_capacity_per_frame=3):
        if not self.agents:
            return None

        self._balanced_assignment(alpha=6.0)

        td_total = None
        for frame in range(frames):
            active_agents = [a for a in self.agents if a["state"] == "active"]
            if not active_agents:
                td_total = frame
                break

            # Current crowd signal for crowd-followers.
            active_exit_loads = Counter(
                [a["target_exit"] for a in active_agents if a.get("target_exit") is not None]
            )

            # Exit throughput per frame creates congestion realism.
            exits_used = {e: 0 for e in self.exits}

            # Randomize order to avoid deterministic bias.
            self.rng.shuffle(active_agents)

            # Reserve incoming nodes per frame to reduce overlap.
            reserved_next_nodes = set()

            for a in active_agents:
                if a["behavior_type"] == "delayed_responder" and frame < a["delay_frames"]:
                    continue

                # Movement budget based on speed class.
                a["move_budget"] += a["speed_multiplier"]
                moves_this_frame = int(a["move_budget"])
                if moves_this_frame <= 0:
                    continue
                a["move_budget"] -= moves_this_frame

                for _ in range(moves_this_frame):
                    curr = a["curr_node"]
                    if curr in self.exits:
                        # Exit is capacity-limited.
                        if exits_used[curr] < exit_capacity_per_frame:
                            exits_used[curr] += 1
                            a["state"] = "exited"
                            a["exit_frame"] = frame
                        break

                    # Re-plan if no path, path stale, or crowd behavior updates.
                    path = a.get("path", [])
                    stale = (
                        not path
                        or path[0] != curr
                        or len(path) < 2
                        or a["behavior_type"] == "crowd_follower"
                    )
                    if stale:
                        self._recalculate_path(a, active_exit_loads)
                        path = a.get("path", [])

                    if not path or len(path) < 2:
                        # No viable path.
                        a["state"] = "stuck"
                        break

                    next_node = path[1]
                    if next_node in reserved_next_nodes:
                        # Congestion-induced wait.
                        break

                    reserved_next_nodes.add(next_node)
                    a["curr_node"] = next_node
                    a["path"] = path[1:]

                    if next_node in self.exits:
                        if exits_used[next_node] < exit_capacity_per_frame:
                            exits_used[next_node] += 1
                            a["state"] = "exited"
                            a["exit_frame"] = frame
                        break

            exited_count = sum(1 for a in self.agents if a["state"] == "exited")
            active_count = sum(1 for a in self.agents if a["state"] == "active")
            self.history["frame"].append(frame)
            self.history["exited"].append(exited_count)
            self.history["active"].append(active_count)

        if td_total is None:
            # Unfinished simulations penalized by remaining active occupants.
            remaining_active = sum(1 for a in self.agents if a["state"] == "active")
            td_total = frames + remaining_active

        return td_total

    def save_outputs(self, td_total):
        os.makedirs(self.output_dir, exist_ok=True)

        by_speed = Counter(a["speed_label"] for a in self.agents)
        by_behavior = Counter(a["behavior_type"] for a in self.agents)
        exited_by_behavior = Counter(
            a["behavior_type"] for a in self.agents if a["state"] == "exited"
        )
        exited_by_speed = Counter(a["speed_label"] for a in self.agents if a["state"] == "exited")

        report = {
            "feature": "Heterogeneous Occupant Behavior Model",
            "td_total": int(td_total),
            "total_agents": len(self.agents),
            "exited_agents": sum(1 for a in self.agents if a["state"] == "exited"),
            "stuck_agents": sum(1 for a in self.agents if a["state"] == "stuck"),
            "speed_distribution": dict(by_speed),
            "behavior_distribution": dict(by_behavior),
            "exited_by_behavior": dict(exited_by_behavior),
            "exited_by_speed": dict(exited_by_speed),
            "speed_categories": {"slow": 0.7, "normal": 1.0, "fast": 1.35},
            "behavior_types": [
                "optimal_route_follower",
                "nearest_exit_follower",
                "crowd_follower",
                "delayed_responder",
            ],
        }

        report_path = os.path.join(self.output_dir, "heterogeneous_behavior_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Heterogeneous Occupant Behavior Model", fontsize=14, fontweight="bold")

        # 1) Speed class distribution
        sp_labels = ["slow", "normal", "fast"]
        sp_vals = [by_speed.get(k, 0) for k in sp_labels]
        axes[0, 0].bar(sp_labels, sp_vals, color=["#e76f51", "#2a9d8f", "#264653"])
        axes[0, 0].set_title("Speed Category Distribution")
        axes[0, 0].set_ylabel("Agents")

        # 2) Behavior distribution
        bh_labels = [
            "optimal_route_follower",
            "nearest_exit_follower",
            "crowd_follower",
            "delayed_responder",
        ]
        bh_vals = [by_behavior.get(k, 0) for k in bh_labels]
        axes[0, 1].barh(bh_labels, bh_vals, color="#457b9d")
        axes[0, 1].set_title("Behavior Type Distribution")
        axes[0, 1].set_xlabel("Agents")

        # 3) Evacuation curve
        axes[1, 0].plot(self.history["frame"], self.history["exited"], label="Exited", color="#2a9d8f")
        axes[1, 0].plot(self.history["frame"], self.history["active"], label="Active", color="#e63946")
        axes[1, 0].set_title("Evacuation Progress")
        axes[1, 0].set_xlabel("Frame")
        axes[1, 0].set_ylabel("Agents")
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        # 4) Summary panel
        axes[1, 1].axis("off")
        exited = report["exited_agents"]
        total = report["total_agents"]
        stuck = report["stuck_agents"]
        txt = (
            f"Td,total: {td_total} frames\n"
            f"Total Agents: {total}\n"
            f"Exited: {exited}\n"
            f"Stuck: {stuck}\n\n"
            "Model:\n"
            "- Speed: slow / normal / fast\n"
            "- Behavior: optimal / nearest / crowd / delayed"
        )
        axes[1, 1].text(0.02, 0.95, txt, va="top", fontsize=11)

        jpg_path = os.path.join(self.output_dir, "heterogeneous_behavior_summary.jpg")
        plt.tight_layout()
        plt.savefig(jpg_path, dpi=150, bbox_inches="tight")
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--agent_count", type=int, default=500)
    parser.add_argument("--frames", type=int, default=450)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    sim = HeterogeneousEvacuationSim(
        graph_path=args.graph_path,
        image_path=args.image_path,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    sim.spawn_agents(count=args.agent_count)
    td_total = sim.run(frames=args.frames, exit_capacity_per_frame=3)
    sim.save_outputs(td_total=td_total)
    print(f"Heterogeneous simulation complete. Td,total={td_total}")


if __name__ == "__main__":
    main()

