import argparse
import json
import os
import random
import shutil
from collections import Counter
from copy import deepcopy

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class TwoStageResilienceOptimizer:
    """
    Stage 1: Individual optimization (FED + distance)
    Stage 2: Community optimization (Td,total reduction with small safe reassignments)
    """

    def __init__(self, graph_path, image_path, output_dir="output", seed=42):
        self.graph_path = graph_path
        self.image_path = image_path
        self.output_dir = output_dir
        self.rng = random.Random(seed)

        self.G = nx.Graph()
        self.pos = {}
        self.exits = []
        self.non_exit_nodes = []

        # Hazard/FED model (kept simple)
        self.k_co = 0.006
        self.k_heat = 0.005
        self.k_smoke = 0.005
        self.fed_threshold = 1.2
        self.fire_vector = np.array([2.0, 0.5], dtype=np.float32)
        self.fire_radius_start = 35.0
        self.fire_growth = 0.04
        self.hazard_decay = 0.55
        self.hazard_cap = 0.60
        self.exit_safe_radius = 220.0
        self.exit_vent_factor = 0.35
        self.corridor_vent_factor = 0.35
        self.fire_origins = []

        self._load_graph()

    def _load_graph(self):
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

    def _spawn_fire(self):
        candidates = self.non_exit_nodes[:]
        if not candidates:
            self.fire_origins = []
            return
        picks = self.rng.sample(candidates, min(2, len(candidates)))
        self.fire_origins = [self.pos[p] for p in picks]

    def _spawn_agents(self, count):
        candidates = self.non_exit_nodes[:]
        if not candidates:
            return []

        spawn = []
        full = count // len(candidates)
        rem = count % len(candidates)

        for _ in range(full):
            c = candidates[:]
            self.rng.shuffle(c)
            spawn.extend(c)
        if rem > 0:
            c = candidates[:]
            self.rng.shuffle(c)
            spawn.extend(c[:rem])

        agents = []
        for i, n in enumerate(spawn):
            agents.append(
                {
                    "id": i,
                    "start_node": n,
                    "curr_node": n,
                    "target_exit": None,
                    "path": [],
                    "state": "active",
                    "fed": 0.0,
                    "exit_frame": None,
                    "incap_frame": None,
                }
            )
        return agents

    def _assignment_snapshot(self, agents):
        """
        Freeze only assignment decisions so each strategy can start from a clean state.
        """
        snap = []
        for a in agents:
            snap.append(
                {
                    "id": a["id"],
                    "start_node": a["start_node"],
                    "target_exit": a.get("target_exit"),
                }
            )
        return snap

    def _build_agents_from_assignment(self, assignment):
        """
        Full reset for an independent rerun:
        positions, FED, path, state, counters.
        """
        agents = []
        for a in assignment:
            agents.append(
                {
                    "id": a["id"],
                    "start_node": a["start_node"],
                    "curr_node": a["start_node"],
                    "target_exit": a.get("target_exit"),
                    "path": [],
                    "state": "active",
                    "fed": 0.0,
                    "exit_frame": None,
                    "incap_frame": None,
                }
            )
        return agents

    def _fire_radius(self, frame):
        return self.fire_radius_start + self.fire_growth * frame

    def _is_corridor(self, node):
        return node not in self.exits and self.G.degree(node) <= 3

    def _hazard_components(self, node, frame):
        if not self.fire_origins:
            return 0.0, 0.0, 0.0

        radius = self._fire_radius(frame)
        offset = self.fire_vector * frame
        p = np.array(self.pos[node], dtype=np.float32)
        origins = np.array(self.fire_origins, dtype=np.float32) + offset
        d = np.min(np.linalg.norm(origins - p, axis=1))

        if d <= radius:
            co = heat = smoke = 1.0
        else:
            decay = np.exp(-max(0.0, d - radius) / 220.0)
            co = min(1.0, 0.9 * decay)
            heat = min(1.0, 1.0 * decay)
            smoke = min(1.0, 0.95 * decay)

        co *= self.hazard_decay
        heat *= self.hazard_decay
        smoke *= self.hazard_decay

        if self._is_corridor(node):
            co *= self.corridor_vent_factor
            heat *= self.corridor_vent_factor
            smoke *= self.corridor_vent_factor

        p = np.array(self.pos[node], dtype=np.float32)
        for e in self.exits:
            ep = np.array(self.pos[e], dtype=np.float32)
            if float(np.linalg.norm(p - ep)) <= self.exit_safe_radius:
                co *= self.exit_vent_factor
                heat *= self.exit_vent_factor
                smoke *= self.exit_vent_factor
                break

        co = min(co, self.hazard_cap)
        heat = min(heat, self.hazard_cap)
        smoke = min(smoke, self.hazard_cap)
        return float(co), float(heat), float(smoke)

    def _fed_inc(self, node, frame):
        co, heat, smoke = self._hazard_components(node, frame)
        return self.k_co * co + self.k_heat * heat + self.k_smoke * smoke

    def _path_projected_fed(self, start_fed, path, frame):
        fed = float(start_fed)
        for n in path:
            fed += self._fed_inc(n, frame)
            if fed >= self.fed_threshold:
                return fed
        return fed

    def _shortest_path(self, src, dst):
        if src is None or dst is None:
            return []
        try:
            return nx.shortest_path(self.G, src, dst, weight="weight")
        except nx.NetworkXNoPath:
            return []

    def _path_distance(self, path):
        if not path or len(path) < 2:
            return float("inf")
        d = 0.0
        for i in range(len(path) - 1):
            d += float(self.G[path[i]][path[i + 1]].get("weight", 1.0))
        return d

    def _rank_safe_exits(self, start_node, start_fed=0.0, frame=0, load_penalty=None):
        ranked = []
        for e in self.exits:
            p = self._shortest_path(start_node, e)
            if not p:
                continue
            dist = self._path_distance(p)
            proj_fed = self._path_projected_fed(start_fed, p, frame)
            if proj_fed >= self.fed_threshold:
                continue
            penalty = 0.0 if load_penalty is None else float(load_penalty.get(e, 0))
            score = 32.0 * (proj_fed ** 2) + (dist / 100.0) + 0.5 * penalty
            ranked.append((score, e, p, dist, proj_fed))
        ranked.sort(key=lambda x: x[0])
        return ranked

    def stage1_individual_optimization(self, agents, frame=0):
        """
        Minimize combined personal score:
          score = a * projected_fed^2 + b * normalized_distance
        """
        loads = {e: 0 for e in self.exits}
        second_best_safe_exit = {}

        for ag in agents:
            best_exit = None
            best_path = []
            start = ag["start_node"]
            ranked = self._rank_safe_exits(start, start_fed=0.0, frame=frame, load_penalty=loads)
            if ranked:
                best_exit = ranked[0][1]
                best_path = ranked[0][2]
            if len(ranked) >= 2:
                second_best_safe_exit[ag["id"]] = ranked[1][1]
            elif len(ranked) == 1:
                second_best_safe_exit[ag["id"]] = ranked[0][1]
            else:
                second_best_safe_exit[ag["id"]] = None
            ag["target_exit"] = best_exit
            ag["path"] = best_path
            if best_exit is not None:
                loads[best_exit] += 1
        return loads, second_best_safe_exit

    def _run_sim(self, assignment, frames=450, exit_capacity=10):
        # Independent run: full simulation reset from assignment snapshot.
        sim_agents = self._build_agents_from_assignment(assignment)
        td_total = None
        history = {"frame": [], "active": [], "exited": [], "incapacitated": []}
        exit_queue_over_time = {e: [] for e in self.exits}
        exit_peak_occupancy = {e: 0 for e in self.exits}
        cumulative_queue = {e: 0 for e in self.exits}

        for frame in range(frames):
            active = [a for a in sim_agents if a["state"] == "active"]
            if not active:
                td_total = frame
                break

            self.rng.shuffle(active)
            exits_used = {e: 0 for e in self.exits}
            node_incoming = {}
            node_capacity = 10 if len(active) / max(1, len(self.non_exit_nodes)) >= 0.08 else 6

            # Queue/occupancy snapshot before movement in this frame.
            curr_counts = Counter(
                a["curr_node"] for a in active if a["curr_node"] in self.exits
            )
            target_counts = Counter(
                a["target_exit"] for a in active if a.get("target_exit") is not None
            )
            for e in self.exits:
                q_len = int(target_counts.get(e, 0))
                occ = int(curr_counts.get(e, 0))
                exit_queue_over_time[e].append(q_len)
                cumulative_queue[e] += q_len
                if occ > exit_peak_occupancy[e]:
                    exit_peak_occupancy[e] = occ

            for a in active:
                curr = a["curr_node"]
                a["fed"] += self._fed_inc(curr, frame)
                if a["fed"] >= self.fed_threshold:
                    a["state"] = "incapacitated"
                    a["incap_frame"] = frame
                    continue

                # Re-evaluate path under current FED.
                if not a["path"] or a["path"][0] != curr or len(a["path"]) < 2:
                    p = self._shortest_path(curr, a["target_exit"])
                    if not p or self._path_projected_fed(a["fed"], p, frame) >= self.fed_threshold:
                        a["path"] = []
                        continue
                    a["path"] = p

                # Move one step (throughput + node congestion aware).
                nxt = a["path"][1]
                if node_incoming.get(nxt, 0) >= node_capacity:
                    continue
                node_incoming[nxt] = node_incoming.get(nxt, 0) + 1
                a["curr_node"] = nxt
                a["path"] = a["path"][1:]

                # Exposure at entered cell.
                a["fed"] += self._fed_inc(a["curr_node"], frame)
                if a["fed"] >= self.fed_threshold:
                    a["state"] = "incapacitated"
                    a["incap_frame"] = frame
                    continue

                # Exit processing.
                if a["curr_node"] in self.exits:
                    e = a["curr_node"]
                    if exits_used[e] < exit_capacity:
                        exits_used[e] += 1
                        a["state"] = "exited"
                        a["exit_frame"] = frame

            history["frame"].append(frame)
            history["active"].append(sum(1 for a in sim_agents if a["state"] == "active"))
            history["exited"].append(sum(1 for a in sim_agents if a["state"] == "exited"))
            history["incapacitated"].append(sum(1 for a in sim_agents if a["state"] == "incapacitated"))

        if td_total is None:
            rem = sum(1 for a in sim_agents if a["state"] == "active")
            td_total = frames + rem

        # Congestion metrics.
        worst_exit = None
        worst_score = -1
        congestion = {}
        for e in self.exits:
            peak_q = max(exit_queue_over_time[e]) if exit_queue_over_time[e] else 0
            peak_occ = exit_peak_occupancy[e]
            cum_q = cumulative_queue[e]
            score = peak_q + peak_occ + (cum_q / max(1, len(history["frame"])))
            congestion[e] = {
                "peak_queue": int(peak_q),
                "peak_occupancy": int(peak_occ),
                "cumulative_queue": int(cum_q),
                "congestion_score": float(score),
            }
            if score > worst_score:
                worst_score = score
                worst_exit = e

        return {
            "td_total": int(td_total),
            "exited": int(sum(1 for a in sim_agents if a["state"] == "exited")),
            "incapacitated": int(sum(1 for a in sim_agents if a["state"] == "incapacitated")),
            "active": int(sum(1 for a in sim_agents if a["state"] == "active")),
            "congestion": congestion,
            "most_congested_exit": worst_exit,
            "exit_capacity_per_frame": int(exit_capacity),
            "history": history,
        }

    def _reassign_delayers(self, assignment, congested_exit, percent, second_best_safe_exit, frame=0):
        """
        Reassign top delay-contributing occupants from a congested exit to second-best safe exits.
        """
        new_assignment = deepcopy(assignment)
        heavy = congested_exit
        if heavy is None:
            return new_assignment, 0

        candidates = [a for a in new_assignment if a.get("target_exit") == heavy]
        # Delay contribution proxy: longest path distance to current exit.
        for a in candidates:
            p = self._shortest_path(a["start_node"], a["target_exit"])
            a["_delay_score"] = self._path_distance(p)
        candidates.sort(key=lambda x: x["_delay_score"], reverse=True)

        move_n = int(round(len(candidates) * percent))
        moved = 0
        for a in candidates[:move_n]:
            second_exit = second_best_safe_exit.get(a["id"])
            if second_exit is None or second_exit == a["target_exit"]:
                continue
            p = self._shortest_path(a["start_node"], second_exit)
            if not p:
                continue
            proj = self._path_projected_fed(0.0, p, frame)
            if proj >= self.fed_threshold:
                continue
            a["target_exit"] = second_exit
            moved += 1
        for a in new_assignment:
            a.pop("_delay_score", None)
        return new_assignment, moved

    def _exit_distribution(self, assignment):
        c = Counter(a["target_exit"] for a in assignment if a.get("target_exit") is not None)
        return {e: int(c.get(e, 0)) for e in self.exits}

    def _most_congested_exit_by_assignment(self, assignment):
        dist = self._exit_distribution(assignment)
        if not dist:
            return None, dist
        heavy = max(dist, key=lambda e: dist[e])
        return heavy, dist

    def optimize(self, agent_count=500, frames=450):
        os.makedirs(self.output_dir, exist_ok=True)
        self._spawn_fire()

        agents = self._spawn_agents(agent_count)
        stage1_loads, second_best_safe_exit = self.stage1_individual_optimization(agents, frame=0)
        baseline_assignment = self._assignment_snapshot(agents)
        baseline = self._run_sim(baseline_assignment, frames=frames, exit_capacity=10)
        baseline_distribution = self._exit_distribution(baseline_assignment)
        records = [
            {
                "name": "baseline_stage1",
                "iteration": 0,
                "redistribution_percent": 0.0,
                "moved_agents": 0,
                "exit_distribution": baseline_distribution,
                **baseline,
            }
        ]
        iteration_log = [
            {
                "iteration": 0,
                "phase": "baseline",
                "redistribution_percent": 0.0,
                "from_exit": None,
                "moved_agents": 0,
                "td_total": baseline["td_total"],
                "improvement_vs_prev_pct": 0.0,
                "exit_distribution": baseline_distribution,
            }
        ]

        best_assignment = deepcopy(baseline_assignment)
        best_result = baseline
        prev_td = baseline["td_total"]
        current_assignment = deepcopy(baseline_assignment)

        # Stage 2: iterative redistribution loop (max 5 iterations, stop on <1% improvement).
        pct_schedule = [0.05, 0.10, 0.15, 0.10, 0.05]
        for it in range(1, 6):
            pct = pct_schedule[it - 1]
            congested_exit, current_distribution = self._most_congested_exit_by_assignment(current_assignment)
            if congested_exit is None:
                break

            strategy_assignment, moved = self._reassign_delayers(
                current_assignment,
                congested_exit=congested_exit,
                percent=pct,
                second_best_safe_exit=second_best_safe_exit,
                frame=0,
            )
            if moved == 0:
                continue

            # Full independent rerun from clean state.
            result = self._run_sim(strategy_assignment, frames=frames, exit_capacity=10)
            new_distribution = self._exit_distribution(strategy_assignment)
            improvement = 0.0 if prev_td <= 0 else ((prev_td - result["td_total"]) / prev_td) * 100.0
            rec = {
                "name": f"iter_{it}_{int(pct*100)}pct",
                "iteration": it,
                "redistribution_percent": pct,
                "moved_agents": moved,
                "from_congested_exit": congested_exit,
                "exit_distribution": new_distribution,
                "improvement_vs_prev_pct": float(improvement),
                **result,
            }
            records.append(rec)
            iteration_log.append(
                {
                    "iteration": it,
                    "phase": "redistribution",
                    "redistribution_percent": pct,
                    "from_exit": congested_exit,
                    "moved_agents": moved,
                    "td_total": result["td_total"],
                    "improvement_vs_prev_pct": float(improvement),
                    "exit_distribution": new_distribution,
                }
            )

            # Select minimum Td,total strategy.
            if result["td_total"] < best_result["td_total"]:
                best_assignment = strategy_assignment
                best_result = result

            current_assignment = strategy_assignment
            prev_td = result["td_total"]

            # Stop when incremental improvement is below 1%.
            if improvement < 1.0:
                break

        final_distribution = self._exit_distribution(best_assignment)
        final_loads = Counter(a["target_exit"] for a in best_assignment if a.get("target_exit") is not None)

        report = {
            "feature": "Two-stage FED + Td,total optimization",
            "stage1_description": "Per-occupant route selection minimizing projected FED and distance.",
            "stage2_description": "Iterative reassignment (5-15%) from most congested exit to second-best safe exits.",
            "optimization_stop_rule": "Stop when Td,total improvement < 1% or after 5 iterations.",
            "fed_threshold": self.fed_threshold,
            "agent_count": agent_count,
            "frames_limit": frames,
            "exit_distribution_before_redistribution": baseline_distribution,
            "exit_distribution_after_redistribution": final_distribution,
            "stage1_exit_loads": {k: int(v) for k, v in stage1_loads.items()},
            "final_exit_loads": {k: int(v) for k, v in final_loads.items()},
            "selection_rule": "Minimize Td,total across baseline + iteration strategies.",
            "iteration_log": iteration_log,
            "records": records,
            "best_result": best_result,
        }

        report_path = os.path.join(self.output_dir, "two_stage_resilience_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # Summary JPG: Td,total comparison across baseline and redistribution iterations.
        names = [r["name"] for r in records]
        td = [r["td_total"] for r in records]
        fig, ax = plt.subplots(1, 1, figsize=(12, 5))
        ax.bar(range(len(names)), td, color="#457b9d")
        ax.set_title("Td,total Comparison Across Strategies")
        ax.set_ylabel("Frames")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right")
        plt.tight_layout()
        jpg_path = os.path.join(self.output_dir, "two_stage_resilience_summary.jpg")
        plt.savefig(jpg_path, dpi=150, bbox_inches="tight")
        # Compatibility alias for misspelled filename request.
        misspelled_jpg = os.path.join(self.output_dir, "two_stage_resillience_summary.jpg")
        shutil.copyfile(jpg_path, misspelled_jpg)
        plt.close()

        return report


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
    opt = TwoStageResilienceOptimizer(
        graph_path=args.graph_path,
        image_path=args.image_path,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    report = opt.optimize(agent_count=args.agent_count, frames=args.frames)
    print("Best result:", report["best_result"])


if __name__ == "__main__":
    main()
