import argparse
import json
import os
import random
from collections import Counter
from copy import deepcopy

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class PeriodicDynamicReroutingOptimizer:
    """
    Stage 1: Individual optimization (FED + distance)
    Stage 2: Community optimization (Td,total reduction with small safe reassignments)
    Stage 3: Periodic dynamic rerouting under evolving hazard + congestion
    """

    def __init__(self, graph_path, image_path, output_dir="output", seed=42, reroute_interval=20):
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
        self.reroute_interval = int(max(1, reroute_interval))
        self.congestion_delay_factor = 0.01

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

    def _hazard_intensity(self, node, frame):
        co, heat, smoke = self._hazard_components(node, frame)
        return float((co + heat + smoke) / 3.0)

    def _route_delay_estimate(self, path, exit_id, exit_pressure):
        dist = self._path_distance(path)
        if dist == float("inf"):
            return float("inf")
        q = float(exit_pressure.get(exit_id, 0))
        return dist * (1.0 + self.congestion_delay_factor * q)

    def stage1_individual_optimization(self, agents, frame=0):
        """
        Minimize combined personal score:
          score = a * projected_fed^2 + b * normalized_distance
        """
        a = 32.0
        b = 1.0
        loads = {e: 0 for e in self.exits}

        for ag in agents:
            best_exit = None
            best_path = []
            best_score = float("inf")
            start = ag["start_node"]
            for e in self.exits:
                p = self._shortest_path(start, e)
                if not p:
                    continue
                dist = self._path_distance(p)
                proj_fed = self._path_projected_fed(0.0, p, frame)
                if proj_fed >= self.fed_threshold:
                    continue
                score = a * (proj_fed ** 2) + b * (dist / 100.0) + 0.5 * loads[e]
                if score < best_score:
                    best_score = score
                    best_exit = e
                    best_path = p
            ag["target_exit"] = best_exit
            ag["path"] = best_path
            if best_exit is not None:
                loads[best_exit] += 1
        return loads

    def _best_dynamic_exit(self, agent, frame, exit_pressure):
        """
        Re-evaluate best safe exit based on current FED, hazard projection, path length,
        and latest congestion pressure.
        """
        curr = agent["curr_node"]
        fed = float(agent["fed"])
        current_exit = agent.get("target_exit")

        best_exit = None
        best_path = []
        best_score = float("inf")
        best_proj_fed = float("inf")
        best_delay = float("inf")

        for e in self.exits:
            p = self._shortest_path(curr, e)
            if not p:
                continue
            proj_fed = self._path_projected_fed(fed, p, frame)
            if proj_fed >= self.fed_threshold:
                continue
            delay = self._route_delay_estimate(p, e, exit_pressure)
            dist = self._path_distance(p) / 100.0
            cong = float(exit_pressure.get(e, 0))
            # Nonlinear hazard term + congestion-aware delay.
            score = 34.0 * (proj_fed ** 2) + 1.1 * dist + 0.03 * delay + 1.5 * cong
            if score < best_score:
                best_score = score
                best_exit = e
                best_path = p
                best_proj_fed = proj_fed
                best_delay = delay

        if best_exit is None and current_exit is not None:
            p = self._shortest_path(curr, current_exit)
            if p:
                best_exit = current_exit
                best_path = p
                best_proj_fed = self._path_projected_fed(fed, p, frame)
                best_delay = self._route_delay_estimate(p, current_exit, exit_pressure)

        return best_exit, best_path, float(best_proj_fed), float(best_delay)

    def _run_sim(self, assignment, frames=450, exit_capacity=10, dynamic_reroute=True):
        # Independent run: full simulation reset from assignment snapshot.
        sim_agents = self._build_agents_from_assignment(assignment)
        td_total = None
        history = {"frame": [], "active": [], "exited": [], "incapacitated": []}
        exit_queue_over_time = {e: [] for e in self.exits}
        exit_peak_occupancy = {e: 0 for e in self.exits}
        cumulative_queue = {e: 0 for e in self.exits}

        reroute_frames = []
        reroute_log = []
        rerouted_agents_total = 0
        hazard_mean_series = []
        hazard_peak_series = []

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

            # Track hazard evolution for visualization.
            hazard_values = [self._hazard_intensity(a["curr_node"], frame) for a in active]
            hazard_mean_series.append(float(np.mean(hazard_values)) if hazard_values else 0.0)
            hazard_peak_series.append(float(np.max(hazard_values)) if hazard_values else 0.0)

            # Periodic dynamic rerouting every fixed interval.
            if dynamic_reroute and frame > 0 and frame % self.reroute_interval == 0:
                reroute_frames.append(frame)
                rerouted_this_frame = 0
                # Recompute hazard intensity grid and current congestion levels.
                hazard_grid = {n: self._hazard_intensity(n, frame) for n in self.G.nodes()}
                for a in active:
                    cur_exit = a.get("target_exit")
                    cur_path = self._shortest_path(a["curr_node"], cur_exit) if cur_exit is not None else []
                    cur_proj = self._path_projected_fed(a["fed"], cur_path, frame) if cur_path else float("inf")
                    cur_delay = self._route_delay_estimate(cur_path, cur_exit, target_counts) if cur_exit is not None else float("inf")

                    alt_exit, alt_path, alt_proj, alt_delay = self._best_dynamic_exit(a, frame, target_counts)
                    if alt_exit is None or not alt_path:
                        continue

                    fed_unsafe = cur_proj >= self.fed_threshold
                    delay_worse = cur_delay > (1.2 * alt_delay)
                    current_path_hazard = 0.0
                    if cur_path:
                        current_path_hazard = float(np.mean([hazard_grid.get(n, 0.0) for n in cur_path]))
                    alt_path_hazard = float(np.mean([hazard_grid.get(n, 0.0) for n in alt_path])) if alt_path else current_path_hazard

                    should_reroute = fed_unsafe or delay_worse or (alt_path_hazard + 0.05 < current_path_hazard and alt_proj < self.fed_threshold)
                    if not should_reroute:
                        continue

                    if alt_exit != cur_exit or alt_path != a.get("path", []):
                        a["target_exit"] = alt_exit
                        a["path"] = alt_path
                        rerouted_this_frame += 1
                        rerouted_agents_total += 1
                reroute_log.append(
                    {
                        "frame": int(frame),
                        "agents_rerouted": int(rerouted_this_frame),
                        "active_agents": int(len(active)),
                    }
                )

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
            "reroute_interval_frames": int(self.reroute_interval),
            "reroute_check_frames": reroute_frames,
            "rerouted_agents_total": int(rerouted_agents_total),
            "rerouting_log": reroute_log,
            "total_rerouting_events": int(sum(1 for x in reroute_log if x["agents_rerouted"] > 0)),
            "hazard_mean_series": hazard_mean_series,
            "hazard_peak_series": hazard_peak_series,
            "history": history,
        }

    def _reassign_delayers(self, assignment, congested_exit, percent, frame=0):
        """
        Reassign top delay-contributing occupants from a congested exit to next-best safe exits.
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
            best_exit = a["target_exit"]
            best_score = float("inf")
            next_best_safe = None
            for e in self.exits:
                if e == heavy:
                    continue
                p = self._shortest_path(a["start_node"], e)
                if not p:
                    continue
                proj = self._path_projected_fed(0.0, p, frame)
                if proj >= self.fed_threshold:
                    continue
                score = 30.0 * (proj ** 2) + (self._path_distance(p) / 100.0)
                if score < best_score:
                    best_score = score
                    best_exit = e
                    next_best_safe = p
            if best_exit != a["target_exit"] and next_best_safe:
                a["target_exit"] = best_exit
                moved += 1

        for a in new_assignment:
            a.pop("_delay_score", None)
        return new_assignment, moved

    def optimize(self, agent_count=500, frames=450):
        os.makedirs(self.output_dir, exist_ok=True)
        self._spawn_fire()

        agents = self._spawn_agents(agent_count)
        stage1_loads = self.stage1_individual_optimization(agents, frame=0)
        baseline_assignment = self._assignment_snapshot(agents)
        baseline = self._run_sim(
            baseline_assignment, frames=frames, exit_capacity=10, dynamic_reroute=False
        )
        dynamic = self._run_sim(
            baseline_assignment, frames=frames, exit_capacity=10, dynamic_reroute=True
        )
        final_loads = Counter(a["target_exit"] for a in baseline_assignment if a.get("target_exit") is not None)
        records = [
            {
                "name": "before_dynamic_rerouting",
                **baseline,
            },
            {
                "name": "after_dynamic_rerouting",
                **dynamic,
            },
        ]

        report = {
            "feature": "Periodic dynamic rerouting with hazard/FED/congestion checks",
            "description": "At every 20 frames, hazard grid and route risk are recomputed and active agents are rerouted if path safety/efficiency degrades.",
            "reroute_interval_frames": int(self.reroute_interval),
            "fed_threshold": self.fed_threshold,
            "agent_count": agent_count,
            "frames_limit": frames,
            "stage1_exit_loads": {k: int(v) for k, v in stage1_loads.items()},
            "final_exit_loads": {k: int(v) for k, v in final_loads.items()},
            "rerouting_summary": {
                "total_rerouting_events": int(dynamic["total_rerouting_events"]),
                "total_agents_rerouted": int(dynamic["rerouted_agents_total"]),
                "rerouting_log": dynamic["rerouting_log"],
                "td_total_before": int(baseline["td_total"]),
                "td_total_after": int(dynamic["td_total"]),
            },
            "records": records,
            "best_result": dynamic if dynamic["td_total"] <= baseline["td_total"] else baseline,
        }

        report_path = os.path.join(self.output_dir, "periodic_dynamic_rerouting_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # Update the existing summary JPG with before/after curves + hazard/rerouting visualization.
        names = [r["name"] for r in records]
        td = [r["td_total"] for r in records]
        frames_axis = dynamic["history"]["frame"]
        b_active = baseline["history"]["active"]
        d_active = dynamic["history"]["active"]
        d_exited = dynamic["history"]["exited"]
        h_mean = dynamic["hazard_mean_series"]
        h_peak = dynamic["hazard_peak_series"]
        rr_frames = [x["frame"] for x in dynamic["rerouting_log"]]
        rr_counts = [x["agents_rerouted"] for x in dynamic["rerouting_log"]]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        axes[0, 0].bar(range(len(names)), td, color=["#6c757d", "#2a9d8f"])
        axes[0, 0].set_title("Td,total Before vs After Dynamic Rerouting")
        axes[0, 0].set_ylabel("Frames")
        axes[0, 0].set_xticks(range(len(names)))
        axes[0, 0].set_xticklabels(names, rotation=15, ha="right")

        axes[0, 1].plot(frames_axis, b_active, label="Active (before)", color="#6c757d", lw=1.8)
        axes[0, 1].plot(frames_axis, d_active, label="Active (after)", color="#2a9d8f", lw=1.8)
        axes[0, 1].plot(frames_axis, d_exited, label="Exited (after)", color="#264653", lw=1.2, alpha=0.8)
        axes[0, 1].set_title("Evacuation Curve Comparison")
        axes[0, 1].set_xlabel("Frame")
        axes[0, 1].set_ylabel("Agents")
        axes[0, 1].legend(loc="best", fontsize=8)

        axes[1, 0].plot(frames_axis, h_mean, label="Mean hazard", color="#e76f51", lw=1.8)
        axes[1, 0].plot(frames_axis, h_peak, label="Peak hazard", color="#f4a261", lw=1.2, alpha=0.85)
        if rr_frames:
            hazard_at_rr = [h_mean[f] if f < len(h_mean) else h_mean[-1] for f in rr_frames]
            sizes = [30 + 10 * c for c in rr_counts]
            axes[1, 0].scatter(rr_frames, hazard_at_rr, s=sizes, c="#1d3557", alpha=0.75, label="Reroute points")
        axes[1, 0].set_title("Hazard Evolution and Rerouting Points")
        axes[1, 0].set_xlabel("Frame")
        axes[1, 0].set_ylabel("Hazard intensity")
        axes[1, 0].legend(loc="best", fontsize=8)

        axes[1, 1].bar(rr_frames, rr_counts, width=6, color="#457b9d")
        axes[1, 1].set_title(
            f"Rerouting Log (events={dynamic['total_rerouting_events']}, agents={dynamic['rerouted_agents_total']})"
        )
        axes[1, 1].set_xlabel("Frame")
        axes[1, 1].set_ylabel("Agents rerouted")

        plt.tight_layout()
        jpg_path = os.path.join(self.output_dir, "periodic_dynamic_rerouting_summary.jpg")
        plt.savefig(jpg_path, dpi=150, bbox_inches="tight")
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
    parser.add_argument("--reroute_interval", type=int, default=20)
    args = parser.parse_args()

    np.random.seed(args.seed)
    opt = PeriodicDynamicReroutingOptimizer(
        graph_path=args.graph_path,
        image_path=args.image_path,
        output_dir=args.output_dir,
        seed=args.seed,
        reroute_interval=args.reroute_interval,
    )
    report = opt.optimize(agent_count=args.agent_count, frames=args.frames)
    print("Best result:", report["best_result"])


if __name__ == "__main__":
    main()
