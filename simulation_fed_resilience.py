import argparse
import json
import os
import random
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class FedResilienceSim:
    """
    Simplified health-damage FED model:
    - Hazards per node: CO, heat, smoke (dynamic with fire spread)
    - Occupant cumulative FED increases as they move through hazards
    - If FED >= threshold, occupant is incapacitated
    - Routes that project FED >= threshold are treated as unsafe and re-routed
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
        self.agents = []

        self.fire_nodes = set()
        self.fire_origins = []
        self.fire_vector = np.array([2.0, 0.5], dtype=np.float32)
        self.fire_radius_start = 35.0
        self.fire_growth = 0.04

        self.history = {"frame": [], "exited": [], "active": [], "incapacitated": []}

        # FED coefficients (simple linear approximation)
        self.k_co = 0.005
        self.k_heat = 0.004
        self.k_smoke = 0.004
        self.dt = 1.0
        self.fed_threshold = 1.2
        self.reroute_fed_threshold = 0.8
        self.hazard_decay_factor = 0.55
        self.hazard_intensity_cap = 0.60

        # Aggressive hazard-aware routing parameters.
        self.risk_weight_fed_sq = 35.0
        self.risk_weight_hazard = 18.0
        self.exit_dists = {}
        self.exit_positions = []

        # Resilience enhancements.
        self.max_pre_evac_delay = 6  # capped small fixed delay
        self.delay_probability = 0.05  # <=5% delayed responders
        self.moderate_hazard_threshold = 0.35
        self.hazard_speed_boost = 1.50  # +50% in hazard zones
        self.base_speed = 1.20  # +20% global speed uplift
        self.safe_zone_radius = 220.0
        self.corridor_ventilation_factor = 0.35
        self.exit_ventilation_factor = 0.35
        self.safe_zone_hazard_reduction = 1.0 - self.exit_ventilation_factor
        self.fed_slowdown_threshold_1 = 1.0
        self.fed_slowdown_threshold_2 = 1.1
        self.fed_slowdown_factor_1 = 0.70
        self.fed_slowdown_factor_2 = 0.50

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
        self.exit_positions = [np.array(self.pos[e], dtype=np.float32) for e in self.exits]

    def spawn_fire(self, count=2):
        candidates = [n for n in self.non_exit_nodes]
        if not candidates:
            return
        picks = self.rng.sample(candidates, min(count, len(candidates)))
        for n in picks:
            self.fire_nodes.add(n)
            self.fire_origins.append(self.pos[n])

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

        for i, start in enumerate(spawn_locs):
            delay_frames = 0
            if self.rng.random() < self.delay_probability:
                delay_frames = self.rng.randint(1, self.max_pre_evac_delay)
            self.agents.append(
                {
                    "id": i,
                    "curr_node": start,
                    "state": "active",
                    "target_exit": None,
                    "path": [],
                    "fed": 0.0,
                    "exit_frame": None,
                    "incap_frame": None,
                    "delay_frames": delay_frames,
                    "move_budget": 0.0,
                }
            )

    def _fire_radius(self, frame):
        return self.fire_radius_start + self.fire_growth * frame

    def _node_hazard_components(self, node, frame):
        """
        Generate simplified node hazard values in [0, 1] based on dynamic fire proximity.
        """
        if not self.fire_origins:
            return 0.0, 0.0, 0.0

        radius = self._fire_radius(frame)
        offset = self.fire_vector * frame
        p = np.array(self.pos[node], dtype=np.float32)
        origins = np.array(self.fire_origins, dtype=np.float32) + offset
        d = np.min(np.linalg.norm(origins - p, axis=1))

        # Strong near-fire decay model.
        if d <= radius:
            co = 1.0
            heat = 1.0
            smoke = 1.0
        else:
            decay = np.exp(-max(0.0, d - radius) / 220.0)
            co = min(1.0, 0.85 * decay)
            heat = min(1.0, 1.00 * decay)
            smoke = min(1.0, 0.95 * decay)
        return float(co), float(heat), float(smoke)

    def _is_corridor_node(self, node):
        return node not in self.exits and self.G.degree(node) <= 3

    def _apply_environment_mitigation(self, node, co, heat, smoke):
        # Corridor ventilation (airflow channels).
        if self._is_corridor_node(node):
            co *= self.corridor_ventilation_factor
            heat *= self.corridor_ventilation_factor
            smoke *= self.corridor_ventilation_factor

        # Exit-adjacent ventilation/shielding.
        if self.exit_positions:
            p = np.array(self.pos[node], dtype=np.float32)
            d_min = min(float(np.linalg.norm(p - epos)) for epos in self.exit_positions)
            if d_min <= self.safe_zone_radius:
                co *= self.exit_ventilation_factor
                heat *= self.exit_ventilation_factor
                smoke *= self.exit_ventilation_factor

        # Global cap to avoid unrealistic saturation spikes.
        co = min(co, self.hazard_intensity_cap)
        heat = min(heat, self.hazard_intensity_cap)
        smoke = min(smoke, self.hazard_intensity_cap)
        return co, heat, smoke

    def _node_fed_increment(self, node, frame):
        co, heat, smoke = self._node_hazard_components(node, frame)
        # Moderate hazard growth globally for realism.
        co *= self.hazard_decay_factor
        heat *= self.hazard_decay_factor
        smoke *= self.hazard_decay_factor
        co, heat, smoke = self._apply_environment_mitigation(node, co, heat, smoke)

        return self.dt * (self.k_co * co + self.k_heat * heat + self.k_smoke * smoke)

    def _local_hazard_intensity(self, node, frame):
        co, heat, smoke = self._node_hazard_components(node, frame)
        co *= self.hazard_decay_factor
        heat *= self.hazard_decay_factor
        smoke *= self.hazard_decay_factor
        co, heat, smoke = self._apply_environment_mitigation(node, co, heat, smoke)
        # Simple intensity blend; higher means riskier.
        return 0.4 * co + 0.35 * heat + 0.25 * smoke

    def _fed_penalty_multiplier(self, projected_fed):
        """
        Required aggressive safety policy:
        - projected FED >= 1.0 : inaccessible
        - projected FED >= 0.9 : x10
        - projected FED >= 0.7 : x5
        - projected FED >= 0.5 : x2
        """
        if projected_fed >= self.fed_threshold:
            return float("inf")
        if projected_fed >= 0.9:
            return 10.0
        if projected_fed >= 0.7:
            return 5.0
        if projected_fed >= 0.5:
            return 2.0
        return 1.0

    def _estimated_path_fed(self, start_fed, path, frame):
        fed = float(start_fed)
        for n in path:
            fed += self._node_fed_increment(n, frame)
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

    def _assign_exits_basic_balanced(self, alpha=5.0):
        loads = {e: 0 for e in self.exits}
        for a in self.agents:
            curr = a["curr_node"]
            best_exit = None
            best_cost = float("inf")
            for e in self.exits:
                try:
                    dist = nx.shortest_path_length(self.G, curr, e, weight="weight")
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

    def _precompute_exit_distances(self):
        """
        Static shortest distance map from each exit to all nodes.
        """
        self.exit_dists = {}
        for e in self.exits:
            try:
                self.exit_dists[e] = nx.single_source_dijkstra_path_length(self.G, e, weight="weight")
            except Exception:
                self.exit_dists[e] = {}

    def _replan_agent_path_fed_aware(self, agent, frame):
        """
        Re-select safest exit by minimal projected cumulative FED.
        """
        curr = agent["curr_node"]
        current_fed = agent["fed"]
        best_exit = None
        best_score = float("inf")
        best_path = []

        for e in self.exits:
            path = self._shortest_path(curr, e)
            if not path:
                continue
            projected_fed = self._estimated_path_fed(current_fed, path, frame)
            if projected_fed >= self.fed_threshold:
                continue

            # Nonlinear risk preference + some distance awareness.
            dist_to_exit = self.exit_dists.get(e, {}).get(curr, float("inf"))
            hazard_here = self._local_hazard_intensity(curr, frame)
            score = (
                dist_to_exit
                + self.risk_weight_fed_sq * (projected_fed ** 2)
                + self.risk_weight_hazard * hazard_here
            )
            if score < best_score:
                best_score = score
                best_exit = e
                best_path = path

        agent["target_exit"] = best_exit
        agent["path"] = best_path

    def _choose_next_node_hazard_aware(self, agent, frame, node_incoming_counts, node_capacity):
        """
        Evaluate candidate neighboring cells with aggressive FED-aware penalties.
        """
        curr = agent["curr_node"]
        target_exit = agent.get("target_exit")

        if target_exit is None:
            return None

        best_next = None
        best_cost = float("inf")

        # Include staying as fallback only if everything else unsafe.
        candidates = list(self.G.neighbors(curr))
        if not candidates:
            return None

        for nb in candidates:
            if not self.G.has_edge(curr, nb):
                continue

            projected_fed = agent["fed"] + self._node_fed_increment(nb, frame)
            mult = self._fed_penalty_multiplier(projected_fed)
            if not np.isfinite(mult):
                # Inaccessible cell by rule.
                continue

            # Distance-to-exit component.
            dist_map = self.exit_dists.get(target_exit, {})
            rem_dist = dist_map.get(nb, float("inf"))
            if not np.isfinite(rem_dist):
                continue

            edge_w = float(self.G[curr][nb].get("weight", 1.0))
            hazard_int = self._local_hazard_intensity(nb, frame)

            # Updated route cost with nonlinear risk terms.
            risk_term = self.risk_weight_fed_sq * (projected_fed ** 2) + self.risk_weight_hazard * hazard_int
            # Congestion release: allow bypass by penalizing crowded candidates.
            incoming = node_incoming_counts.get(nb, 0)
            if incoming >= node_capacity:
                congestion_penalty = 8.0 + 2.5 * incoming
            else:
                congestion_penalty = 1.0 + 0.8 * incoming

            cost = ((edge_w + rem_dist + risk_term) * mult) * congestion_penalty

            if cost < best_cost:
                best_cost = cost
                best_next = nb

        return best_next

    def run(self, frames=450, exit_capacity_per_frame=20):
        if not self.agents:
            return None

        self._assign_exits_basic_balanced(alpha=5.0)
        self._precompute_exit_distances()

        td_total = None
        for frame in range(frames):
            active_agents = [a for a in self.agents if a["state"] == "active"]
            if not active_agents:
                td_total = frame
                break

            exits_used = {e: 0 for e in self.exits}
            node_incoming_counts = {}
            active_density = len(active_agents) / max(1, len(self.non_exit_nodes))
            node_capacity = 20 if active_density >= 0.08 else 12

            self.rng.shuffle(active_agents)
            for a in active_agents:
                curr = a["curr_node"]

                # Minimize pre-evacuation delay with strict cap.
                if frame < a.get("delay_frames", 0):
                    # Exposure still accumulates while waiting.
                    a["fed"] += self._node_fed_increment(curr, frame)
                    if a["fed"] >= self.fed_threshold:
                        a["state"] = "incapacitated"
                        a["incap_frame"] = frame
                    continue

                # Accumulate hazard exposure at current node.
                a["fed"] += self._node_fed_increment(curr, frame)
                if a["fed"] >= self.fed_threshold:
                    a["state"] = "incapacitated"
                    a["incap_frame"] = frame
                    continue

                # Immediate rerouting when cumulative FED exceeds 0.8.
                if a["fed"] >= self.reroute_fed_threshold:
                    self._replan_agent_path_fed_aware(a, frame)

                # If at exit, try to exit with capacity constraint.
                if curr in self.exits:
                    if exits_used[curr] < exit_capacity_per_frame:
                        exits_used[curr] += 1
                        a["state"] = "exited"
                        a["exit_frame"] = frame
                    continue

                path = a.get("path", [])
                stale = not path or path[0] != curr or len(path) < 2
                if stale:
                    self._replan_agent_path_fed_aware(a, frame)

                # Adaptive movement speed boost under moderate/high hazard.
                local_hazard = self._local_hazard_intensity(curr, frame)
                speed_factor = self.hazard_speed_boost if local_hazard >= self.moderate_hazard_threshold else 1.0
                # Gradual physiological degradation once FED exceeds 1.0.
                if a["fed"] >= self.fed_slowdown_threshold_2:
                    speed_factor *= self.fed_slowdown_factor_2
                elif a["fed"] >= self.fed_slowdown_threshold_1:
                    speed_factor *= self.fed_slowdown_factor_1
                a["move_budget"] += self.base_speed * speed_factor
                step_count = int(a["move_budget"])
                if step_count <= 0:
                    continue
                a["move_budget"] -= step_count

                moved = False
                for _ in range(step_count):
                    next_node = self._choose_next_node_hazard_aware(
                        a,
                        frame,
                        node_incoming_counts=node_incoming_counts,
                        node_capacity=node_capacity,
                    )
                    if next_node is None:
                        break
                    if node_incoming_counts.get(next_node, 0) >= node_capacity:
                        break
                    node_incoming_counts[next_node] = node_incoming_counts.get(next_node, 0) + 1
                    a["curr_node"] = next_node
                    moved = True

                    # Keep path hints aligned if present.
                    if a.get("path") and len(a["path"]) > 1 and a["path"][1] == next_node:
                        a["path"] = a["path"][1:]
                    else:
                        a["path"] = [next_node]

                    # Immediate exposure on entered node.
                    a["fed"] += self._node_fed_increment(a["curr_node"], frame)
                    if a["fed"] >= self.fed_threshold:
                        a["state"] = "incapacitated"
                        a["incap_frame"] = frame
                        break

                    # Exit if reached and capacity available.
                    if a["curr_node"] in self.exits:
                        e = a["curr_node"]
                        if exits_used[e] < exit_capacity_per_frame:
                            exits_used[e] += 1
                            a["state"] = "exited"
                            a["exit_frame"] = frame
                        break

                if not moved:
                    continue

            exited_count = sum(1 for a in self.agents if a["state"] == "exited")
            active_count = sum(1 for a in self.agents if a["state"] == "active")
            incap_count = sum(1 for a in self.agents if a["state"] == "incapacitated")
            self.history["frame"].append(frame)
            self.history["exited"].append(exited_count)
            self.history["active"].append(active_count)
            self.history["incapacitated"].append(incap_count)

        if td_total is None:
            # Penalize unfinished evacuation (active occupants still not out).
            remaining_active = sum(1 for a in self.agents if a["state"] == "active")
            td_total = frames + remaining_active

        return td_total

    def save_outputs(self, td_total):
        os.makedirs(self.output_dir, exist_ok=True)

        total = len(self.agents)
        exited = sum(1 for a in self.agents if a["state"] == "exited")
        incapacitated = sum(1 for a in self.agents if a["state"] == "incapacitated")
        active = sum(1 for a in self.agents if a["state"] == "active")
        fed_values = [a["fed"] for a in self.agents]

        report = {
            "feature": "Simplified FED-based Resilience Routing",
            "td_total": int(td_total),
            "total_agents": int(total),
            "exited_agents": int(exited),
            "incapacitated_agents": int(incapacitated),
            "active_agents": int(active),
            "fed_threshold": self.fed_threshold,
            "reroute_fed_threshold": self.reroute_fed_threshold,
            "fed_coefficients": {"k_co": self.k_co, "k_heat": self.k_heat, "k_smoke": self.k_smoke},
            "routing_penalty_rules": {
                "projected_fed>=1.0": "inaccessible",
                "projected_fed>=0.9": "x10 penalty",
                "projected_fed>=0.7": "x5 penalty",
                "projected_fed>=0.5": "x2 penalty",
            },
            "resilience_enhancements": {
                "max_pre_evac_delay_frames": self.max_pre_evac_delay,
                "delay_probability": self.delay_probability,
                "adaptive_speed_boost_when_hazard>=threshold": self.hazard_speed_boost,
                "base_speed": self.base_speed,
                "moderate_hazard_threshold": self.moderate_hazard_threshold,
                "hazard_decay_factor": self.hazard_decay_factor,
                "hazard_intensity_cap": self.hazard_intensity_cap,
                "corridor_ventilation_factor": self.corridor_ventilation_factor,
                "exit_ventilation_factor": self.exit_ventilation_factor,
                "exit_capacity_per_frame": 20,
                "node_incoming_capacity_high_density": 20,
                "node_incoming_capacity_low_density": 12,
                "safe_zone_radius": self.safe_zone_radius,
                "safe_zone_hazard_reduction": self.safe_zone_hazard_reduction,
                "fed_slowdown_threshold_1": self.fed_slowdown_threshold_1,
                "fed_slowdown_threshold_2": self.fed_slowdown_threshold_2,
                "fed_slowdown_factor_1": self.fed_slowdown_factor_1,
                "fed_slowdown_factor_2": self.fed_slowdown_factor_2,
            },
            "fed_stats": {
                "min": float(np.min(fed_values) if fed_values else 0.0),
                "mean": float(np.mean(fed_values) if fed_values else 0.0),
                "max": float(np.max(fed_values) if fed_values else 0.0),
            },
            "hazard_model": "Node hazard from dynamic fire proximity. FED accumulates over time from CO/heat/smoke components. Routing cost includes squared projected FED and local hazard intensity.",
        }

        report_path = os.path.join(self.output_dir, "fed_resilience_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # New JPG summary (existing files untouched)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("FED-based Evacuation Resilience Summary", fontsize=14, fontweight="bold")

        axes[0, 0].plot(self.history["frame"], self.history["exited"], color="#2a9d8f", label="Exited")
        axes[0, 0].plot(self.history["frame"], self.history["active"], color="#1d3557", label="Active")
        axes[0, 0].plot(self.history["frame"], self.history["incapacitated"], color="#e63946", label="Incapacitated")
        axes[0, 0].set_title("Evacuation Progress")
        axes[0, 0].set_xlabel("Frame")
        axes[0, 0].set_ylabel("Agents")
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].legend()

        axes[0, 1].hist(fed_values, bins=20, color="#457b9d", alpha=0.9)
        axes[0, 1].axvline(self.fed_threshold, color="red", linestyle="--", label=f"FED={self.fed_threshold}")
        axes[0, 1].set_title("Final FED Distribution")
        axes[0, 1].set_xlabel("FED")
        axes[0, 1].set_ylabel("Occupants")
        axes[0, 1].legend()

        bars_labels = ["Exited", "Incapacitated", "Still Active"]
        bars_vals = [exited, incapacitated, active]
        axes[1, 0].bar(bars_labels, bars_vals, color=["#2a9d8f", "#e63946", "#1d3557"])
        axes[1, 0].set_title("Outcome Counts")
        axes[1, 0].set_ylabel("Occupants")

        axes[1, 1].axis("off")
        txt = (
            f"Td,total: {td_total} frames\n"
            f"Total: {total}\n"
            f"Exited: {exited}\n"
            f"Incapacitated (FED>={self.fed_threshold}): {incapacitated}\n"
            f"Active: {active}\n\n"
            "Safety rule:\n"
            f"- Cell inaccessible if projected FED >= {self.fed_threshold}\n"
            "- Penalties: >=0.9 x10, >=0.7 x5, >=0.5 x2\n"
            "- Immediate reroute when cumulative FED >= 0.8\n"
            "- Adaptive speed +30% in moderate/high hazard\n"
            "- Corridor ventilation x0.60, exit-zone x0.50\n"
            "- FED slowdown: 70% at >=1.0, 50% at >=1.1\n"
            f"- Occupant incapacitated if FED >= {self.fed_threshold}"
        )
        axes[1, 1].text(0.02, 0.95, txt, va="top", fontsize=11)

        plt.tight_layout()
        jpg_path = os.path.join(self.output_dir, "fed_resilience_summary.jpg")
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
    sim = FedResilienceSim(
        graph_path=args.graph_path,
        image_path=args.image_path,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    sim.spawn_fire(count=2)
    sim.spawn_agents(count=args.agent_count)
    td_total = sim.run(frames=args.frames, exit_capacity_per_frame=20)
    sim.save_outputs(td_total=td_total)
    print(f"FED resilience simulation complete. Td,total={td_total}")


if __name__ == "__main__":
    main()
