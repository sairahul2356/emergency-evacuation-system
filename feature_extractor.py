import os
import collections
import numpy as np
import networkx as nx
from simulation_fed_resilience import FedResilienceSim

class FeatureExtractionSim(FedResilienceSim):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.raw_features = []  # List to store raw (unnormalized) features per frame
        self.max_congestion_observed = 1
        
    def run_with_extraction(self, frames=450, exit_capacity_per_frame=20):
        if not self.agents:
            return None

        self._assign_exits_basic_balanced(alpha=5.0)
        self._precompute_exit_distances()

        # Compute graph diameter approximation
        self.graph_diameter = len(self.G.nodes()) # safe upper bound for hop distance
        try:
            # Check if graph is connected to find true diameter or an approximation
            components = list(nx.connected_components(self.G))
            max_comp = max(components, key=len)
            subG = self.G.subgraph(max_comp)
            # Just use 1500 as an arbitrary large diameter for normalization to avoid expensive computation
            self.graph_diameter = 1500.0 
        except:
            pass

        for frame in range(frames):
            active_agents = [a for a in self.agents if a["state"] == "active"]
            if not active_agents:
                break

            exits_used = {e: 0 for e in self.exits}
            node_incoming_counts = {}
            active_density = len(active_agents) / max(1, len(self.non_exit_nodes))
            node_capacity = 20 if active_density >= 0.08 else 12

            # Movement loop (standard Dijkstra routing from base class)
            self.rng.shuffle(active_agents)
            for a in active_agents:
                curr = a["curr_node"]
                if frame < a.get("delay_frames", 0):
                    a["fed"] += self._node_fed_increment(curr, frame)
                    if a["fed"] >= self.fed_threshold:
                        a["state"] = "incapacitated"
                    continue

                a["fed"] += self._node_fed_increment(curr, frame)
                if a["fed"] >= self.fed_threshold:
                    a["state"] = "incapacitated"
                    continue

                if a["fed"] >= self.reroute_fed_threshold:
                    self._replan_agent_path_fed_aware(a, frame)

                if curr in self.exits:
                    if exits_used[curr] < exit_capacity_per_frame:
                        exits_used[curr] += 1
                        a["state"] = "exited"
                    continue

                path = a.get("path", [])
                stale = not path or path[0] != curr or len(path) < 2
                if stale:
                    self._replan_agent_path_fed_aware(a, frame)

                local_hazard = self._local_hazard_intensity(curr, frame)
                speed_factor = self.hazard_speed_boost if local_hazard >= self.moderate_hazard_threshold else 1.0
                if a["fed"] >= self.fed_slowdown_threshold_2:
                    speed_factor *= self.fed_slowdown_factor_2
                elif a["fed"] >= self.fed_slowdown_threshold_1:
                    speed_factor *= self.fed_slowdown_factor_1
                
                a["move_budget"] += self.base_speed * speed_factor
                step_count = int(a["move_budget"])
                if step_count > 0:
                    a["move_budget"] -= step_count
                    for _ in range(step_count):
                        next_node = self._choose_next_node_hazard_aware(
                            a, frame, node_incoming_counts, node_capacity
                        )
                        if next_node is None or node_incoming_counts.get(next_node, 0) >= node_capacity:
                            break
                        node_incoming_counts[next_node] = node_incoming_counts.get(next_node, 0) + 1
                        a["curr_node"] = next_node
                        
                        if a.get("path") and len(a["path"]) > 1 and a["path"][1] == next_node:
                            a["path"] = a["path"][1:]
                        else:
                            a["path"] = [next_node]
                            
                        a["fed"] += self._node_fed_increment(a["curr_node"], frame)
                        if a["fed"] >= self.fed_threshold:
                            a["state"] = "incapacitated"
                            break
                            
                        if a["curr_node"] in self.exits:
                            if exits_used[a["curr_node"]] < exit_capacity_per_frame:
                                exits_used[a["curr_node"]] += 1
                                a["state"] = "exited"
                            break

            if frame % 50 == 0:
                print(f"    Frame {frame}/{frames}...")
            # --- EXTRACTION LOGIC EVERY 10 FRAMES ---
            if frame % 10 == 0:
                self._extract_features(frame)

    def _extract_features(self, frame):
        # 1. Congestion Count Map (node + immediate neighbors)
        agent_positions = [a["curr_node"] for a in self.agents if a["state"] in ("active", "incapacitated")]
        pos_counts = collections.Counter(agent_positions)
        
        congestion_map = {}
        for node in self.G.nodes():
            c = pos_counts.get(node, 0)
            for nb in self.G.neighbors(node):
                c += pos_counts.get(nb, 0)
            congestion_map[node] = c
            if c > self.max_congestion_observed:
                self.max_congestion_observed = c
                
        # 2. Fire distance map
        fire_dists = {}
        if self.fire_origins:
            radius = self._fire_radius(frame)
            offset = self.fire_vector * frame
            origins = np.array(self.fire_origins, dtype=np.float32) + offset
            
            burning_nodes = []
            for node in self.G.nodes():
                p = np.array(self.pos[node], dtype=np.float32)
                d = np.min(np.linalg.norm(origins - p, axis=1))
                if d <= radius:
                    burning_nodes.append(node)
                    
            if burning_nodes:
                lengths = nx.multi_source_dijkstra_path_length(self.G, burning_nodes, weight=None)
                for node in self.G.nodes():
                    fire_dists[node] = lengths.get(node, self.graph_diameter)
            else:
                for node in self.G.nodes():
                    fire_dists[node] = self.graph_diameter
        else:
            for node in self.G.nodes():
                fire_dists[node] = self.graph_diameter

        # 3. FED map
        node_fed_sum = collections.defaultdict(float)
        node_agent_count = collections.defaultdict(int)
        for a in self.agents:
            if a["state"] in ("active", "incapacitated"):
                node_fed_sum[a["curr_node"]] += a["fed"]
                node_agent_count[a["curr_node"]] += 1
                
        # Calculate raw features
        for node in self.G.nodes():
            if node in self.exits:
                continue # Skip exit nodes
                
            fd = min(1.0, fire_dists[node] / self.graph_diameter)
            cg = congestion_map[node]
            
            if node_agent_count[node] > 0:
                fed_val = node_fed_sum[node] / node_agent_count[node]
            else:
                fed_val = self._local_hazard_intensity(node, frame)
                
            w = self.G.nodes[node].get("width", 5.0)
            
            self.raw_features.append({
                "node_id": node,
                "frame": frame,
                "fire_dist": fd,
                "congestion": cg,
                "fed_level": fed_val,
                "width": w
            })

def generate_training_data(buildings, runs_per_building=8):
    os.makedirs("training_data", exist_ok=True)
    
    for b_name, b_info in buildings.items():
        print(f"Generating data for {b_name}...")
        all_features = []
        max_c = 1
        max_w = 1.0
        
        for run_id in range(runs_per_building):
            seed = 42 + run_id
            np.random.seed(seed)
            sim = FeatureExtractionSim(
                graph_path=b_info["graph"],
                image_path=b_info["image"],
                seed=seed
            )
            
            # Find max width across the graph for normalization
            for n, d in sim.G.nodes(data=True):
                w = d.get("width", 1.0)
                if w > max_w:
                    max_w = w
            
            sim.spawn_fire(count=2)
            sim.spawn_agents(count=200) # Further reduced agent count
            
            # Precompute all-pairs shortest paths to exits
            print(f"  Precomputing static paths to exits for {b_name}...")
            sim.static_paths = {}
            for e in sim.exits:
                sim.static_paths[e] = nx.single_source_dijkstra_path(sim.G, e, weight="weight")
            
            def fast_replan_simple(agent, frame):
                curr = agent["curr_node"]
                best_exit = None
                best_dist = float("inf")
                for e in sim.exits:
                    d = sim.exit_dists.get(e, {}).get(curr, float("inf"))
                    if d < best_dist:
                        best_dist = d
                        best_exit = e
                
                agent["target_exit"] = best_exit
                if best_exit and curr in sim.static_paths[best_exit]:
                    agent["path"] = sim.static_paths[best_exit][curr][::-1]
                else:
                    agent["path"] = []

            # Patch the sim instance
            sim._replan_agent_path_fed_aware = fast_replan_simple

            print(f"  Run {run_id+1}/{runs_per_building} started...")
            sim.run_with_extraction(frames=450, exit_capacity_per_frame=20)
            
            all_features.extend(sim.raw_features)
            if sim.max_congestion_observed > max_c:
                max_c = sim.max_congestion_observed
                
        print(f"  Normalizing and saving for {b_name}...")
        
        # Prepare arrays
        num_samples = len(all_features)
        X_y = np.zeros((num_samples, 5), dtype=np.float32)
        meta = np.empty((num_samples, 2), dtype=object)
        
        for i, f in enumerate(all_features):
            fd = f["fire_dist"]
            cg_norm = min(1.0, f["congestion"] / max_c)
            fed_norm = min(1.0, f["fed_level"] / 1.2) # threshold is ~1.2
            w_norm = min(1.0, f["width"] / max_w)
            
            # Risk label: 0.4 * (1 - fire_dist_norm) + 0.35 * congestion_norm + 0.25 * fed_level_norm
            risk = 0.4 * (1.0 - fd) + 0.35 * cg_norm + 0.25 * fed_norm
            
            X_y[i] = [fd, cg_norm, fed_norm, w_norm, risk]
            meta[i] = [str(f["node_id"]), f["frame"]]
            
        np.save(f"training_data/features_{b_name.replace(' ', '')}.npy", X_y)
        np.save(f"training_data/meta_{b_name.replace(' ', '')}.npy", meta)
        print(f"  Saved {num_samples} samples for {b_name}.")

if __name__ == "__main__":
    buildings = {
        "Benito Juarez": {
            "graph": "output_Benito_Juarez/graph_data.json",
            "image": "Benito Juarez.png"
        },
        "Mongar": {
            "graph": "output_Mongar/graph_data.json",
            "image": "Mongar.png"
        },
        "RIAU": {
            "graph": "output_RIAU/graph_data.json",
            "image": "RIAU.png"
        }
    }
    generate_training_data(buildings, runs_per_building=1)
