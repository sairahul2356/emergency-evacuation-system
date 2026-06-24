import argparse
import json
import os
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import collections
 
from simulation_fed_resilience import FedResilienceSim
from agent_types import EvacuationAgent, create_population
from gcn_model import RiskGCN
from equity_router import EquityAwareRouter
 
class EquityGCNSim(FedResilienceSim):
    def __init__(self, graph_path, image_path, output_dir="output", seed=42, use_gcn=True):
        super().__init__(graph_path, image_path, output_dir, seed)
        # Guarantee 100% connectivity
        largest_cc = max(nx.connected_components(self.G), key=len)
        self.G = self.G.subgraph(largest_cc).copy()
        self.exits = [e for e in self.exits if e in self.G]
        self.non_exit_nodes = [n for n in self.non_exit_nodes if n in self.G]
        self.exit_positions = [np.array(self.pos[e], dtype=np.float32) for e in self.exits]

        self.use_gcn = use_gcn
        self.equity_router = EquityAwareRouter(self.G, self.exits)
        
        self.gcn_model = RiskGCN()
        if self.use_gcn:
            try:
                self.gcn_model.load_weights("gcn_weights")
            except Exception as e:
                print(f"Warning: Could not load GCN weights: {e}. GCN will use untrained weights.")
        
        self.A_hat = self.gcn_model.prepare_A_hat(self.G)
        self.gcn_risk_scores = {n: 0.0 for n in self.G.nodes()}
        self.rerouting_logs = []
        
        self.agent_objs = []
        self.firefighters = []
        self.fire_radii = []
        
        # Determine graph diameter for normalisation
        self.graph_diameter = 1500.0


    def spawn_fire(self, count=2):
        super().spawn_fire(count)
        self.fire_radii = [self.fire_radius_start] * len(self.fire_origins)

    def spawn_firefighters(self, count=25):
        if not self.exits:
            return
        exit_list = list(self.exits)
        for i in range(count):
            start_node = exit_list[i % len(exit_list)]
            self.firefighters.append({
                'id': i,
                'curr_node': start_node,
                'next_node': None,
                'path': [],
                'pos': self.pos[start_node],
                'visual_offset': (self.rng.uniform(-5, 5), self.rng.uniform(-5, 5)),
                'state': 'active'
            })

    def _node_hazard_components(self, node, frame):
        if not self.fire_origins:
            return 0.0, 0.0, 0.0
            
        offset = self.fire_vector * frame
        p = np.array(self.pos[node], dtype=np.float32)
        
        max_co, max_heat, max_smoke = 0.0, 0.0, 0.0
        for i, origin in enumerate(self.fire_origins):
            radius = self.fire_radii[i] if i < len(self.fire_radii) else self._fire_radius(frame)
            if radius <= 0:
                continue
                
            p_head = np.array(origin) + offset
            d = self.get_dist_to_segment(p, np.array(origin), p_head)
            
            if d <= radius:
                co, heat, smoke = 1.0, 1.0, 1.0
            else:
                decay = np.exp(-max(0.0, d - radius) / 220.0)
                co = min(1.0, 0.85 * decay)
                heat = min(1.0, 1.00 * decay)
                smoke = min(1.0, 0.95 * decay)
                
            max_co = max(max_co, co)
            max_heat = max(max_heat, heat)
            max_smoke = max(max_smoke, smoke)
            
        return float(max_co), float(max_heat), float(max_smoke)
 
    def spawn_agents(self, count=500):
        if not self.non_exit_nodes:
            return
            
        proportions = {
            'able_bodied': 0.50,
            'elderly': 0.20,
            'wheelchair': 0.15,
            'injured': 0.15
        }
        self.agent_objs = create_population(count, self.non_exit_nodes, self.rng, proportions)
        
        for a in self.agent_objs:
            if self.rng.random() < self.delay_probability:
                a.delay_frames = self.rng.randint(1, self.max_pre_evac_delay)
  
    def update_edge_weights(self):
        """Match the firefighter simulation's strong congestion penalty."""
        alpha = 50.0
        for u, v, d in self.G.edges(data=True):
            if 'base_weight' not in d:
                d['base_weight'] = d.get('weight', 1.0)
            d['weight'] = d['base_weight']
            
        edge_counts = {}
        for a in self.agent_objs:
            if a.state == 'active' and a.path and len(a.path) > 1:
                u, v = sorted((a.position, a.path[1]))
                edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1
                
        for (u, v), count in edge_counts.items():
            if self.G.has_edge(u, v):
                base = self.G[u][v]['base_weight']
                self.G[u][v]['weight'] = base * (1.0 + alpha * (count / 5.0))

    def update_routing_tables(self, frame):
        self.routing_tables = {}
        for a_type in ['able_bodied', 'elderly', 'wheelchair', 'injured']:
            # Create a dummy agent to pass agent profile settings to routing calculations
            dummy = EvacuationAgent(9999, a_type, list(self.G.nodes())[0])
            self.routing_tables[a_type] = self.equity_router.get_all_paths_balanced(
                dummy, self.gcn_risk_scores, self.exit_loads, fire_nodes=self.current_fire_nodes
            )

    def _update_gcn_scores(self, frame):
        # 1. Update burning fire nodes set in both GCN and baseline modes
        fire_nodes_set = set()
        if self.fire_origins:
            offset = self.fire_vector * frame
            for node in self.G.nodes():
                p = np.array(self.pos[node], dtype=np.float32)
                in_fire = False
                for i, origin in enumerate(self.fire_origins):
                    radius = self.fire_radii[i] if i < len(self.fire_radii) else self._fire_radius(frame)
                    if radius <= 0:
                        continue
                    p_head = np.array(origin) + offset
                    d = self.get_dist_to_segment(p, np.array(origin), p_head)
                    if d <= radius:
                        in_fire = True
                        break
                
                if in_fire:
                    fire_nodes_set.add(node)
        self.current_fire_nodes = fire_nodes_set

        if not self.use_gcn:
            # Anchor baseline routing to actual local hazard intensity
            self.gcn_risk_scores = {n: float(self._local_hazard_intensity(n, frame)) for n in self.G.nodes()}
            self.update_routing_tables(frame)
            return
            
        # 1. Congestion
        agent_positions = [a.position for a in self.agent_objs if a.state in ("active", "incapacitated")]
        pos_counts = collections.Counter(agent_positions)
        max_c = max([1] + list(pos_counts.values()))
        
        congestion_map = {}
        for node in self.G.nodes():
            c = pos_counts.get(node, 0)
            for nb in self.G.neighbors(node):
                c += pos_counts.get(nb, 0)
            congestion_map[node] = c
            
        max_c = max(1, max(congestion_map.values()))
  
        # 2. Fire distance
        fire_dists = {}
        if self.fire_origins:
            burning_nodes = list(self.current_fire_nodes)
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
        for a in self.agent_objs:
            if a.state in ("active", "incapacitated"):
                node_fed_sum[a.position] += a.fed_accumulated
                node_agent_count[a.position] += 1
                
        # 4. Width normalization
        max_w = max([self.G.nodes[n].get("width", 1.0) for n in self.G.nodes()])
        if max_w == 0: max_w = 1.0
        
        # Build feature matrix
        node_list = list(self.G.nodes())
        X = np.zeros((len(node_list), 4), dtype=np.float32)
        
        for i, node in enumerate(node_list):
            fd = min(1.0, fire_dists.get(node, self.graph_diameter) / self.graph_diameter)
            cg = min(1.0, congestion_map.get(node, 0) / max_c)
            
            if node_agent_count[node] > 0:
                fed_val = min(1.0, (node_fed_sum[node] / node_agent_count[node]) / 1.2)
            else:
                fed_val = min(1.0, self._local_hazard_intensity(node, frame) / 1.2)
                
            w = min(1.0, self.G.nodes[node].get("width", 5.0) / max_w)
            
            X[i] = [fd, cg, fed_val, w]
            
        # Inference
        scores = self.gcn_model.forward(self.A_hat, X).flatten()
        self.gcn_risk_scores = {}
        for i, node in enumerate(node_list):
            gcn_val = float(scores[i])
            haz_val = float(self._local_hazard_intensity(node, frame))
            # Blending GCN with raw local hazard ensures absolute safe guidance
            self.gcn_risk_scores[node] = max(gcn_val, haz_val)
            
        self.update_routing_tables(frame)
 
    def get_dist_to_segment(self, p, p_start, p_head):
        v = p_head - p_start
        w = p - p_start
        l2 = np.sum(v**2)
        if l2 == 0:
            return np.linalg.norm(p - p_start)
        t = max(0.0, min(1.0, np.dot(w, v) / l2))
        projection = p_start + t * v
        return np.linalg.norm(p - projection)

    def _assign_exits_basic_balanced(self, alpha=5.0):
        loads = {e: 0 for e in self.exits}
        for a in self.agent_objs:
            curr = a.position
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
            a.target_exit = best_exit
            if best_exit is not None:
                loads[best_exit] += 1
        return loads

    def initialize_simulation(self):
        self.update_edge_weights()
        # Precompute basic balanced exits
        initial_loads = self._assign_exits_basic_balanced(alpha=5.0)
        self._precompute_exit_distances()
        
        self.current_fire_nodes = set()
        self.exit_loads = initial_loads
        self.current_frame = 0
        
        # Calculate initial GCN scores and routing tables
        self._update_gcn_scores(0)

        # Initialize paths using precomputed routing tables
        for a in self.agent_objs:
            a.path = self.equity_router.trace_path(a.position, self.routing_tables[a.agent_type])
            a.target_exit = a.path[-1] if a.path else None
            a.stationary_frames = 0
            a.move_budget = 0.0
            a.previous_node = None

        self.firefighters = []
        self.spawn_firefighters(count=25)

    def step_frame(self, frame, exit_capacity_per_frame=20):
        # 1. Firefighter suppression & fire shrink logic
        active_ff_near_fire = [0] * len(self.fire_origins)
        suppression_radius = 60.0 
        
        for ff in self.firefighters:
            p_ff = np.array(ff['pos'])
            current_offset = self.fire_vector * frame
            for i, origin in enumerate(self.fire_origins):
                p_head = np.array(origin) + current_offset
                dist = self.get_dist_to_segment(p_ff, np.array(origin), p_head)
                if dist < suppression_radius:
                    active_ff_near_fire[i] += 1
                    
        for i in range(len(self.fire_radii)):
            if self.fire_radii[i] <= 0:
                self.fire_radii[i] = 0.0
                continue
            # Suppression shrinks the fire radius
            suppression = 1.5 * active_ff_near_fire[i]
            growth = self.fire_growth if suppression == 0 else -suppression
            self.fire_radii[i] = max(0.0, self.fire_radii[i] + growth)
            
        # 2. Firefighter Navigation
        G_ff = self.G.copy()
        fire_heads = []
        for i, origin in enumerate(self.fire_origins):
            if i < len(self.fire_radii) and self.fire_radii[i] > 0:
                fire_heads.append(np.array(origin) + self.fire_vector * frame)
        
        fire_node_targets = []
        for head in fire_heads:
            target_node = min(G_ff.nodes(), key=lambda n: np.linalg.norm(np.array(self.pos[n]) - head))
            if target_node:
                fire_node_targets.append(target_node)
                
        if fire_node_targets:
            SUPER_FIRE = 'SUPER_FIRE'
            G_ff.add_node(SUPER_FIRE)
            for ft in fire_node_targets:
                G_ff.add_edge(SUPER_FIRE, ft, weight=1.0)
            try:
                _, ff_paths = nx.single_source_dijkstra(G_ff, SUPER_FIRE, weight='weight')
                for ff in self.firefighters:
                    if ff['curr_node'] in ff_paths:
                        path = ff_paths[ff['curr_node']]
                        if len(path) > 1:
                            ff['path'] = list(reversed(path))[:-1]
            except Exception:
                pass
                
        # 3. Move Firefighters
        for f in self.firefighters:
            if not f['next_node'] or f['curr_node'] == f['next_node']:
                if len(f['path']) > 1:
                    f['next_node'] = f['path'][1]
            
            if f['next_node']:
                target_pos = np.array(self.pos[f['next_node']])
                curr_pos = np.array(f['pos'])
                dist = np.linalg.norm(target_pos - curr_pos)
                speed = 8.0 
                if dist < speed:
                    f['pos'] = tuple(target_pos)
                    f['curr_node'] = f['next_node']
                    f['next_node'] = None
                else:
                    f['pos'] = tuple(curr_pos + (target_pos - curr_pos)/dist * speed)

        active_agents = [a for a in self.agent_objs if a.state == "active"]
        if not active_agents:
            return False

        if frame % 5 == 0:
            self.update_edge_weights()
            self._update_gcn_scores(frame)
            for a in active_agents:
                new_path = self.equity_router.trace_path(a.position, self.routing_tables[a.agent_type])
                if len(new_path) >= 2:
                    is_same_exit = (a.target_exit == new_path[-1])
                    has_fire_threat = (
                        any(node in self.current_fire_nodes for node in (a.path or [])[:15]) or
                        any(node in self.current_fire_nodes for node in (new_path or [])[:15])
                    )
                    
                    if is_same_exit and not has_fire_threat:
                        if new_path[1] == getattr(a, 'previous_node', None):
                            continue # Skip oscillation on the same exit path
                            
                    a.path = new_path
                    a.target_exit = new_path[-1] if new_path else None

        exits_used = {e: 0 for e in self.exits}
        node_incoming_counts = {}
        active_density = len(active_agents) / max(1, len(self.non_exit_nodes))
        node_capacity = 20 if active_density >= 0.08 else 12

        # Calculate dynamic exit loads
        exit_loads = {e: 0 for e in self.exits}
        for a in self.agent_objs:
            if a.state == "active" and a.target_exit in exit_loads:
                exit_loads[a.target_exit] += 1
        self.exit_loads = exit_loads

        self.rng.shuffle(active_agents)
        for a in active_agents:
            curr = a.position
            
            if frame < a.delay_frames:
                a.fed_accumulated += self._node_fed_increment(curr, frame)
                if a.fed_accumulated >= a.fed_threshold:
                    a.state = "incapacitated"
                    a.incap_frame = frame
                continue

            a.fed_accumulated += self._node_fed_increment(curr, frame)
            if a.fed_accumulated >= a.fed_threshold:
                a.state = "incapacitated"
                a.incap_frame = frame
                continue

            if curr in self.exits:
                if exits_used[curr] < exit_capacity_per_frame:
                    exits_used[curr] += 1
                    a.state = "exited"
                    a.exit_frame = frame
                continue

            # Reroute logic using the fast precomputed routing tables
            did_reroute, log_data = self.equity_router.reroute_if_needed_fast(
                a, frame, self.gcn_risk_scores, self.current_fire_nodes, self.routing_tables[a.agent_type], self.rng
            )
            if did_reroute and log_data:
                self.rerouting_logs.append(log_data)
            elif not a.path or a.target_exit is None:
                # Forced initial route using the precomputed routing table
                new_path = self.equity_router.trace_path(curr, self.routing_tables[a.agent_type])
                a.path = new_path
                a.target_exit = new_path[-1] if new_path else None

            local_hazard = self._local_hazard_intensity(curr, frame)
            speed_factor = self.hazard_speed_boost if local_hazard >= self.moderate_hazard_threshold else 1.0
            
            if a.fed_accumulated >= self.fed_slowdown_threshold_2:
                speed_factor *= self.fed_slowdown_factor_2
            elif a.fed_accumulated >= self.fed_slowdown_threshold_1:
                speed_factor *= self.fed_slowdown_factor_1
            
            a.move_budget += a.speed_multiplier * self.base_speed * speed_factor
            step_count = int(a.move_budget)
            
            if step_count > 0:
                a.move_budget -= step_count
                moved = False
                for _ in range(step_count):
                    if not a.path or a.path[0] != curr:
                        break
                    if len(a.path) < 2:
                        break
                        
                    next_node = a.path[1]
                    
                    if next_node in self.current_fire_nodes:
                        a.stationary_frames += 1
                        break
                    
                    if node_incoming_counts.get(next_node, 0) >= node_capacity:
                        a.stationary_frames += 1
                        break
                        
                    node_incoming_counts[next_node] = node_incoming_counts.get(next_node, 0) + 1
                    a.previous_node = a.position
                    a.position = next_node
                    a.path = a.path[1:]
                    moved = True
                    a.stationary_frames = 0
                    
                    a.fed_accumulated += self._node_fed_increment(a.position, frame)
                    if a.fed_accumulated >= a.fed_threshold:
                        a.state = "incapacitated"
                        a.incap_frame = frame
                        break
                        
                    if a.position in self.exits:
                        if exits_used[a.position] < exit_capacity_per_frame:
                            exits_used[a.position] += 1
                            a.state = "exited"
                            a.exit_frame = frame
                        break
                if not moved:
                    a.stationary_frames += 1

        exited_count = sum(1 for a in self.agent_objs if a.state == "exited")
        active_count = sum(1 for a in self.agent_objs if a.state == "active")
        incap_count = sum(1 for a in self.agent_objs if a.state == "incapacitated")
        self.history["frame"].append(frame)
        self.history["exited"].append(exited_count)
        self.history["active"].append(active_count)
        self.history["incapacitated"].append(incap_count)

        return True

    def run(self, frames=450, exit_capacity_per_frame=20):
        if not self.agent_objs:
            return None

        self.initialize_simulation()
        
        td_total = None
        for frame in range(frames):
            has_active = self.step_frame(frame, exit_capacity_per_frame)
            if not has_active:
                td_total = frame
                break

        if td_total is None:
            remaining_active = sum(1 for a in self.agent_objs if a.state == "active")
            td_total = frames + remaining_active

        return td_total

    def run_visualized(self, frames=450, exit_capacity_per_frame=20):
        from PIL import Image
        import cv2
        from matplotlib.animation import FuncAnimation

        # 1. Initialize simulation
        self.initialize_simulation()

        # Determine Graph Bounds to map image exactly
        xs = [self.pos[n][0] for n in self.G.nodes()]
        ys = [self.pos[n][1] for n in self.G.nodes()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        target_w = int(max_x + 50)
        target_h = int(max_y + 50)
        
        # Load Image and Resize to match Graph Bounds (1:1 mapping)
        pil_img = Image.open(self.image_path).convert('L')
        self.img = np.array(pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS))
        
        # Walkable nodes for signboards mapping
        self.walkable_nodes = []
        for n in self.G.nodes():
            px, py = int(self.pos[n][0]), int(self.pos[n][1])
            if 0 <= px < self.img.shape[1] and 0 <= py < self.img.shape[0]:
                if self.img[py, px] > 200:
                    self.walkable_nodes.append(n)
        if not self.walkable_nodes:
            self.walkable_nodes = list(self.G.nodes())

        # Distribute Signboards (Lower count, maximize spread for clarity)
        all_walkable = list(self.walkable_nodes)
        self.rng.shuffle(all_walkable)
        self.arrow_nodes = []
        min_dist_sq = 120**2
        for n in all_walkable:
            if len(self.arrow_nodes) >= 300:
                break
            p = self.pos[n]
            if all((p[0]-self.pos[ex][0])**2 + (p[1]-self.pos[ex][1])**2 > min_dist_sq for ex in self.arrow_nodes):
                self.arrow_nodes.append(n)
        
        if len(self.arrow_nodes) < 300:
            remaining = [n for n in all_walkable if n not in self.arrow_nodes]
            self.arrow_nodes.extend(remaining[:300 - len(self.arrow_nodes)])

        # Initialize visual positions and visual offsets
        for a in self.agent_objs:
            a.visual_offset = (self.rng.uniform(-10, 10), self.rng.uniform(-10, 10))
            a.visual_pos = (self.pos[a.position][0] + a.visual_offset[0], self.pos[a.position][1] + a.visual_offset[1])

        # Initialize visual positions for firefighters
        for f in self.firefighters:
            f['visual_pos'] = (f['pos'][0] + f['visual_offset'][0], f['pos'][1] + f['visual_offset'][1])

        # Figure setup
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(self.img, cmap='gray', alpha=0.3)
        
        # Plot Exits
        ex_x = [self.pos[n][0] for n in self.exits]
        ex_y = [self.pos[n][1] for n in self.exits]
        ax.scatter(ex_x, ex_y, c='lime', marker='D', s=100, label='Exits', zorder=4)

        # Plot Fire Origins
        fox = [p[0] for p in self.fire_origins]
        foy = [p[1] for p in self.fire_origins]
        ax.scatter(fox, foy, c='red', marker='X', s=200, edgecolors='black', label='Fire Origin', zorder=5)

        # Fire lines (growing fire trails)
        self.fire_lines = []
        for origin in self.fire_origins:
            line, = ax.plot([], [], color='orange', alpha=0.5, solid_capstyle='round', zorder=2)
            self.fire_lines.append(line)

        # Initialize Signboards (arrows)
        ax_x = [self.pos[n][0] for n in self.arrow_nodes]
        ax_y = [self.pos[n][1] for n in self.arrow_nodes]
        self.quiver = ax.quiver(ax_x, ax_y, np.zeros(len(ax_x)), np.zeros(len(ax_x)), 
                                color='green', scale=25, width=0.003, headwidth=4, label='Signboards', zorder=3)

        # Scatter plot for agents with profile colors
        agent_colors = [a.color for a in self.agent_objs]
        initial_coords = [a.visual_pos for a in self.agent_objs]
        xs_agents = [p[0] for p in initial_coords]
        ys_agents = [p[1] for p in initial_coords]
        self.scat_agents = ax.scatter(xs_agents, ys_agents, c=agent_colors, s=15, edgecolors='white', linewidth=0.1, label='Occupants', zorder=4)

        # Scatter plot for firefighters (red squares)
        ff_coords = [f['visual_pos'] for f in self.firefighters]
        xs_ff = [p[0] for p in ff_coords]
        ys_ff = [p[1] for p in ff_coords]
        self.scat_ff = ax.scatter(xs_ff, ys_ff, c='red', marker='s', s=35, edgecolors='black', linewidth=0.5, label='Firefighters', zorder=5)

        # Title and legends
        title_text = ax.set_title("GCN-Guided Equity-Aware Evacuation Simulation", fontsize=11, fontweight='bold', pad=15)
        ax.legend(loc='upper right', framealpha=0.8, fontsize='small')
        ax.axis('off')

        # Compute initial risk scores
        self._update_gcn_scores(0)

        # Quiver refresh logic
        self.signboards = {}
        def refresh_quiver(frame):
            U, V = [], []
            colors = []
            current_offset = self.fire_vector * frame
            
            # Use precomputed able-bodied routing table for O(1) arrow lookups!
            routing_table = self.routing_tables['able_bodied']
            
            for n in self.arrow_nodes:
                p1 = np.array(self.pos[n])
                
                # Check proximity to active fires only
                min_dist_to_fire = float('inf')
                for i, origin in enumerate(self.fire_origins):
                    radius = self.fire_radii[i] if i < len(self.fire_radii) else self._fire_radius(frame)
                    if radius <= 0:
                        continue # Skip fully suppressed fires!
                    p_head = np.array(origin) + current_offset
                    dist = self.get_dist_to_segment(p1, np.array(origin), p_head)
                    if dist - radius < min_dist_to_fire:
                        min_dist_to_fire = dist - radius

                color = 'green'
                if min_dist_to_fire < 20:
                    color = 'red'
                elif min_dist_to_fire < 150:
                    color = 'yellow'
                colors.append(color)

                target_node = routing_table.get(n)
                if target_node is not None:
                    d = np.array(self.pos[target_node]) - p1
                    norm = np.linalg.norm(d)
                    if norm > 0:
                        d = d / norm
                    U.append(d[0])
                    V.append(d[1])
                else:
                    U.append(0)
                    V.append(0)
                
            self.quiver.set_UVC(U, V)
            self.quiver.set_color(colors)

        refresh_quiver(0)

        # Animation update step
        def update_ani(frame):
            # Run numerical GCN step
            self.step_frame(frame, exit_capacity_per_frame)
            
            # Update signboards every 5 frames
            if frame % 5 == 0:
                refresh_quiver(frame)
                
            # Update fire trail segments using suppressed radii
            current_offset = self.fire_vector * frame
            for i, (origin, line) in enumerate(zip(self.fire_origins, self.fire_lines)):
                radius = self.fire_radii[i] if i < len(self.fire_radii) else self._fire_radius(frame)
                if radius <= 0:
                    line.set_alpha(0.0)
                    line.set_linewidth(0.0)
                else:
                    p_head = np.array(origin) + current_offset
                    line.set_data([origin[0], p_head[0]], [origin[1], p_head[1]])
                    line.set_linewidth(radius * 0.9)
                    line.set_color('magenta' if frame % 10 < 5 else '#FF4500')
                    line.set_alpha(0.4)

            # Smooth agent visual progression
            moving_coords = []
            colors = []
            for a in self.agent_objs:
                if getattr(a, 'visually_exited', False):
                    moving_coords.append([np.nan, np.nan])
                    colors.append(a.color)
                    continue

                target_x, target_y = self.pos[a.position]
                target_x += a.visual_offset[0]
                target_y += a.visual_offset[1]
                
                curr_x, curr_y = getattr(a, 'visual_pos', (target_x, target_y))
                vec_x = target_x - curr_x
                vec_y = target_y - curr_y
                dist = np.sqrt(vec_x**2 + vec_y**2)
                
                if a.state == 'incapacitated':
                    colors.append('black')
                    a.visual_pos = (curr_x, curr_y)
                    moving_coords.append(a.visual_pos)
                elif a.state == 'exited':
                    colors.append(a.color)
                    agent_speed = 10.0 * a.speed_multiplier
                    if dist < agent_speed:
                        a.visual_pos = (target_x, target_y)
                        a.visually_exited = True
                        moving_coords.append([np.nan, np.nan])
                    else:
                        a.visual_pos = (curr_x + (vec_x / dist) * agent_speed, curr_y + (vec_y / dist) * agent_speed)
                        moving_coords.append(a.visual_pos)
                else:
                    colors.append(a.color)
                    agent_speed = 10.0 * a.speed_multiplier
                    if dist < agent_speed:
                        a.visual_pos = (target_x, target_y)
                    else:
                        a.visual_pos = (curr_x + (vec_x / dist) * agent_speed, curr_y + (vec_y / dist) * agent_speed)
                    moving_coords.append(a.visual_pos)

            self.scat_agents.set_offsets(moving_coords)
            self.scat_agents.set_facecolors(colors)
            self.scat_agents.set_edgecolors('white')

            # Smooth firefighter visual progression
            moving_ff = []
            for f in self.firefighters:
                target_x, target_y = f['pos']
                target_x += f['visual_offset'][0]
                target_y += f['visual_offset'][1]
                
                curr_x, curr_y = f.get('visual_pos', f['pos'])
                vec_x = target_x - curr_x
                vec_y = target_y - curr_y
                dist = np.sqrt(vec_x**2 + vec_y**2)
                
                speed = 8.0
                if dist < speed:
                    f['visual_pos'] = (target_x, target_y)
                else:
                    f['visual_pos'] = (curr_x + (vec_x / dist) * speed, curr_y + (vec_y / dist) * speed)
                moving_ff.append(f['visual_pos'])
            
            self.scat_ff.set_offsets(moving_ff)

            exited_count = sum(1 for a in self.agent_objs if a.state == "exited")
            incap_count = sum(1 for a in self.agent_objs if a.state == "incapacitated")
            active_count = sum(1 for a in self.agent_objs if a.state == "active")
            title_text.set_text(
                f"GCN-Guided Equity Simulation - Frame {frame}\n"
                f"Active: {active_count} | Exited: {exited_count} | Stuck: {incap_count}\n"
                f"Profiles: Able-bodied (Blue) | Elderly (Orange) | Wheelchair (Purple) | Injured (Red) | Stuck (Black)"
            )
            return self.scat_agents, self.scat_ff, self.quiver, title_text

        def frame_generator():
            frame = 0
            buffer = 0
            max_frames = frames
            while frame < max_frames:
                yield frame
                active_count = sum(1 for a in self.agent_objs if a.state == "active")
                if active_count == 0:
                    buffer += 1
                    if buffer >= 30:
                        break
                else:
                    buffer = 0
                frame += 1

        print("Saving GCN simulation animation...")
        ani = FuncAnimation(fig, update_ani, frames=frame_generator, interval=100, blit=False, save_count=frames)
        gif_path = os.path.join(self.output_dir, "equity_gcn_evacuation_sim.gif")
        print(f"Saving animation to {gif_path}...")
        ani.save(gif_path, writer='pillow', fps=10, dpi=60)
        
        # Save final snapshot
        summary_path = os.path.join(self.output_dir, "equity_gcn_resilience_summary.jpg")
        fig.savefig(summary_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        plt.close('all')
        print(f"Visual outputs saved to {self.output_dir}")

        # Compute td_total to return
        times = [a.exit_frame for a in self.agent_objs if a.exit_frame is not None] + [a.incap_frame for a in self.agent_objs if a.incap_frame is not None]
        td_total = max(times) if times else frames
        return td_total

    def save_outputs(self, td_total):
        os.makedirs(self.output_dir, exist_ok=True)
 
        total = len(self.agent_objs)
        exited = sum(1 for a in self.agent_objs if a.state == "exited")
        incapacitated = sum(1 for a in self.agent_objs if a.state == "incapacitated")
        active = sum(1 for a in self.agent_objs if a.state == "active")
 
        # Group metrics
        group_metrics = {}
        for a_type in ['able_bodied', 'elderly', 'wheelchair', 'injured']:
            group_agents = [a for a in self.agent_objs if a.agent_type == a_type]
            if not group_agents:
                continue
                
            group_exited = [a for a in group_agents if a.state == "exited"]
            group_incap = [a for a in group_agents if a.state == "incapacitated"]
            
            evac_times = [a.exit_frame for a in group_exited if a.exit_frame is not None]
            avg_evac_time = np.mean(evac_times) if evac_times else float('inf')
            
            feds = [a.fed_accumulated for a in group_agents]
            peak_fed = np.max(feds) if feds else 0.0
            
            incap_rate = len(group_incap) / len(group_agents)
            
            group_metrics[a_type] = {
                "avg_evac_time": float(avg_evac_time) if avg_evac_time != float('inf') else None,
                "peak_fed": float(peak_fed),
                "incap_rate": float(incap_rate)
            }
 
        # Equity Gap Score
        times = [m["avg_evac_time"] for m in group_metrics.values() if m["avg_evac_time"] is not None]
        equity_gap = float(np.std(times)) if len(times) > 1 else 0.0
        
        resilience_score = (exited / total) * 100.0 - (equity_gap * 0.1)
 
        report = {
            "feature": "GCN-Guided Equity-Aware Simulation",
            "use_gcn": self.use_gcn,
            "td_total": int(td_total),
            "total_agents": int(total),
            "exited_agents": int(exited),
            "incapacitated_agents": int(incapacitated),
            "active_agents": int(active),
            "equity_gap_score": equity_gap,
            "overall_resilience_score": float(resilience_score),
            "group_metrics": group_metrics
        }
 
        report_path = os.path.join(self.output_dir, f"equity_gcn_report{'_baseline' if not self.use_gcn else ''}.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
 
        # Plot Group Survival Curves
        plt.figure(figsize=(10, 6))
        for a_type in group_metrics.keys():
            group_agents = [a for a in self.agent_objs if a.agent_type == a_type]
            frames_arr = np.array(self.history["frame"])
            survival = []
            for fr in frames_arr:
                surv_count = sum(1 for a in group_agents if a.incap_frame is None or a.incap_frame > fr)
                survival.append(surv_count / len(group_agents))
            plt.plot(frames_arr, survival, label=a_type)
            
        plt.title("Survival Curves by Agent Type")
        plt.xlabel("Frame")
        plt.ylabel("Survival Proportion")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(self.output_dir, f"survival_curves{'_baseline' if not self.use_gcn else ''}.png"))
        plt.close()
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--baseline", action="store_true", help="Run without GCN (baseline Dijkstra)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--visualize", action="store_true", help="Generate evacuation simulation GIF")
    parser.add_argument("--agent_count", type=int, default=500, help="Number of agents")
    args = parser.parse_args()
 
    # Set global seeds so every run with a different --seed is truly different
    import random as _random
    _random.seed(args.seed)
    import numpy as _np
    _np.random.seed(args.seed)
 
    sim = EquityGCNSim(args.graph_path, args.image_path, args.output_dir,
                       seed=args.seed, use_gcn=not args.baseline)
    sim.spawn_fire(count=2)
    sim.spawn_agents(count=args.agent_count)
    
    if args.visualize:
        td = sim.run_visualized(frames=450)
    else:
        td = sim.run(frames=450)
        
    sim.save_outputs(td)
    print(f"Simulation completed. Td={td}")
