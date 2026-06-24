import cv2
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import random
import json
import os
import argparse

class FirefighterSim:
    def __init__(self, graph_path, image_path, max_dim=1200):
        self.graph_path = graph_path
        self.image_path = image_path
        self.max_dim = max_dim
        
        self.G = nx.Graph()
        self.img = None
        self.scale = 1.0
        self.pos = {} 
        
        self.agents = [] 
        self.firefighters = []
        self.fire_nodes = set()
        self.fire_origins = [] 
        self.fire_radii = [] 
        self.fire_vector = np.array([1.5, 0.3]) # Default spread from balanced
        self.fire_radius = 35.0 # Reduced pixel units for smaller fire region
        self.permanently_unsafe_nodes = set()
        self.exits = []
        self.signboards = {} 
        self.arrow_nodes = []
        
        self.history = {'time': [], 'exited': [], 'active': []}
        self.heatmap_grid = None 

        self.load_data()
        
    def load_data(self):
        # 1. Load Graph FIRST to determine bounds
        with open(self.graph_path, 'r') as f:
            data = json.load(f)
            
        xs, ys = [], []
        for n in data['nodes']:
            nid = n['id']
            y, x = n['y'], n['x']
            self.G.add_node(nid, y=y, x=x)
            if 'type' in n:
                self.G.nodes[nid]['type'] = n['type']
            self.pos[nid] = (x, y)
            xs.append(x); ys.append(y)
            
        for e in data['edges']:
            u, v = e['source'], e['target']
            w_val = e['weight']
            self.G.add_edge(u, v, weight=w_val)
            
        # Guarantee 100% connectivity so no signboard or agent is ever mathematically stuck
        largest_cc = max(nx.connected_components(self.G), key=len)
        self.G = self.G.subgraph(largest_cc).copy()
        
        # Determine Graph Bounds
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        graph_w = max_x - min_x
        graph_h = max_y - min_y
        
        # 2. Load Image and Resize to match Graph Bounds (1:1 mapping)
        # We resize the image to exactly (max_x + margin, max_y + margin)
        # to ensure the coordinates map directly to pixels.
        target_w = int(max_x + 50) # Small buffer
        target_h = int(max_y + 50)
        
        pil_img = Image.open(self.image_path).convert('L')
        # Resize to match predicted coordinate space
        self.img = np.array(pil_img.resize((target_w, target_h), Image.Resampling.LANCZOS))
        self.heatmap_grid = np.zeros_like(self.img, dtype=np.float32)
        
        # 3. Filter for strictly walkable nodes (Inside white area of building)
        self.walkable_nodes = []
        for n in self.G.nodes():
            px, py = int(self.pos[n][0]), int(self.pos[n][1])
            if 0 <= px < self.img.shape[1] and 0 <= py < self.img.shape[0]:
                # In these mall maps, walkable is bright (white/light gray)
                if self.img[py, px] > 210: 
                    self.walkable_nodes.append(n)
        
        # Identify Exits
        explicit_exits = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'exit']
        if explicit_exits:
            self.exits = explicit_exits
        else:
            # Robust heuristic: Dead-ends at the graph boundary
            raw_exits = [n for n, d in self.G.degree() if d == 1]
            margin = 0.05
            for n in raw_exits:
                x, y = self.pos[n]
                if (x < min_x + graph_w*margin or x > max_x - graph_w*margin or 
                    y < min_y + graph_h*margin or y > max_y - graph_h*margin):
                    self.exits.append(n)
        
        if not self.exits:
            self.exits = [n for n, d in self.G.degree() if d == 1]
            
        # Define 'internal_nodes' for spawning and signboards
        self.internal_nodes = [n for n in self.walkable_nodes if n not in self.exits]
        if not self.internal_nodes:
            self.internal_nodes = [n for n in self.G.nodes() if n not in self.exits]

    def spawn_fire(self, count=2):
        candidates = [n for n in self.G.nodes() if n not in self.exits]
        if not candidates: candidates = list(self.G.nodes())
        picks = random.sample(candidates, min(count, len(candidates)))
        for n in picks:
            self.fire_nodes.add(n)
            self.fire_origins.append(np.array(self.pos[n]))
            self.fire_radii.append(self.fire_radius)

    def _get_fire_affected_nodes(self, frame):
        if not self.fire_origins: return set()
        current_offset = self.fire_vector * frame
        affected = set()
        for i, origin in enumerate(self.fire_origins):
            radius = self.fire_radii[i]
            if radius <= 0: continue # Fire is dead, no longer affects anything
            
            p_start = origin
            p_head = origin + current_offset
            for n in self.G.nodes():
                p_n = np.array(self.pos[n])
                if self.get_dist_to_segment(p_n, p_start, p_head) < radius:
                    affected.add(n)
        return affected

    def _update_permanent_fire_zones(self, frame):
        currently_affected = self._get_fire_affected_nodes(frame)
        newly_unsafe = currently_affected - self.permanently_unsafe_nodes
        if newly_unsafe:
            self.permanently_unsafe_nodes.update(newly_unsafe)
        return newly_unsafe

    def spawn_agents(self, count=1000):
        all_nodes = list(self.G.nodes())
        spawn_nodes = [n for n in all_nodes if n not in self.exits]
        spawn_locs = random.choices(spawn_nodes, k=count)
        
        for i, start_node in enumerate(spawn_locs):
            self.agents.append({
                'id': i,
                'curr_node': start_node,
                'next_node': None, 
                'path': [], 
                'pos': self.pos[start_node], 
                'visual_offset': (random.uniform(-10, 10), random.uniform(-10, 10)), 
                'speed_factor': random.uniform(0.8, 1.2),
                'state': 'active',
                'target_exit': None
            })

    def spawn_firefighters(self, count=20):
        if not self.exits: return
        # Distribute across different exits
        exit_list = list(self.exits)
        for i in range(count):
            start_node = exit_list[i % len(exit_list)]
            self.firefighters.append({
                'id': i,
                'curr_node': start_node,
                'next_node': None,
                'path': [],
                'pos': self.pos[start_node],
                'visual_offset': (random.uniform(-5, 5), random.uniform(-5, 5)),
                'state': 'active'
            })

    def get_dist_to_segment(self, p, p_start, p_head):
        # Distance to segment p_start -> p_head
        v = p_head - p_start
        w = p - p_start
        l2 = np.sum(v**2)
        if l2 == 0:
            return np.linalg.norm(p - p_start)
        t = max(0, min(1, np.dot(w, v) / l2))
        projection = p_start + t * v
        return np.linalg.norm(p - projection)

    def update_edge_weights(self):
        """Match the balanced simulation's strong congestion penalty."""
        alpha = 50.0
        for u, v, d in self.G.edges(data=True):
            if 'base_weight' not in d: d['base_weight'] = d.get('weight', 1.0)
            d['weight'] = d['base_weight']
        edge_counts = {}
        for agent in self.agents:
            if agent['state'] == 'active' and agent['next_node'] is not None:
                u, v = sorted((agent['curr_node'], agent['next_node']))
                edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1
        for (u, v), count in edge_counts.items():
            if self.G.has_edge(u, v):
                base = self.G[u][v]['base_weight']
                self.G[u][v]['weight'] = base * (1 + alpha * (count / 5.0))

    def compute_navigation_field(self):
        """Strictly synced with simulation_balanced.py logic."""
        G_safe = self.G.copy()
        if hasattr(self, 'permanently_unsafe_nodes') and self.permanently_unsafe_nodes:
            G_safe.remove_nodes_from(self.permanently_unsafe_nodes)
        
        curr_frame = getattr(self, 'current_frame', 0)
        prediction_horizon = 60
        current_offset = self.fire_vector * curr_frame
        future_offset = self.fire_vector * (curr_frame + prediction_horizon)
        future_radius_growth = 0.1 * prediction_horizon

        if self.fire_origins:
            danger_nodes = set()
            predictive_danger_nodes = set()
            for i, origin in enumerate(self.fire_origins):
                radius = self.fire_radii[i]
                if radius <= 0: continue # Disregard completely extinguished fires
                
                p_start = origin
                p_head_curr = origin + current_offset
                p_head_future = origin + future_offset
                future_radius = radius + future_radius_growth
                
                for n in G_safe.nodes():
                    p_n = np.array(self.pos[n])
                    dist_curr = self.get_dist_to_segment(p_n, p_start, p_head_curr)
                    if dist_curr < radius:
                        danger_nodes.add(n)
                        continue
                    dist_future = self.get_dist_to_segment(p_n, p_start, p_head_future)
                    if dist_future < (future_radius + 20):
                        predictive_danger_nodes.add(n)
            
            G_safe.remove_nodes_from(danger_nodes)
            for n in predictive_danger_nodes:
                if n in G_safe:
                    for u, v, d in G_safe.edges(n, data=True):
                        d['weight'] = d.get('weight', 1.0) * 10.0

        safe_exits = [e for e in self.exits if e in G_safe]
        if not safe_exits:
            for a in self.agents:
                if a['state'] == 'active': a['path'] = []
            self.signboards = {}
            return

        # --- TWO-STAGE EXIT BALANCING ---
        exit_loads = {e: 0 for e in safe_exits}
        for a in self.agents:
            t = a.get('target_exit')
            if a['state'] == 'active' and t in exit_loads:
                exit_loads[t] += 1
        
        SUPER_EXIT = 'SUPER_EXIT'
        G_safe.add_node(SUPER_EXIT)
        alpha = 15.0 # Stable load penalty
        for e in safe_exits:
            penalty = exit_loads[e] * alpha
            G_safe.add_edge(SUPER_EXIT, e, weight=penalty)
            
        _, all_paths = nx.single_source_dijkstra(G_safe, SUPER_EXIT, weight='weight')
        
        self.signboards = {}
        for a in self.agents:
            if a['state'] == 'active':
                curr = a['curr_node']
                if curr in all_paths:
                    p2curr = all_paths[curr]
                    if len(p2curr) > 1:
                        a['target_exit'] = p2curr[1]
                        rev_path = list(reversed(p2curr))
                        if rev_path[-1] == SUPER_EXIT: rev_path.pop()
                        # Stability: only update path when agent reaches a node
                        if not a['path'] or a['next_node'] is None:
                            a['path'] = rev_path
                    else: a['path'] = []
                else: a['path'] = []

        # Sync Signboards with the same field
        for n in self.arrow_nodes:
            if n in all_paths and n != SUPER_EXIT:
                p_seg = all_paths[n]
                if len(p_seg) > 2: self.signboards[n] = p_seg[-2]
                else: self.signboards[n] = None
            else: self.signboards[n] = None

        # 2. Firefighter Navigation (Remain independent logic)
        G_ff = self.G.copy()
        fire_heads = []
        for i, origin in enumerate(self.fire_origins):
            if i < len(self.fire_radii) and self.fire_radii[i] > 0:
                fire_heads.append(origin + self.fire_vector * curr_frame)
        fire_node_targets = []
        for head in fire_heads:
            target_node = min(G_ff.nodes(), key=lambda n: np.linalg.norm(np.array(self.pos[n]) - head))
            if target_node: fire_node_targets.append(target_node)
        if fire_node_targets:
            SUPER_FIRE = 'SUPER_FIRE'
            G_ff.add_node(SUPER_FIRE)
            for ft in fire_node_targets:
                G_ff.add_edge(SUPER_FIRE, ft, weight=1.0)
            _, ff_paths = nx.single_source_dijkstra(G_ff, SUPER_FIRE, weight='weight')
            for ff in self.firefighters:
                if ff['curr_node'] in ff_paths:
                    path = ff_paths[ff['curr_node']]
                    if len(path) > 1:
                        ff['path'] = list(reversed(path))[:-1]

    def _refresh_quiver(self, current_frame):
        """Helper to update the quiver arrows visually with dynamic colors."""
        if hasattr(self, 'quiver'):
            U, V = [], []
            colors = []
            current_offset = self.fire_vector * current_frame
            
            for n in self.arrow_nodes:
                p1 = np.array(self.pos[n])
                
                # Check proximity to fire for dynamic coloring
                min_dist_to_fire = float('inf')
                for i, origin in enumerate(self.fire_origins):
                    radius = self.fire_radii[i]
                    if radius <= 0: continue # Ignore dead fires
                    p_head = origin + current_offset
                    dist = self.get_dist_to_segment(p1, origin, p_head)
                    
                    # effective radius adjustment to match logic in danger zone
                    if dist - radius < min_dist_to_fire:
                        min_dist_to_fire = dist - radius

                # Default safe color
                color = 'green'
                if min_dist_to_fire < 20:   # Inside or touching fire zone
                    color = 'red'
                elif min_dist_to_fire < 150: # Caution zone around fire
                    color = 'yellow'
                    
                colors.append(color)

                if n in self.signboards and self.signboards[n]:
                    d = np.array(self.pos[self.signboards[n]]) - p1
                    norm = np.linalg.norm(d)
                    if norm > 0: d = d / norm
                    U.append(d[0]); V.append(d[1])
                else: U.append(0); V.append(0)
                
            self.quiver.set_UVC(U, V)
            self.quiver.set_color(colors)

    def update(self, frame):
        self.current_frame = frame
        current_offset = self.fire_vector * frame
        
        # 1. Fire Suppression & Trail Compression
        active_ff_near_fire = [0] * len(self.fire_origins)
        suppression_radius = 60.0 
        
        for ff in self.firefighters:
            p_ff = np.array(ff['pos'])
            for i, origin in enumerate(self.fire_origins):
                # Check distance to EVERYTHING between origin and current head
                p_head = origin + current_offset
                dist = self.get_dist_to_segment(p_ff, origin, p_head)
                if dist < suppression_radius:
                    active_ff_near_fire[i] += 1
        
        for i in range(len(self.fire_radii)):
            if self.fire_radii[i] <= 0:
                self.fire_radii[i] = 0 # Lock it at 0 to completely hide the line
                continue
                
            # Suppression shrinks the fire radius (trail width)
            suppression = 1.2 * active_ff_near_fire[i] # Increased effectiveness
            growth = 0.15 if suppression == 0 else -suppression
            self.fire_radii[i] = max(0, self.fire_radii[i] + growth) # Let it hit 0
            
        # 2. Navigation Update
        self._update_permanent_fire_zones(frame)

        if frame % 5 == 0:
            self.update_edge_weights()
            self.compute_navigation_field()
            self._refresh_quiver(frame)

        # 3. Move Agents
        moving_evac = []
        speed = 10.0
        for a in self.agents:
            if a['state'] != 'active':
                continue

            curr = a['curr_node']
            if curr in self.permanently_unsafe_nodes:
                a['path'] = []
                a['next_node'] = None
                a['target_exit'] = None
                moving_evac.append(np.array(a['pos']) + np.array(a['visual_offset']))
                continue
            if curr in self.exits:
                a['state'] = 'exited'
                continue

            if a['next_node'] is None:
                if len(a['path']) > 1:
                    if a['path'][0] == curr:
                        a['next_node'] = a['path'][1]
                    else:
                        try:
                            idx = a['path'].index(curr)
                            if idx + 1 < len(a['path']):
                                a['next_node'] = a['path'][idx + 1]
                        except ValueError:
                            pass

            target = a['next_node']
            if target is None:
                moving_evac.append(np.array(a['pos']) + np.array(a['visual_offset']))
                continue

            if (
                target in self.permanently_unsafe_nodes
                or curr in self.permanently_unsafe_nodes
                or not self.G.has_node(target)
                or not self.G.has_edge(curr, target)
            ):
                a['next_node'] = None
                moving_evac.append(np.array(a['pos']) + np.array(a['visual_offset']))
                continue
            
            target_pos = np.array(self.pos[target])
            curr_pos = np.array(a['pos'])
            vec = target_pos - curr_pos
            dist = np.linalg.norm(vec)
            agent_speed = speed * a['speed_factor']
            
            if dist < agent_speed:
                a['pos'] = tuple(target_pos)
                a['curr_node'] = target
                a['next_node'] = None
            else:
                a['pos'] = tuple(curr_pos + (vec / dist) * agent_speed)
            
            moving_evac.append(np.array(a['pos']) + np.array(a['visual_offset']))
            
        # 4. Move Firefighters
        moving_ff = []
        for f in self.firefighters:
            if not f['next_node'] or f['curr_node'] == f['next_node']:
                if len(f['path']) > 1: f['next_node'] = f['path'][1]
            
            if f['next_node']:
                target_pos = np.array(self.pos[f['next_node']])
                curr_pos = np.array(f['pos'])
                dist = np.linalg.norm(target_pos - curr_pos)
                speed = 8.0 
                if dist < speed:
                    f['pos'] = tuple(target_pos); f['curr_node'] = f['next_node']; f['next_node'] = None
                else:
                    f['pos'] = tuple(curr_pos + (target_pos - curr_pos)/dist * speed)
            moving_ff.append(np.array(f['pos']) + np.array(f['visual_offset']))

        # Update visuals
        if moving_evac: self.scat_evac.set_offsets(moving_evac)
        else: self.scat_evac.set_offsets(np.empty((0, 2)))
        
        if moving_ff: self.scat_ff.set_offsets(moving_ff)
        else: self.scat_ff.set_offsets(np.empty((0, 2)))
        
        # Fire Trail Visuals (Colored Safety-Restricted Region)
        for i, (origin, radius, line) in enumerate(zip(self.fire_origins, self.fire_radii, self.fire_lines)):
            if radius <= 0:
                line.set_alpha(0) # Completely remove/hide the line when suppressed
                continue
            
            p_head = origin + current_offset
            line.set_data([origin[0], p_head[0]], [origin[1], p_head[1]])
            line.set_linewidth(radius * 0.9) # Reduced thickness to make spread smaller and clearer
            line.set_color('magenta' if frame % 10 < 5 else '#FF4500') # Vibrant Orange-Red
            line.set_alpha(0.5)

        exited = sum(1 for a in self.agents if a['state'] == 'exited')
        self.title_text.set_text(f"Fire Simulation - Frame {frame} | Exited: {exited}/{len(self.agents)} | Safety Active")
        return self.scat_evac, self.scat_ff, self.quiver, self.title_text

    def frame_generator(self):
        frame = 0
        buffer = 0
        max_frames = 1500 # Hard cap to prevent infinite loop
        while frame < max_frames:
            yield frame
            
            exited = sum(1 for a in self.agents if a['state'] == 'exited')
            active_fires = sum(1 for r in self.fire_radii if r > 0)
            
            if exited == len(self.agents) and active_fires == 0:
                buffer += 1
                if buffer >= 30:
                    break
            else:
                buffer = 0
            frame += 1

    def run(self, output_dir="output"):
        os.makedirs(output_dir, exist_ok=True)
        self.spawn_fire(count=2) # Enforce exactly 2 fires across all datasets
        self._update_permanent_fire_zones(frame=0)
        
        # 1. Distribute Signboards (Lower count, maximize spread for clarity)
        all_walkable = list(self.walkable_nodes)
        random.shuffle(all_walkable)
        self.arrow_nodes = []
        min_dist_sq = 120**2 # Wider spacing
        for n in all_walkable:
            if len(self.arrow_nodes) >= 300: break # Reduced to 300 for clarity
            p = self.pos[n]
            if all((p[0]-self.pos[ex][0])**2 + (p[1]-self.pos[ex][1])**2 > min_dist_sq for ex in self.arrow_nodes):
                self.arrow_nodes.append(n)
        
        # Fill to 300 if spacing was too restrictive
        if len(self.arrow_nodes) < 300:
            remaining = [n for n in all_walkable if n not in self.arrow_nodes]
            self.arrow_nodes.extend(remaining[:300 - len(self.arrow_nodes)])
        
        # 2. Spawn Everyone
        # Using walkable_nodes directly for uniform spread across the mall
        self.spawn_agents(count=1000)
        self.spawn_firefighters(count=25)
        
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.imshow(self.img, cmap='gray', alpha=0.3)
        
        # Unified Signboard Visual (Orange Only)
        ax_x = [self.pos[n][0] for n in self.arrow_nodes]
        ax_y = [self.pos[n][1] for n in self.arrow_nodes]
        
        self.quiver = self.ax.quiver(ax_x, ax_y, np.zeros(len(ax_x)), np.zeros(len(ax_x)), 
                                         color='green', scale=25, width=0.003, headwidth=4, label='Signboards')
        
        self.compute_navigation_field()
        self._refresh_quiver(0)
        
        self.scat_evac = self.ax.scatter([], [], c='blue', s=15, edgecolors='white', linewidth=0.1, label='Occupants')
        self.scat_ff = self.ax.scatter([], [], c='red', s=30, marker='s', edgecolors='black', label='Firefighters')
        
        # Fire Zone Markers (Initial Origins)
        fox = [p[0] for p in self.fire_origins]
        foy = [p[1] for p in self.fire_origins]
        self.ax.scatter(fox, foy, c='red', marker='X', s=200, edgecolors='black', label='Fire Origin', zorder=5)
        
        self.fire_lines = []
        for i, origin in enumerate(self.fire_origins):
            # Represent fire as a thick colored segment (trail)
            line, = self.ax.plot([], [], color='orange', alpha=0.5, solid_capstyle='round')
            self.fire_lines.append(line)
            
        # Markers for Exits
        ex_x = [self.pos[n][0] for n in self.exits]
        ex_y = [self.pos[n][1] for n in self.exits]
        self.ax.scatter(ex_x, ex_y, c='lime', marker='D', s=100, label='Exits')

        self.title_text = self.ax.set_title("Dynamic Trail & Safety Guidance Simulation")
        self.ax.legend(loc='upper right', framealpha=0.8, fontsize='small')
        self.ax.axis('off')
        
        print("Saving animation...")
        ani = FuncAnimation(self.fig, self.update, frames=self.frame_generator, interval=100, blit=False, save_count=1500)
        gif_path = os.path.join(output_dir, "firefighter_evacuation_sim.gif")
        print(f"Saving animation to {gif_path}...")
        ani.save(gif_path, writer='pillow', fps=10, dpi=60) # Lower DPI to avoid memory/quantization issues
        
        # Save a final snapshot for summary directly from the finished canvas
        summary_path = os.path.join(output_dir, "firefighter_resilience_summary.jpg")
        self.fig.savefig(summary_path, dpi=100, bbox_inches='tight')
        plt.close(self.fig)
        plt.close('all')
        print(f"Outputs saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()
    sim = FirefighterSim(args.graph_path, args.image_path)
    sim.run(output_dir=args.output_dir)
