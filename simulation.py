import cv2
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from PIL import Image
import random
import heapq
import json
import os
import argparse

class EvacuationSim:
    def __init__(self, graph_path, image_path, max_dim=2000):
        self.graph_path = graph_path
        self.image_path = image_path
        self.max_dim = max_dim
        
        self.G = nx.Graph()
        self.img = None
        self.scale = 1.0
        self.pos = {} # Node positions (y, x)
        
        self.agents = [] # List of dicts: {id, current_node, target_node, path, state, pos_float}
        self.fire_nodes = set()
        self.fire_origins = [] # (x, y) coordinates
        self.fire_vector = np.array([1.5, 0.3]) # Default spread direction (px/frame)
        self.fire_radius = 50.0 # Pixel units
        self.exits = []
        self.signboards = {} # node_id -> target_neighbor_id
        
        # Metrics & Heatmap
        self.history = {'time': [], 'exited': [], 'active': []}
        self.heatmap_grid = None 

        self.load_data()
        
    def load_data(self):
        print("Loading graph and image...")
        # Load Image
        pil_img = Image.open(self.image_path).convert('L')
        w, h = pil_img.size
        if max(w, h) > self.max_dim:
            self.scale = self.max_dim / max(w, h)
            nw, nh = int(w * self.scale), int(h * self.scale)
            pil_img = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
        self.img = np.array(pil_img)
        self.heatmap_grid = np.zeros_like(self.img, dtype=np.float32)
        
        # Load Graph
        with open(self.graph_path, 'r') as f:
            data = json.load(f)
            
        for n in data['nodes']:
            # id is "y,x" string
            nid = n['id']
            y, x = n['y'], n['x']
            self.G.add_node(nid, y=y, x=x)
            if 'type' in n:
                self.G.nodes[nid]['type'] = n['type']
            self.pos[nid] = (x, y) # plotting uses (x, y)
            
        for e in data['edges']:
            u, v = e['source'], e['target']
            w_val = e['weight']
            self.G.add_edge(u, v, weight=w_val)
            
        print(f"Graph loaded: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.")
        
        # Identify Exits
        # Priority 1: Check for explicit 'type=exit' from graph data
        explicit_exits = [n for n, d in self.G.nodes(data=True) if d.get('type') == 'exit']
        
        if explicit_exits:
            print(f"Using {len(explicit_exits)} explicit exits found in graph (Green Markers).")
            self.exits = explicit_exits
            # Skip heuristic checks if explicit exits are found
            return

        print("No explicit exits found in graph. Falling back to heuristic detection.")

        # Let's find nodes with degree 1
        raw_exits = [n for n, d in self.G.degree() if d == 1]
        
        # Filter exits to be near the GRAPH borders (not just image borders)
        # This handles images with whitespace/padding.
        xs = [self.G.nodes[n]['x'] for n in self.G.nodes]
        ys = [self.G.nodes[n]['y'] for n in self.G.nodes]
        
        if not xs or not ys:
            return

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w, h = max_x - min_x, max_y - min_y
        
        margin_ratio = 0.02 # 2% of graph dimension
        margin_x = w * margin_ratio
        margin_y = h * margin_ratio
        
        real_exits = []
        for n in raw_exits:
            y, x = self.G.nodes[n]['y'], self.G.nodes[n]['x']
            # Check if node is at the extreme edges of the graph
            if (x < min_x + margin_x or x > max_x - margin_x or 
                y < min_y + margin_y or y > max_y - margin_y):
                real_exits.append(n)
        
        if real_exits:
            # New Validation: Check for walls (black pixels) between node and image boundary
            print("Validating exits with ray-casting...")
            final_exits = []
            
            # Threshold image for wall detection (Black=Wall, White=Space)
            # Standard otsu or simple <128
            _, binary_img = cv2.threshold(self.img, 128, 255, cv2.THRESH_BINARY)
            
            H, W = binary_img.shape
            
            for n in real_exits:
                y, x = int(self.G.nodes[n]['y']), int(self.G.nodes[n]['x'])
                
                # Determine direction to nearest border
                dists = [x, W-x, y, H-y] # Left, Right, Top, Bottom
                min_dist = min(dists)
                
                # Sample points along the ray to the nearest border
                path_blocked = False
                
                # Define ray end-point
                if min_dist == x: # Left
                    ray_end = (0, y)
                elif min_dist == W-x: # Right
                    ray_end = (W-1, y)
                elif min_dist == y: # Top
                    ray_end = (x, 0)
                else: # Bottom
                    ray_end = (x, H-1)
                
                # Brensenham or simple sampling
                # We can just check the line using cv2 line iterator or simple loop
                # Simplest: Check 10 points along the line
                # Actually, walls are thin. We need to check every pixel.
                
                x0, y0 = x, y
                x1, y1 = ray_end
                
                num_points = int(max(abs(x1-x0), abs(y1-y0)))
                if num_points > 0:
                    xs = np.linspace(x0, x1, num_points+1).astype(int)
                    ys = np.linspace(y0, y1, num_points+1).astype(int)
                    
                    # Check for black pixels (<10 intensity)
                    # Ignore the first few pixels (node itself might be near wall)
                    margin_skip = 5 
                    
                    for i in range(margin_skip, len(xs)):
                        px = xs[i]
                        py = ys[i]
                        if 0 <= px < W and 0 <= py < H:
                            if binary_img[py, px] < 50: # Dark pixel = Wall
                                path_blocked = True
                                break
                
                if not path_blocked:
                    final_exits.append(n)
            
            if final_exits:
                self.exits = final_exits
                print(f"Refined exits from {len(real_exits)} to {len(self.exits)} after wall check.")
            else:
                print("Warning: Wall check removed all exits! Fallback to proximity-based exits.")
                self.exits = real_exits
        else:
            print("Warning: No exits found at graph borders! Using all dead-ends as fallback (likely to have false positives).")
            self.exits = raw_exits 
            
        print(f"Identified {len(self.exits)} exits.")

    def spawn_fire(self, count=1):
        all_nodes = list(self.G.nodes())
        if not all_nodes: return
        
        # Pick random nodes for fire
        # Avoid exits
        candidates = [n for n in all_nodes if n not in self.exits]
        if not candidates: candidates = all_nodes
        
        for _ in range(count):
            fire_node = random.choice(candidates)
            self.fire_nodes.add(fire_node)
            self.fire_origins.append(self.pos[fire_node])
            print(f"Fire started at {fire_node} with directional spread {self.fire_vector}")
            
    def spawn_agents(self, count=500):
        all_nodes = list(self.G.nodes())
        candidates = [n for n in all_nodes if n not in self.fire_nodes and n not in self.exits]
        
        if not candidates: return

        # Spread uniformly: shuffle candidates and pick sequentially
        # If count > len(candidates), loop around
        
        spawn_locs = []
        full_cycles = count // len(candidates)
        remainder = count % len(candidates)
        
        possible_locs = list(candidates) # Copy
        
        # Add full cycles
        for _ in range(full_cycles):
            random.shuffle(possible_locs)
            spawn_locs.extend(possible_locs)
            
        # Add remainder
        if remainder > 0:
            random.shuffle(possible_locs)
            spawn_locs.extend(possible_locs[:remainder])
            
        print(f"Spawning {len(spawn_locs)} agents uniformly across {len(candidates)} nodes.")

        for i, start_node in enumerate(spawn_locs):
            # ... jitter and speed remains same ...
            jx = random.uniform(-12, 12)
            jy = random.uniform(-12, 12)
            speed_factor = random.uniform(0.6, 1.4)
            
            self.agents.append({
                'id': i,
                'curr_node': start_node,
                'next_node': None, 
                'path': [], # Will be filled by compute_navigation_field
                'pos': self.pos[start_node], 
                'visual_offset': (jx, jy), 
                'speed_factor': speed_factor,
                'state': 'active', 
                'color': 'blue' 
            })
        
        # Initial path calculation
        self.compute_navigation_field()
            
    def update_edge_weights(self):
        """
        Updates edge weights.
        High penalty for congestion to force rerouting.
        """
        alpha = 50.0 # Strongly penalize congestion to force rerouting
        
        # Reset to base weights
        for u, v, d in self.G.edges(data=True):
            if 'base_weight' not in d:
                d['base_weight'] = d.get('weight', 1.0)
            d['weight'] = d['base_weight']
            
        edge_counts = {}
        for agent in self.agents:
            if agent['state'] == 'active' and agent['next_node'] is not None:
                u = agent['curr_node']
                v = agent['next_node']
                edge = tuple(sorted((u, v)))
                edge_counts[edge] = edge_counts.get(edge, 0) + 1
        
        for (u, v), count in edge_counts.items():
            if self.G.has_edge(u, v):
                base = self.G[u][v]['base_weight']
                # Non-linear penalty? 
                self.G[u][v]['weight'] = base * (1 + alpha * (count / 5.0)) # Normalize count a bit

    def compute_navigation_field(self):
        G_safe = self.G.copy()
        
        # 2. Fire Penalty (Current and Predictive)
        # Use frame info if available (we might need to pass it or track it)
        # For simplicity, let's assume we are at frame `self.current_frame`
        curr_frame = getattr(self, 'current_frame', 0)
        prediction_horizon = 60 # Look 60 frames into the future
        
        current_offset = self.fire_vector * curr_frame
        future_offset = self.fire_vector * (curr_frame + prediction_horizon)
        
        future_radius = self.fire_radius + (0.1 * prediction_horizon)

        if self.fire_origins:
            danger_nodes = set()
            predictive_danger_nodes = set()
            
            origins = np.array(self.fire_origins)
            
            for n in G_safe.nodes():
                p = np.array(self.pos[n])
                
                # Check current danger
                dists_curr = np.linalg.norm((origins + current_offset) - p, axis=1)
                if np.min(dists_curr) < self.fire_radius:
                    danger_nodes.add(n)
                    continue # Already in fire
                
                # Check predictive danger (future path)
                dists_future = np.linalg.norm((origins + future_offset) - p, axis=1)
                if np.min(dists_future) < future_radius:
                    predictive_danger_nodes.add(n)
            
            # Remove currently burning nodes
            G_safe.remove_nodes_from(danger_nodes)
            
            # Heavily penalize predictive danger nodes instead of removing (keep path open if necessary)
            for n in predictive_danger_nodes:
                for u, v, d in G_safe.edges(n, data=True):
                    d['weight'] *= 10.0 # Predictive penalty
        
        safe_exits = [e for e in self.exits if e in G_safe]
        
        if not safe_exits:
            # Clear paths if no safe exit
            for agent in self.agents:
                if agent['state'] == 'active':
                    agent['path'] = []
            self.signboards = {}
            return

        try:
            # 1. Update individual agent paths
            for agent in self.agents:
                if agent['state'] != 'active':
                    continue
                
                try:
                    # Find shortest path to any exit from agent's current node
                    _, path = nx.multi_source_dijkstra(G_safe, safe_exits, agent['curr_node'], weight='weight')
                    agent['path'] = path # Path is a list of nodes: [curr, ..., exit]
                except nx.NetworkXNoPath:
                    agent['path'] = []

            # 2. Update global signboards (for visualization quiver)
            # Find shortest paths from all nodes in G_safe to any exit
            _, all_paths = nx.multi_source_dijkstra(G_safe, safe_exits, weight='weight')
            
            for n, path in all_paths.items():
                if len(path) > 1:
                     self.signboards[n] = path[-2] if path[0] in safe_exits else path[1]
                else:
                    self.signboards[n] = None
                    
            # Fix: Dijkstra multi-source returns paths *from* sources *to* targets? 
            # Actually nx.multi_source_dijkstra(G, sources) returns paths FROM sources TO all other nodes.
            # So path[1] is the NEXT node from n towards the nearest source (exit).
            # Let's adjust for clarity.
            for n, path in all_paths.items():
                if len(path) > 1:
                    # path is [n, next, ..., exit]
                    self.signboards[n] = path[1]
                else:
                    self.signboards[n] = None

        except Exception as e:
            # print(f"Pathfinding error: {e}")
            pass

    def update(self, frame):
        # 1. Dynamic Fire Spread
        # Increase fire radius slightly every frame
        self.fire_radius += 0.1 # Grow slowly
        
        # Update Navigation Field 
        self.current_frame = frame
        if frame % 5 == 0: 
            self.update_edge_weights()
            self.compute_navigation_field()
            
            # Update Arrows (Signboards)
            if hasattr(self, 'quiver'):
                U, V = [], []
                for n in self.arrow_nodes:
                    if n in self.signboards and self.signboards[n] is not None:
                        target = self.signboards[n]
                        p1 = np.array(self.pos[n])
                        p2 = np.array(self.pos[target])
                        d = p2 - p1
                        norm = np.linalg.norm(d)
                        if norm > 0:
                            d = d / norm
                            U.append(d[0])
                            V.append(d[1])
                        else:
                            U.append(0); V.append(0)
                    else:
                         U.append(0); V.append(0)
                self.quiver.set_UVC(U, V)
        
        # Update Fire Visuals
        current_offset = self.fire_vector * frame
        
        fire_patch_idx = 0
        for patch in self.ax.patches:
            if isinstance(patch, plt.Circle):
                # Update radius
                patch.set_radius(self.fire_radius)
                # Update center (Directional Spread)
                origin = np.array(self.fire_origins[fire_patch_idx])
                new_center = origin + current_offset
                patch.set_center(new_center)
                fire_patch_idx += 1

        # Move Agents
        finished = 0
        speed = 12.0 # Increased from 5.0 as requested ("not much fast as well not much slow")
        
        active_agents_pos = []

        for agent in self.agents:
            if agent['state'] != 'active':
                if agent['state'] == 'exited': finished += 1
                continue
            
            # Record pos for heatmap
            px, py = int(agent['pos'][0]), int(agent['pos'][1])
            if 0 <= py < self.heatmap_grid.shape[0] and 0 <= px < self.heatmap_grid.shape[1]:
                self.heatmap_grid[py, px] += 1

            curr = agent['curr_node']
            
            if curr in self.exits:
                agent['state'] = 'exited'
                agent['color'] = 'gray'
                continue
                
            # If we don't have a next node, get it from the individual path
            if agent['next_node'] is None:
                if len(agent['path']) > 1:
                    # Path is [curr, next, ...]
                    # If the first element is where we are, the second is where we go
                    if agent['path'][0] == curr:
                        agent['next_node'] = agent['path'][1]
                    else:
                        # Path is outdated (curr not at start), trigger re-pathing or find index
                        try:
                            idx = agent['path'].index(curr)
                            if idx + 1 < len(agent['path']):
                                agent['next_node'] = agent['path'][idx+1]
                        except ValueError:
                            pass # Will be caught by target check below
            
            target = agent['next_node']
            
            if target is None:
                agent['color'] = 'yellow' # Stuck/No Path
                continue
            
            if not self.G.has_node(target) or not self.G.has_edge(curr, target):
                 agent['next_node'] = None # Forces re-pathing next frame
                 continue
            
            target_node = agent['next_node']
            target_pos = np.array(self.pos[target_node])
            curr_pos = np.array(agent['pos'])
            
            dist = np.linalg.norm(target_pos - curr_pos)
            
            # Use individual agent speed
            agent_speed = speed * agent.get('speed_factor', 1.0)
            
            if dist < agent_speed:
                agent['pos'] = target_pos 
                agent['curr_node'] = target_node
                agent['next_node'] = None 
            else:
                direction = (target_pos - curr_pos) / dist
                new_pos = curr_pos + direction * agent_speed
                agent['pos'] = tuple(new_pos)
            
            # Apply visual offset for rendering
            px, py = agent['pos']
            jx, jy = agent.get('visual_offset', (0,0))
            active_agents_pos.append((px + jx, py + jy))

        if active_agents_pos:
            x_data = [p[0] for p in active_agents_pos]
            y_data = [p[1] for p in active_agents_pos]
            self.scat_agents.set_offsets(np.c_[x_data, y_data])
        else:
            x_data = [] # Fix UnboundLocalError
            y_data = []
            self.scat_agents.set_offsets(np.empty((0, 2)))
        
        exited_count = finished + len([a for a in self.agents if a['state'] == 'exited'])
        total_agents = len(self.agents)
        self.title_text.set_text(f"Simulation Frame {frame} - Active: {len(x_data)} Exited: {exited_count} / {total_agents}")
        
        # Record Metrics
        self.history['time'].append(frame)
        self.history['exited'].append(exited_count)
        self.history['active'].append(len(x_data))
        
        return self.scat_agents, self.title_text, self.quiver

    def run(self, output_dir="output", frames=500, agent_count=500, signboard_count=400):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        random.seed(None) # Ensure randomness
        
        self.fig, self.ax = plt.subplots(figsize=(14, 14))
        # White background simulation as requested? Or faded map?
        # User said "blue dots... like above image... neat way". 
        # Faded map is best for context.
        self.ax.imshow(self.img, cmap='gray', alpha=0.3) # Lighter background
        
        # Fire
        self.spawn_fire(count=2)
        for n in self.fire_nodes:
            circ = plt.Circle(self.pos[n], self.fire_radius, color='red', alpha=0.4, linewidth=0)
            self.ax.add_patch(circ)
        
        fx = [self.pos[n][0] for n in self.fire_nodes]
        fy = [self.pos[n][1] for n in self.fire_nodes]
        self.ax.scatter(fx, fy, c='red', s=100, marker='X', edgecolors='black', label='Fire')
        
        # Exits
        ex = [self.pos[n][0] for n in self.exits]
        ey = [self.pos[n][1] for n in self.exits]
        self.ax.scatter(ex, ey, c='lime', s=120, marker='D', edgecolors='black', label='Exits')
        
        # Agents (Blue Dots as requested)
        self.spawn_agents(count=agent_count)
        # Blue dots
        self.scat_agents = self.ax.scatter([], [], c='blue', s=20, edgecolors='white', linewidth=0.3, label='Occupants')
        
        # Signboards with Spreading Logic
        all_nodes_list = list(self.G.nodes())
        random.shuffle(all_nodes_list)
        
        self.arrow_nodes = []
        # Multi-pass approach to guarantee count while maximizing spread
        
        # Pass 1: Good spacing (Primary)
        target_count = signboard_count
        pass1_dist = 60
        if target_count > 1000: pass1_dist = 40 # Tighter for high density
        
        print(f"Pass 1: Distributing signboards with min_dist={pass1_dist}...")
        min_dist_sq = pass1_dist**2
        
        for n in all_nodes_list:
            if len(self.arrow_nodes) >= target_count: break
            px, py = self.pos[n]
            too_close = False
            for existing in self.arrow_nodes:
                ex_pos, ey_pos = self.pos[existing]
                if (px-ex_pos)**2 + (py-ey_pos)**2 < min_dist_sq:
                    too_close = True
                    break
            if not too_close:
                self.arrow_nodes.append(n)
                
        # Pass 2: Fill remainder with relaxed spacing (Secondary)
        if len(self.arrow_nodes) < target_count:
             remaining = target_count - len(self.arrow_nodes)
             print(f"Pass 2: Filling {remaining} remaining signboards with relaxed spacing (min_dist=10)...")
             min_dist_sq = 10**2
             
             # Re-shuffle remainder to random spots
             pool = [n for n in all_nodes_list if n not in self.arrow_nodes]
             random.shuffle(pool)
             
             for n in pool:
                if len(self.arrow_nodes) >= target_count: break
                px, py = self.pos[n]
                too_close = False
                for existing in self.arrow_nodes:
                    ex_pos, ey_pos = self.pos[existing]
                    if (px-ex_pos)**2 + (py-ey_pos)**2 < min_dist_sq:
                        too_close = True
                        break
                if not too_close:
                    self.arrow_nodes.append(n)
        
        # Pass 3: Force fill (if still not enough, just dump them)
        if len(self.arrow_nodes) < target_count:
             remaining = target_count - len(self.arrow_nodes)
             print(f"Pass 3: Force filling {remaining} signboards randomly...")
             pool = [n for n in all_nodes_list if n not in self.arrow_nodes]
             self.arrow_nodes.extend(random.sample(pool, min(len(pool), remaining)))
             
        print(f"Final Signboard Count: {len(self.arrow_nodes)}")
             
        ax_x = [self.pos[n][0] for n in self.arrow_nodes]
        ax_y = [self.pos[n][1] for n in self.arrow_nodes]
        self.quiver = self.ax.quiver(ax_x, ax_y, np.zeros(len(ax_x)), np.zeros(len(ax_x)), 
                                color='#FFA500', scale=25, width=0.003, headwidth=4, label='Signboards')
        
        # REMOVED "Fill remainder" block to strictly enforce spacing
        # This ensures no "clumsy" clustering even if we get fewer signboards than requested.
             
        ax_x = [self.pos[n][0] for n in self.arrow_nodes]
        ax_y = [self.pos[n][1] for n in self.arrow_nodes]
        self.quiver = self.ax.quiver(ax_x, ax_y, np.zeros(len(ax_x)), np.zeros(len(ax_x)), 
                                color='#FFA500', scale=25, width=0.003, headwidth=4, label='Signboards')

        self.title_text = self.ax.set_title("Evacuation Simulation")
        # Neat legend
        self.ax.legend(loc='upper right', framealpha=0.9, fancybox=True)
        self.ax.axis('off')
        
        # Snapshot timings (approx frames at 20fps)
        self.snapshot_frames = {
            0: "t_0_start.png",
            50: "t_150_congestion.png", # scaled time
            150: "t_300_redistribution.png",
            300: "t_450_cleanup.png"
        }
        self.output_dir = output_dir
        
        def update_wrapper(frame):
            # Save snapshots inside update
            if frame in self.snapshot_frames:
                fname = self.snapshot_frames[frame]
                path = os.path.join(self.output_dir, fname)
                plt.savefig(path, dpi=150)
                print(f"Saved snapshot: {fname}")
                
            return self.update(frame)
        
        ani = FuncAnimation(self.fig, update_wrapper, frames=frames, interval=100, blit=False)
        
        gif_path = os.path.join(output_dir, "evacuation_sim.gif")
        print(f"Saving animation to {gif_path}...")
        ani.save(gif_path, writer='pillow', fps=10)
        plt.close(self.fig)
        
        # --- Post-Simulation Visualization ---
        print("Generating analytical outputs...")
        
        # 1. Congestion Heatmap
        plt.figure(figsize=(10, 8))
        plt.imshow(self.img, cmap='gray', alpha=0.5)
        # Blur the heatmap grid for better visualization
        heatmap_blurred = cv2.GaussianBlur(self.heatmap_grid, (31, 31), 0)
        plt.imshow(heatmap_blurred, cmap='jet', alpha=0.6) # Overlay
        plt.title("Crowd Congestion Heatmap")
        plt.axis('off')
        plt.colorbar(label="Cumulative Foot Traffic")
        plt.savefig(os.path.join(output_dir, "congestion_heatmap.png"), dpi=150)
        plt.close()
        
        # 2. Metrics: Survival Curve (Exited Over Time)
        plt.figure(figsize=(10, 6))
        plt.plot(self.history['time'], self.history['exited'], 'g-', linewidth=2, label='Evacuated')
        plt.plot(self.history['time'], self.history['active'], 'b--', linewidth=2, label='Still Inside')
        plt.xlabel("Time (Frames)")
        plt.ylabel("Count")
        plt.title("Evacuation Metrics: Survival Curve")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, "metrics_survival_curve.png"), dpi=150)
        plt.close()
        
        print("Done.")

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("graph_path")
    parser.add_argument("image_path")
    parser.add_argument("--output_dir", default="output", help="Directory to save outputs")
    parser.add_argument("--agent_count", type=int, default=500, help="Number of agents to spawn")
    parser.add_argument("--signboard_count", type=int, default=400, help="Number of signboards to display")
    parser.add_argument("--fire_vx", type=float, default=2.0, help="Fire spread velocity X")
    parser.add_argument("--fire_vy", type=float, default=0.5, help="Fire spread velocity Y")
    args = parser.parse_args()
    
    sim = EvacuationSim(args.graph_path, args.image_path)
    # Set fire vector from args if provided
    if hasattr(args, 'fire_vx') and hasattr(args, 'fire_vy'):
        sim.fire_vector = np.array([args.fire_vx, args.fire_vy])
        
    sim.run(output_dir=args.output_dir, frames=400, agent_count=args.agent_count, signboard_count=args.signboard_count)
