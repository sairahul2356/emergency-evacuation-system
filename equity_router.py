import networkx as nx
import numpy as np
import heapq
import random

class EquityAwareRouter:
    def __init__(self, graph, exits):
        self.G = graph
        self.exits = exits
        self.exit_positions = [np.array([graph.nodes[e]['y'], graph.nodes[e]['x']]) for e in exits]
        
    def heuristic(self, u, agent_type):
        """
        Admissible heuristic: Euclidean distance to nearest exit.
        """
        pos_u = np.array([self.G.nodes[u]['y'], self.G.nodes[u]['x']])
        min_dist = float('inf')
        for e_pos in self.exit_positions:
            dist = np.linalg.norm(pos_u - e_pos)
            if dist < min_dist:
                min_dist = dist
        return min_dist

    def edge_cost(self, u, v, agent_type_params, gcn_risk_scores, fire_nodes=None):
        """
        cost(u, v, agent_type) = (
            w_dist * euclidean_distance(u, v)
          + w_risk * GCN_risk_score(v)
          + w_width * width_penalty(u, v, agent_type)
        )
        """
        w_dist = agent_type_params['routing_weights']['dist']
        w_risk = agent_type_params['routing_weights']['risk']
        w_width = agent_type_params['routing_weights']['width']
        
        # Euclidean distance
        if 'weight' in self.G[u][v]:
            dist = float(self.G[u][v]['weight'])
        else:
            pos_u = np.array([self.G.nodes[u]['y'], self.G.nodes[u]['x']])
            pos_v = np.array([self.G.nodes[v]['y'], self.G.nodes[v]['x']])
            dist = float(np.linalg.norm(pos_u - pos_v))
            
        risk = float(gcn_risk_scores.get(v, 0.0))
        
        # Proactively avoid fire nodes and their immediate neighbors
        if fire_nodes:
            if v in fire_nodes:
                return float('inf')
            is_near_fire = any(nb in fire_nodes for nb in self.G.neighbors(v))
            if is_near_fire:
                risk += 3.0  # strong risk penalty to steer clear of active fire fronts
                
        # Width penalty
        edge_width = float(self.G.nodes[v].get('width', 5.0))
        width_u = float(self.G.nodes[u].get('width', 5.0))
        edge_w = min(width_u, edge_width)
        
        penalty = 0.0
        min_w = agent_type_params['corridor_width_minimum']
        if min_w is not None:
            if edge_w < min_w:
                penalty = (min_w - edge_w) * 200.0
            else:
                penalty = max(0.0, min_w - edge_w) * 2.5
                
        # We scale risk up because dist is usually 1-10 pixels, while risk is [0, 1].
        # To make risk meaningful, we apply a multiplier (e.g., * 50) if not pre-scaled.
        # But we'll follow the exact formulation and assume weights handle scaling if needed.
        return w_dist * dist + w_risk * risk * 50.0 + w_width * penalty

    def a_star_route(self, start, agent, gcn_risk_scores, target_exit=None, fire_nodes=None):
        """
        Custom A* search implementation.
        """
        targets = {target_exit} if target_exit is not None else set(self.exits)
        if start in targets:
            return [start]
            
        open_set = []
        heapq.heappush(open_set, (0, start))
        
        came_from = {}
        g_score = {start: 0}
        
        # Heuristic to nearest or specific exit
        def get_h(node):
            if target_exit is not None:
                # Euclidean distance to target_exit
                pos_n = np.array([self.G.nodes[node]['y'], self.G.nodes[node]['x']])
                pos_e = np.array([self.G.nodes[target_exit]['y'], self.G.nodes[target_exit]['x']])
                return np.linalg.norm(pos_n - pos_e)
            else:
                return self.heuristic(node, agent.agent_type)
        
        f_score = {start: get_h(start)}
        
        agent_type_params = {
            'routing_weights': agent.routing_weights,
            'corridor_width_minimum': agent.corridor_width_minimum
        }
        
        best_exit = None
        closed_set = set()
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current in closed_set:
                continue
            closed_set.add(current)
            
            if current in targets:
                best_exit = current
                break
                
            for neighbor in self.G.neighbors(current):
                if fire_nodes and neighbor in fire_nodes:
                    continue
                cost = self.edge_cost(current, neighbor, agent_type_params, gcn_risk_scores, fire_nodes=fire_nodes)
                if cost == float('inf'):
                    continue
                    
                tentative_g_score = g_score[current] + cost
                
                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_val = tentative_g_score + get_h(neighbor)
                    f_score[neighbor] = f_val
                    heapq.heappush(open_set, (f_val, neighbor))
                    
        if best_exit is None:
            return [] # No path found
            
        path = [best_exit]
        curr = best_exit
        while curr in came_from:
            curr = came_from[curr]
            path.append(curr)
            
        path.reverse()
        return path

    def select_best_exit(self, start, agent, gcn_risk_scores, exit_loads, fire_nodes=None):
        """
        Dynamically selects the best target exit for an agent based on path cost and exit congestion.
        """
        best_exit = None
        best_cost = float('inf')
        best_path = []
        
        agent_type_params = {
            'routing_weights': agent.routing_weights,
            'corridor_width_minimum': agent.corridor_width_minimum
        }
        
        if not self.exits:
            return None, []
            
        for e in self.exits:
            if fire_nodes and e in fire_nodes:
                continue
                
            path = self.a_star_route(start, agent, gcn_risk_scores, target_exit=e, fire_nodes=fire_nodes)
            if not path:
                continue
                
            # Calculate path cost
            path_cost = 0.0
            for i in range(len(path) - 1):
                cost = self.edge_cost(path[i], path[i+1], agent_type_params, gcn_risk_scores, fire_nodes=fire_nodes)
                if cost == float('inf'):
                    path_cost = float('inf')
                    break
                path_cost += cost
                
            if path_cost == float('inf'):
                continue
                
            # Congestion load penalty: load * 15.0
            load = exit_loads.get(e, 0)
            congestion_penalty = load * 15.0
            
            total_cost = path_cost + congestion_penalty
            
            if total_cost < best_cost:
                best_cost = total_cost
                best_exit = e
                best_path = path
                
        # Fallback: if no path was found, ignore fire_nodes penalty to try to find any path
        if best_exit is None:
            for e in self.exits:
                path = self.a_star_route(start, agent, gcn_risk_scores, target_exit=e, fire_nodes=None)
                if path:
                    path_cost = 0.0
                    for i in range(len(path) - 1):
                        cost = self.edge_cost(path[i], path[i+1], agent_type_params, gcn_risk_scores, fire_nodes=None)
                        path_cost += cost
                    
                    load = exit_loads.get(e, 0)
                    total_cost = path_cost + load * 15.0
                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_exit = e
                        best_path = path
                        
        if best_exit is None:
            # Absolute last resort fallback: Euclidean nearest exit
            nearest_exit = min(self.exits, key=lambda e: self.heuristic(start, agent.agent_type))
            path = self.a_star_route(start, agent, gcn_risk_scores, target_exit=nearest_exit, fire_nodes=None)
            if path:
                return nearest_exit, path
            else:
                return nearest_exit, [start]
                
        return best_exit, best_path

    def reroute_if_needed(self, agent, frame, gcn_risk_scores, fire_nodes, exit_loads, rng=None):
        """
        Returns (did_reroute, log_data).
        """
        if rng is None:
            rng = random.Random()
            
        curr = agent.position
        path = agent.path
        
        if agent.state == "incapacitated" or agent.state == "exited":
            return False, None
            
        trigger = None
        if not path or path[0] != curr or len(path) < 2 or agent.target_exit is None:
            trigger = "stale_or_empty_path"
        elif agent.stationary_frames >= 3:
            trigger = "congestion_blocked"
            agent.stationary_frames = 0 # reset upon triggering
        else:
            # Look ahead up to 15 steps to check for fire or high risk
            for node in path[:15]:
                if node in fire_nodes:
                    trigger = "fire_on_path"
                    break
                if gcn_risk_scores.get(node, 0.0) > 0.7:
                    trigger = "high_risk_on_path"
                    break
                    
            if agent.target_exit in fire_nodes:
                trigger = "target_exit_on_fire"
                
        if trigger is None:
            return False, None
            
        old_length = len(path)
        
        # Injured agent panic logic
        if getattr(agent, 'ignores_signboard', False):
            if rng.random() < getattr(agent, 'ignores_signboard_prob', 0.3):
                neighbors = list(self.G.neighbors(curr))
                if neighbors:
                    agent.path = [curr, rng.choice(neighbors)]
                else:
                    agent.path = [curr]
                if self.exits:
                    agent.target_exit = rng.choice(list(self.exits))
                return True, [agent.agent_id, agent.agent_type, frame, old_length, 2, "panic", 0.0]
                
        # Select best exit dynamically
        new_exit, new_path = self.select_best_exit(curr, agent, gcn_risk_scores, exit_loads, fire_nodes=fire_nodes)
        agent.target_exit = new_exit
        agent.path = new_path
        
        new_length = len(new_path)
        mean_risk = 0.0
        if new_length > 1:
            mean_risk = float(np.mean([gcn_risk_scores.get(n, 0.0) for n in new_path]))
            
        log_data = [agent.agent_id, agent.agent_type, frame, old_length, new_length, trigger, mean_risk]
        return True, log_data

    def get_all_paths_balanced(self, agent, gcn_risk_scores, exit_loads, fire_nodes=None):
        """
        Computes the best congestion-aware paths from all nodes to exits using a single backward Dijkstra search.
        Returns a dictionary: node -> next_node.
        """
        agent_type_params = {
            'routing_weights': agent.routing_weights,
            'corridor_width_minimum': agent.corridor_width_minimum
        }
        
        G_super = self.G.copy()
        SUPER_EXIT = 'SUPER_EXIT'
        G_super.add_node(SUPER_EXIT)
        
        for e in self.exits:
            penalty = exit_loads.get(e, 0) * 15.0
            if fire_nodes and e in fire_nodes:
                penalty += 100000.0
            G_super.add_edge(SUPER_EXIT, e, weight=penalty)
            
        def weight_func(u, v, edge_attr):
            if u == SUPER_EXIT or v == SUPER_EXIT:
                return edge_attr.get('weight', 0.0)
            return self.edge_cost(u, v, agent_type_params, gcn_risk_scores, fire_nodes=fire_nodes)
            
        try:
            _, all_paths = nx.single_source_dijkstra(G_super, SUPER_EXIT, weight=weight_func)
        except Exception:
            all_paths = {}

        # Compute unweighted fallback paths so cut-off nodes still get a valid path toward exits
        try:
            _, fallback_paths = nx.single_source_dijkstra(G_super, SUPER_EXIT, weight=lambda u, v, d: 1.0)
        except Exception:
            fallback_paths = {}
                
        signboards = {}
        for n in self.G.nodes():
            if n in all_paths:
                p_seg = all_paths[n]
                if len(p_seg) > 2:
                    signboards[n] = p_seg[-2]
                else:
                    signboards[n] = None
            elif n in fallback_paths:
                p_seg = fallback_paths[n]
                if len(p_seg) > 2:
                    signboards[n] = p_seg[-2]
                else:
                    signboards[n] = None
            else:
                signboards[n] = None
                
        return signboards

    def trace_path(self, start, routing_table):
        """
        Traces the path from start node to the exit node using the routing_table.
        """
        if start in self.exits:
            return [start]
            
        path = [start]
        curr = start
        visited = {start}
        
        while curr not in self.exits:
            nxt = routing_table.get(curr)
            if nxt is None or nxt in visited:
                break
            path.append(nxt)
            curr = nxt
            visited.add(nxt)
            
        return path

    def reroute_if_needed_fast(self, agent, frame, gcn_risk_scores, fire_nodes, routing_table, rng=None):
        """
        Fast version of reroute_if_needed using precomputed routing table.
        """
        if rng is None:
            rng = random.Random()
            
        curr = agent.position
        path = agent.path
        
        if agent.state == "incapacitated" or agent.state == "exited":
            return False, None
            
        trigger = None
        if not path or path[0] != curr or len(path) < 2 or agent.target_exit is None:
            trigger = "stale_or_empty_path"
        elif agent.stationary_frames >= 3:
            trigger = "congestion_blocked"
            agent.stationary_frames = 0 # reset upon triggering
        else:
            for node in path[:15]:
                if node in fire_nodes:
                    trigger = "fire_on_path"
                    break
                if gcn_risk_scores.get(node, 0.0) > 0.7:
                    trigger = "high_risk_on_path"
                    break
                    
            if agent.target_exit in fire_nodes:
                trigger = "target_exit_on_fire"
                
        if trigger is None:
            return False, None
            
        old_length = len(path)
        
        # Injured agent panic logic
        if getattr(agent, 'ignores_signboard', False):
            if rng.random() < getattr(agent, 'ignores_signboard_prob', 0.3):
                neighbors = list(self.G.neighbors(curr))
                if neighbors:
                    agent.path = [curr, rng.choice(neighbors)]
                else:
                    agent.path = [curr]
                if self.exits:
                    agent.target_exit = rng.choice(list(self.exits))
                return True, [agent.agent_id, agent.agent_type, frame, old_length, 2, "panic", 0.0]
                
        # Select best exit dynamically using the fast precomputed routing table
        new_path = self.trace_path(curr, routing_table)
        agent.path = new_path
        agent.target_exit = new_path[-1] if new_path else None
        
        new_length = len(new_path)
        mean_risk = 0.0
        if new_length > 1:
            mean_risk = float(np.mean([gcn_risk_scores.get(n, 0.0) for n in new_path]))
            
        log_data = [agent.agent_id, agent.agent_type, frame, old_length, new_length, trigger, mean_risk]
        return True, log_data
