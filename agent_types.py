import random
import numpy as np

class EvacuationAgent:
    """
    Represents an individual agent in the heterogeneous evacuation simulation.
    """
    def __init__(self, agent_id, agent_type, position, rng=None):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.position = position
        
        # Core simulation state
        self.fed_accumulated = 0.0
        self.is_incapacitated = False
        self.is_evacuated = False
        self.path = []
        self.target_exit = None
        
        # Status used by the main simulation loop
        self.state = "active"  # "active", "incapacitated", "exited"
        self.exit_frame = None
        self.incap_frame = None
        self.delay_frames = 0
        self.stationary_frames = 0
        self.move_budget = 0.0
        
        if rng is None:
            rng = random.Random()
            
        if agent_type == 'able_bodied':
            self.speed_multiplier = 1.0
            self.fed_threshold = 1.2
            self.corridor_width_minimum = None
            self.ignores_signboard = False
            self.routing_weights = {'dist': 1.0, 'risk': 0.6, 'width': 0.0}
            self.color = "blue"
            
        elif agent_type == 'elderly':
            self.speed_multiplier = 0.5
            self.fed_threshold = 0.8
            self.corridor_width_minimum = None
            self.ignores_signboard = False
            self.routing_weights = {'dist': 1.5, 'risk': 0.8, 'width': 0.0}
            self.color = "orange"
            
        elif agent_type == 'wheelchair':
            self.speed_multiplier = 0.4
            self.fed_threshold = 1.0
            self.corridor_width_minimum = 1.2
            self.ignores_signboard = False
            self.routing_weights = {'dist': 1.0, 'risk': 0.7, 'width': 2.5}
            self.color = "purple"
            
        elif agent_type == 'injured':
            self.speed_multiplier = rng.uniform(0.6, 0.8)
            self.fed_threshold = 0.7
            self.corridor_width_minimum = None
            # Probability 0.3 per rerouting decision
            self.ignores_signboard_prob = 0.3
            self.ignores_signboard = True
            self.routing_weights = {'dist': 1.0, 'risk': 1.0, 'width': 0.0}
            self.color = "red"
            
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")

def create_population(agent_count, non_exit_nodes, rng, proportions=None):
    """
    Creates a population of EvacuationAgents based on specified proportions.
    """
    if proportions is None:
        proportions = {
            'able_bodied': 0.50,
            'elderly': 0.20,
            'wheelchair': 0.15,
            'injured': 0.15
        }
        
    agents = []
    
    # Calculate exact counts
    counts = {k: int(agent_count * v) for k, v in proportions.items()}
    # Adjust for rounding errors
    while sum(counts.values()) < agent_count:
        counts['able_bodied'] += 1
        
    types_list = []
    for k, v in counts.items():
        types_list.extend([k] * v)
        
    rng.shuffle(types_list)
    
    # Determine initial positions
    candidates = non_exit_nodes[:]
    spawn_locs = []
    full_cycles = agent_count // len(candidates)
    remainder = agent_count % len(candidates)

    for _ in range(full_cycles):
        tmp = candidates[:]
        rng.shuffle(tmp)
        spawn_locs.extend(tmp)

    if remainder > 0:
        tmp = candidates[:]
        rng.shuffle(tmp)
        spawn_locs.extend(tmp[:remainder])
        
    for i in range(agent_count):
        start_node = spawn_locs[i]
        agent_type = types_list[i]
        agents.append(EvacuationAgent(i, agent_type, start_node, rng=rng))
        
    return agents
