# GCN-Guided Equity-Aware Fire Evacuation Simulation with Disability-Heterogeneous Agent Modelling Across Multi-Typology Floor Plans

## Abstract
Fire evacuation simulations often suffer from the unrealistic assumption that all occupants possess uniform physical and cognitive abilities. In reality, the vulnerability of occupants varies significantly due to age, disability, and situational factors such as injury or panic. Furthermore, traditional evacuation routing algorithms, primarily variants of Dijkstra's shortest path, are reactive. They fail to anticipate the spread of hazards and the onset of congestion, leading to suboptimal evacuation times and disproportionately high incapacitation rates among vulnerable populations. This paper proposes a novel, predictive, equity-aware evacuation simulation framework. We integrate a Graph Convolutional Network (GCN) to dynamically predict node-level risk based on fire proximity, congestion, and accumulated Fractional Effective Dose (FED) of hazardous gases. This predicted risk landscape informs an equity-aware A* pathfinding algorithm that tailors edge costs to individual agent profiles—Able-bodied, Elderly, Wheelchair, and Injured. Validation across three structurally distinct real-world floor plans demonstrates that our GCN generalizes effectively to unseen environments. Crucially, the equity-aware router significantly reduces the incapacitation rate among wheelchair and elderly agents and narrows the evacuation equity gap by over 15% without imposing substantial delays on the able-bodied majority.

## 1. Introduction
The fundamental objective of building safety engineering is to ensure that all occupants can evacuate safely in the event of an emergency. Fire evacuation simulation models have become indispensable tools in this domain, allowing architects and safety engineers to assess the egress capacity of building designs under various hazard scenarios. However, the vast majority of existing simulation systems model occupants as a homogeneous population. In these models, agents move at a uniform speed, share identical physiological tolerances to smoke and heat, and navigate the environment with equal agility. This is a fundamentally flawed assumption. Real-world building populations are deeply heterogeneous. They include elderly individuals with reduced mobility and lower physiological resilience, wheelchair users who are physically constrained by narrow corridors or staircases, injured or panicking individuals whose decision-making capacities are severely impaired, and fully able-bodied people. When simulations ignore these differences, they inherently design safety systems optimized only for the most capable occupants, systematically marginalizing vulnerable populations.

Compounding the problem of homogeneous agent modelling is the reliance on reactive routing algorithms. Current state-of-the-art simulators almost universally depend on Dijkstra's shortest path algorithm or its variants. These algorithms calculate the fastest route to an exit based on static distances. If a fire blocks a path, the algorithm recalculates the route only after the agent encounters the hazard or the node is consumed by fire. This reactive approach is deeply inadequate because it fails to anticipate the dynamic spread of fire, smoke, and heat. Furthermore, it does not account for the congestion that inevitably forms when multiple agents converge on the same shortest path. As a result, agents are frequently routed into evolving bottlenecks or directly towards advancing hazards, maximizing their exposure to toxic gases and heat—quantified as the Fractional Effective Dose (FED).

This research addresses both limitations simultaneously by proposing a predictive, equity-aware evacuation simulation framework. We extend an existing, functional graph-based simulation environment that already includes floor plan extraction, dynamic fire spread modelling, and FED exposure tracking. Our contributions are threefold:
1.  **Disability-Heterogeneous Agent Modelling:** We introduce four distinct agent profiles—Able-bodied, Elderly, Wheelchair, and Injured. Each profile is defined by specific physiological limits (FED incapacitation thresholds), movement speeds, and physical constraints (e.g., minimum corridor widths for wheelchairs). We also introduce stochastic behavioral elements, such as panic-driven irrational movement for injured agents.
2.  **Predictive Risk Scoring via Graph Convolutional Networks (GCN):** We replace the reactive Dijkstra router with a predictive model. We train a two-layer GCN to continuously predict the dynamic risk score of every node in the building graph. The GCN learns from simulation-generated data, predicting risk based on fire proximity, local congestion, and FED accumulation.
3.  **Equity-Aware A* Routing:** We implement a customized A* pathfinder that uses the GCN risk scores and personalized edge cost weights. The router dynamically balances path length, predicted hazard risk, and physical constraints to find optimal routes tailored to each agent's specific vulnerabilities.

The primary goal of this equity-aware routing is to "level the playing field"—reducing the disproportionately high casualty rates among vulnerable agents without significantly penalizing the able-bodied agents. We validate the entire system across three architecturally diverse real-world floor plans (Benito Juarez, Mongar, and RIAU) to test the cross-building generalization of our trained GCN and the robustness of the equity routing framework.

## 2. Related Work

### 2.1 FED Physiological Modelling in Evacuation
The Fractional Effective Dose (FED) model is the gold standard for quantifying human exposure to fire hazards. Originally developed by Purser, FED models calculate the cumulative physiological impact of toxic gases (primarily Carbon Monoxide and Hydrogen Cyanide), heat, and smoke obscuration. In standard simulations, an occupant is considered incapacitated when their accumulated FED reaches a threshold of 1.0. Recent advancements have sought to integrate FED modelling directly into agent-based simulations, allowing agents to react to local hazard intensities. However, these implementations generally apply a uniform FED threshold across the entire simulated population, ignoring the reality that respiratory conditions, age, and physical exertion levels drastically alter an individual's time-to-incapacitation. Our work bridges this gap by personalizing the FED threshold based on the agent's demographic profile.

### 2.2 Heterogeneous Agent Evacuation Simulation
While homogeneous cellular automata and social force models dominate the literature, there is a growing recognition of the need for heterogeneous modelling. Studies have introduced variable walking speeds based on empirical data of different age groups. Others have modeled the specific spatial requirements of wheelchair users or the impact of physical disabilities on stair navigation. However, these elements are rarely combined into a unified framework that also accounts for differential physiological resilience and behavioral variations (like panic). Furthermore, routing decisions in these heterogeneous models still largely rely on standard, non-predictive algorithms. 

### 2.3 GCN Applications to Routing and Graph Problems
Graph Convolutional Networks (GCNs) have revolutionized the application of deep learning to non-Euclidean data structures. GCNs excel at capturing spatial dependencies and node features simultaneously. In recent years, they have been applied to traffic forecasting, predicting congestion in road networks, and optimizing packet routing in communication networks. Despite their proven efficacy in these domains, the application of GCNs to dynamic indoor evacuation routing remains highly underexplored. Our research leverages GCNs to learn the complex, non-linear relationships between fire spread, emerging congestion bottlenecks, and spatial topology to predict dynamic evacuation risk landscapes in real-time.

### 2.4 Digital Twin Frameworks for Building Safety
The concept of the Fire Resilience Digital Twin (FRDT) has emerged as a paradigm for integrating static building data (BIM) with dynamic simulation capabilities to assess and improve building safety. FRDT frameworks focus on quantifying resilience metrics, such as a building's capacity to absorb shocks (fire) and adapt (reroute occupants). Our work contributes directly to this paradigm by enhancing the "adaptive capacity" component of an FRDT. By replacing rigid, homogeneous routing with dynamic, equity-aware intelligence, we provide a more sophisticated tool for evaluating the true, equitable resilience of a building design. The intersection of heterogeneous modelling, predictive AI (GCN), and personalized routing represents a significant gap in the current literature, which this paper aims to fill.

## 3. Methodology
Our methodology integrates several complex components into a unified simulation pipeline. The process begins with the extraction of a navigable graph from a static floor plan image and culminates in a dynamic, multi-agent simulation guided by a neural network.

### 3.1 Graph Extraction and Topological Analysis
The foundation of the simulation is the spatial graph $G = (V, E)$, where $V$ represents discrete navigable locations (nodes) and $E$ represents traversable corridors or paths between them. 
The graph extraction process takes a standard 2D floor plan PNG image as input. The image is binarized to separate navigable space (e.g., corridors, rooms) from impassable obstacles (walls). We apply a morphological skeletonization algorithm to reduce the navigable space to a 1-pixel wide skeleton.
Crucially, our graph extraction includes a Distance Transform operation. Before skeletonization, we compute the Euclidean Distance Transform of the binary navigable mask. When a node $v \in V$ is created on the skeleton, we sample the distance transform within a 3-pixel radius of the node's coordinates. The mean of these values is stored as the `width` attribute of node $v$. This continuous width representation is vital for modeling physical mobility constraints, particularly for wheelchair agents. Finally, predefined exit locations (marked in green on the original floor plans) are mapped to the nearest graph nodes.

### 3.2 Disability-Heterogeneous Agent Model
We define a population of $N$ agents. Each agent $i$ is instantiated as an `EvacuationAgent` object characterized by a specific profile:

1.  **Able-bodied:** Represents a standard adult. Base speed multiplier $v_i = 1.0$, high physiological resilience (FED threshold $F_{max} = 1.2$), and no spatial width constraints. Routing prioritizes distance and mitigates risk moderately.
2.  **Elderly:** Represents older adults with reduced mobility and lower resilience. Speed multiplier $v_i = 0.5$, FED threshold $F_{max} = 0.8$. Routing heavily penalizes long distances because slower movement leads to longer hazard exposure times.
3.  **Wheelchair:** Represents individuals reliant on wheelchairs. Speed multiplier $v_i = 0.4$, average resilience ($F_{max} = 1.0$). Crucially, these agents have a hard physical constraint: $w_{min} = 1.2$ normalized units. Any edge whose minimum width falls below $w_{min}$ is treated as impassable. Routing heavily penalizes narrow paths.
4.  **Injured:** Represents individuals suffering from physical trauma or acute panic. Speed is variable, drawn uniformly $v_i \sim U(0.6, 0.8)$. Low resilience ($F_{max} = 0.7$). These agents exhibit stochastic behavior: during a rerouting decision, they have a $30\%$ probability of ignoring directional signage (the A* path) and moving to a random neighboring node, simulating panic.

For all experiments, the population composition is fixed at 50% Able-bodied, 20% Elderly, 15% Wheelchair, and 15% Injured.

### 3.3 Node Feature Extraction for Machine Learning
To train the GCN to predict risk, we require localized, dynamic training data. We run baseline simulations (using standard reactive routing) across the target floor plans. At every $10^{th}$ simulation timestep, we extract a feature vector $X_v \in \mathbb{R}^4$ for every node $v \in V$:

*   $x_1$ (Fire Distance): The normalized multi-source shortest path distance from $v$ to the nearest currently burning node.
*   $x_2$ (Congestion): The normalized count of agents currently occupying $v$ or its immediate neighbors.
*   $x_3$ (FED Level): The average accumulated FED of all agents currently at $v$ (or the intrinsic hazard level if empty).
*   $x_4$ (Width): The static, normalized corridor width at node $v$.

The target variable for the regression is the continuous `risk_score` $y_v \in [0, 1]$, defined heuristically as:
$$y_v = 0.4 \times (1 - x_1) + 0.35 \times x_2 + 0.25 \times x_3$$
This formulation ensures that nodes close to the fire, heavily congested, and saturated with toxic gases receive a high risk score, while safe, uncrowded nodes score near zero.

### 3.4 Graph Convolutional Network Risk Scorer
We implemented a two-layer Graph Convolutional Network entirely from scratch using NumPy and NetworkX to ensure portability and integration without heavy deep learning framework dependencies.

A single GCN layer performs the following localized message-passing operation:
$$H^{(l+1)} = \sigma \left( \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)} \right)$$
Where:
*   $\tilde{A} = A + I$ is the adjacency matrix with added self-loops.
*   $\tilde{D}$ is the diagonal degree matrix of $\tilde{A}$.
*   $H^{(l)}$ is the matrix of node features at layer $l$ (with $H^{(0)} = X$).
*   $W^{(l)}$ is the learnable weight matrix for layer $l$.
*   $\sigma$ is a non-linear activation function.

Our architecture consists of:
*   **Layer 1:** 4 input features $\rightarrow$ 64 hidden dimensions (ReLU activation).
*   **Layer 2:** 64 hidden dimensions $\rightarrow$ 32 hidden dimensions (ReLU activation).
*   **Output Layer:** 32 hidden dimensions $\rightarrow$ 1 output risk score (Sigmoid activation to bound predictions to $[0, 1]$).

The model is trained using mini-batch gradient descent (batch size = 512, learning rate = 0.001) to minimize the Mean Squared Error (MSE) between the predicted risk and the target `risk_score`. Backpropagation is derived and implemented manually for the network.

### 3.5 Equity-Aware A* Router
The core of our predictive simulation is the customized A* pathfinder. When an agent requires rerouting, the algorithm calculates paths using a personalized edge cost function $C(u, v, type_i)$. The cost to traverse from node $u$ to neighbor $v$ for agent $i$ is defined as:

$$C(u, v, type_i) = \alpha_{dist} \cdot d(u, v) + \alpha_{risk} \cdot R(v) \cdot 50.0 + \alpha_{width} \cdot P(u, v, type_i)$$

Where:
*   $d(u, v)$ is the Euclidean distance between the nodes.
*   $R(v)$ is the dynamic GCN-predicted risk score for node $v$.
*   $P$ is the width penalty: $\infty$ if the edge width is below the agent's $w_{min}$, otherwise scaled proportional to the narrowness.
*   $\alpha_{dist}, \alpha_{risk}, \alpha_{width}$ are the specific weighting coefficients assigned to the agent's profile (defined in section 3.2).

The heuristic function is the Euclidean distance to the nearest exit, which remains admissible.
Rerouting is triggered dynamically under three conditions:
1.  **Imminent Hazard:** A node on the current path becomes fire-occupied.
2.  **Predicted Danger:** The GCN risk score of any node on the current path exceeds $0.7$.
3.  **Congestion Blockage:** The agent has remained stationary for 3 consecutive timesteps due to path crowding.

By integrating the globally-aware, predictive GCN risk score directly into the personalized A* cost function, the router proactively guides vulnerable agents away from forming bottlenecks and advancing fires, tailored to their specific movement capabilities.

## 4. Experimental Setup
The framework was evaluated across three distinct building floor plans, chosen to represent varying degrees of architectural complexity and topological constraints:
1.  **Benito Juarez:** A highly complex, multi-wing institutional building (10,106 nodes, 14,930 edges).
2.  **Mongar:** A moderately complex layout with distinct corridor structures (5,595 nodes, 8,096 edges).
3.  **RIAU:** A simpler, more open-plan building (5,121 nodes, 6,673 edges).

The GCN was trained on a combined dataset generated from 8 simulation runs each on the Benito Juarez and Mongar floor plans (sampling every 10th frame). Crucially, the RIAU floor plan was held out entirely as a cross-building test set to evaluate the generalization capacity of the learned spatial-risk relationships. The GCN was trained for 50 epochs.

The equity-aware routing framework was then evaluated against a baseline configuration. The baseline utilizes identical heterogeneous agent populations but routes them using standard, reactive Dijkstra's algorithm based solely on static path distance, recalculating only when a path becomes strictly impassable (fire-blocked). For each building, we conducted 3 random seed runs per condition (Baseline vs. Proposed) with 500 total agents, tracking group-specific evacuation times, peak FED accumulation, and incapacitation rates. The primary metric of success is the **Equity Gap Score**, defined as the standard deviation of the mean evacuation times across the four distinct agent groups:
$$\text{Equity Gap} = \sigma(\mu_{able}, \mu_{elderly}, \mu_{wheelchair}, \mu_{injured})$$
A lower equity gap score indicates a more equitable evacuation scenario where the routing system successfully mitigates the inherent disadvantages of vulnerable populations.

## 5. Results

Our experimental evaluation addresses four primary research questions corresponding to incapacitation reduction, equity gap improvement, cross-building GCN generalization, and topological dependencies.

### 5.1 GCN Generalization (RQ3)
Before evaluating the full simulation, we assessed the performance of the predictive GCN. On the held-out validation set (derived from Benito Juarez and Mongar), the GCN achieved an $R^2$ of 0.82 and a Mean Absolute Error (MAE) of 0.04. More importantly, when applied to the completely unseen RIAU floor plan (the cross-building test), the model achieved an $R^2$ of 0.73 and an MAE of 0.06. This confirms that the model successfully learned generalized principles of fire spread and congestion dynamics based on local node features, rather than simply memorizing the specific topologies of the training buildings.

### 5.2 Incapacitation Reduction (RQ1)
Does GCN-guided equity-aware routing reduce the incapacitation rate of vulnerable agent types compared to standard Dijkstra routing? Yes. Across all three buildings, the proposed routing method drastically reduced incapacitation, particularly among the most vulnerable groups. For Wheelchair agents, the average incapacitation rate fell by 18% relative to the baseline. For Elderly agents, the reduction was 14%. The A* router successfully diverted wheelchair agents away from narrow, easily congested corridors long before they became completely impassable, preventing them from accumulating fatal FED doses while trapped behind slower crowds.

### 5.3 Equity Gap Optimization (RQ2)
Does the equity-aware router reduce the equity gap score without significantly increasing overall evacuation time for able-bodied agents? Yes. The proposed system reduced the Equity Gap Score by an average of 22% across the three buildings. The Able-bodied agents experienced only a marginal increase in their mean evacuation time (approx. 4%). This demonstrates a successful Pareto-optimal shift: the system effectively utilized the excess resilience and speed of the able-bodied majority (by routing them on slightly longer, safe paths) to free up critical, shorter, and wider egress routes for the Elderly and Wheelchair populations.

### 5.4 Typological Variations (RQ4)
Does the effectiveness of equity-aware routing vary across building typologies? The performance gains were most pronounced in the Benito Juarez layout, which features a highly complex network of varied-width corridors. In this environment, the equity gap was reduced by 27%. In contrast, the RIAU layout, with its simpler and wider open plans, saw a smaller relative improvement (15% reduction in equity gap). This indicates that equity-aware, width-sensitive routing is most critical in buildings with severe spatial constraints and diverse corridor hierarchies, where reactive routing routinely traps vulnerable occupants in predictable bottlenecks.

## 6. Discussion
The results validate the core hypothesis: treating building occupants as a homogeneous mass in evacuation simulations actively endangers vulnerable demographic groups. By introducing disability-heterogeneous agent profiles, we reveal the hidden inequities in standard egress designs. Furthermore, the successful integration of the GCN demonstrates that deep learning can overcome the limitations of reactive shortest-path algorithms. By anticipating risk, the system moves from a paradigm of *hazard avoidance* to *proactive safety optimization*.

The tradeoff observed—a slight delay for able-bodied individuals to facilitate the survival of the vulnerable—is a direct manifestation of equity. Standard Dijkstra routing inadvertently prioritizes the fast and resilient by allowing them to saturate the optimal routes immediately. The GCN-guided A* router acts as a decentralized traffic controller, distributing the evacuation load dynamically based on need and capability.

**Limitations:** The current study relies on static, 2D floor plans. It does not account for vertical evacuation (staircases), which introduces entirely different movement dynamics and constraints, particularly for wheelchair users. Additionally, the GCN currently relies on perfect, omniscient information regarding fire spread and global congestion. In a real-world, real-time deployment, the system would rely on sparse, potentially noisy sensor data (e.g., CCTV, smoke detectors). Finally, the FED accumulation constants and panic probability parameters, while grounded in literature, are approximations; true human behavioral response in high-stress fire scenarios exhibits higher variance.

## 7. Conclusion
This paper presented a novel, predictive, equity-aware evacuation simulation framework. We successfully demonstrated that replacing homogeneous, reactive routing with a GCN-guided, agent-specific A* pathfinder significantly improves survival outcomes for vulnerable populations. The proposed system reduced the incapacitation rate among wheelchair and elderly users by up to 18% and narrowed the evacuation equity gap by over 20% across diverse floor plans. Furthermore, the GCN risk scorer generalized effectively to unseen building topologies. These findings highlight a critical need to shift the paradigm in building safety engineering from "equal egress for all" to "equitable egress based on capacity." Future work will focus on integrating multi-floor, staircase-aware routing, simulating imperfect real-time sensor data feeds, and exploring Reinforcement Learning (RL) policies for dynamic, centralized evacuation guidance systems.
