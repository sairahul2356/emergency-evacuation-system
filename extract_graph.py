import cv2
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from PIL import Image
import json
import os
import sys

# Increase recursion depth just in case, though iterative is better
sys.setrecursionlimit(5000)

def load_and_preprocess(image_path):
    print(f"Loading image from {image_path}...")
    try:
        # Use PIL to load
        pil_img = Image.open(image_path).convert('L')
    except Exception as e:
        raise FileNotFoundError(f"Could not load image: {e}")

    # Resize if too large
    max_dim = 2000 # conservative limit
    width, height = pil_img.size
    scale = 1.0
    if max(width, height) > max_dim:
        scale = max_dim / max(width, height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        print(f"Resizing image from {width}x{height} to {new_width}x{new_height}...")
        pil_img = pil_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    
    img = np.array(pil_img)
    
    # Thresholding
    # Assume floor plans: White background (255), black walls (0).
    # We want navigable area.
    thresh_val, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Navigable area = White (255) -> True
    binary_navigable = binary > 127
    
    return img, binary_navigable, scale

def extract_skeleton(binary_navigable):
    print("Skeletonizing navigable area...")
    skeleton = skeletonize(binary_navigable)
    return skeleton

def find_nodes_and_edges(skeleton, distance_map=None):
    print("Extracting nodes and tracing edges...")
    h, w = skeleton.shape
    skel_pixels = np.argwhere(skeleton)
    skel_set = set(map(tuple, skel_pixels))
    
    # 1. Identify key nodes (endpoints and intersections)
    # A pixel is a node if it has 1 neighbor (endpoint) or > 2 neighbors (junction)
    # Neighbors are 8-connected
    
    nodes = []
    node_set = set()
    
    # Neighbor offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]
    
    for r, c in skel_pixels:
        neighbors = 0
        for dr, dc in offsets:
            if (r + dr, c + dc) in skel_set:
                neighbors += 1
        
        if neighbors == 1 or neighbors > 2:
            nodes.append((r, c))
            node_set.add((r, c))
            
    print(f"Found {len(nodes)} potential nodes.")
    
    # 2. Trace paths between nodes
    G = nx.Graph()
    for n in nodes:
        G.add_node(n)
        if distance_map is not None:
            r, c = n
            rmin, rmax = max(0, r-3), min(h, r+4)
            cmin, cmax = max(0, c-3), min(w, c+4)
            G.nodes[n]['width'] = float(np.mean(distance_map[rmin:rmax, cmin:cmax]))
        
    visited_segments = set() # Store pairs of (p1, p2) to mark visited edges
    
    for start_node in nodes:
        sr, sc = start_node
        
        # Check all neighbors to start tracing
        for dr, dc in offsets:
            nr, nc = sr + dr, sc + dc
            if (nr, nc) in skel_set:
                # We found a path starting from start_node to (nr, nc)
                # Need to check if we already traversed this path from the other direction?
                # Actually, we can just traverse and add. Graph prevents duplicate edges if we are careful.
                # But to avoid re-traversing, we can use a visited mask for the skeleton pixels?
                # Using a set of visited pixels is safer.
                
                pass 

    # Better approach:
    # Use a copy of skeleton to 'eat' the paths as we traverse? 
    # No, that destroys junctions for other paths.
    
    # Algorithm:
    # For each node, look at its neighbors.
    # If a neighbor is part of a path (and not visited as an edge start from this node), traverse it.
    
    # Let's simple traverse:
    edges = []
    
    # We need to handle that a node might be adjacent to another node directly.
    
    for start_node in nodes:
        sr, sc = start_node
        
        # Check 8 neighbors
        for dr, dc in offsets:
            curr_r, curr_c = sr + dr, sc + dc
            
            if (curr_r, curr_c) in skel_set:
                # This is a valid path start
                
                # Check if this specific link (start_node -> neighbor) has been visited?
                # Hard to track links without IDs. 
                # Let's just traverse. If we hit a node that is 'smaller' than start_node, skip to avoid double counting?
                # Or just add all and simplify later.
                
                path_nodes = [start_node]
                path_len = 0
                
                prev_r, prev_c = sr, sc
                curr_r, curr_c = curr_r, curr_c
                
                # Distance for first step
                dist = np.sqrt((curr_r - prev_r)**2 + (curr_c - prev_c)**2)
                path_len += dist
                
                # Traverse until we hit a node or dead end
                # limit steps to avoid infinite loops if any
                while (curr_r, curr_c) not in node_set:
                    path_nodes.append((curr_r, curr_c))
                    
                    # Find next pixel
                    found_next = False
                    for ddr, ddc in offsets:
                        nr, nc = curr_r + ddr, curr_c + ddc
                        if (nr, nc) != (prev_r, prev_c) and (nr, nc) in skel_set:
                            # Found next step
                            dist = np.sqrt((nr - curr_r)**2 + (nc - curr_c)**2)
                            path_len += dist
                            prev_r, prev_c = curr_r, curr_c
                            curr_r, curr_c = nr, nc
                            found_next = True
                            break
                    
                    if not found_next:
                        # Dead end that is not in node_set? Should not happen if endpoints are nodes.
                        # But maybe isolated cycle?
                        break
                
                end_node = (curr_r, curr_c)
                path_nodes.append(end_node)
                
                # --- SUBDIVISION LOGIC ---
                # Check if we should subdivide this path into smaller segments
                # to allow agents/signboards to exist along the corridor, not just at ends.
                
                segment_length_threshold = 30.0 # Create a node every ~30 pixels
                
                if path_len > segment_length_threshold:
                    # We need to split this edge
                    # path_nodes contains coordinates in order
                    
                    current_segment_start = start_node
                    current_dist_acc = 0.0
                    
                    # Iterate through path to find split points
                    for i in range(1, len(path_nodes)):
                        p_prev = path_nodes[i-1]
                        p_curr = path_nodes[i]
                        d = np.sqrt((p_curr[0]-p_prev[0])**2 + (p_curr[1]-p_prev[1])**2)
                        current_dist_acc += d
                        
                        if current_dist_acc >= segment_length_threshold:
                            # Found a split point
                            # Make p_curr a new node
                            split_node = p_curr
                            
                            # Add to graph
                            G.add_node(split_node)
                            if distance_map is not None:
                                r, c = split_node
                                rmin, rmax = max(0, r-3), min(h, r+4)
                                cmin, cmax = max(0, c-3), min(w, c+4)
                                G.nodes[split_node]['width'] = float(np.mean(distance_map[rmin:rmax, cmin:cmax]))
                            
                            # Add edge from previous segment start
                            if not G.has_edge(current_segment_start, split_node):
                                G.add_edge(current_segment_start, split_node, weight=current_dist_acc)
                                
                            # Reset for next segment
                            current_segment_start = split_node
                            current_dist_acc = 0.0
                            
                    # Add final segment to end_node
                    if current_segment_start != end_node:
                         if not G.has_edge(current_segment_start, end_node):
                                G.add_edge(current_segment_start, end_node, weight=current_dist_acc)
                                
                else:
                    # Short path, add standard edge
                    if not G.has_edge(start_node, end_node):
                        G.add_edge(start_node, end_node, weight=path_len)
                    
    print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G

def visualize_graph(original_img, G, output_path):
    print("Visualizing graph...")
    
    # We are already working with the resized image dimensions in G (nodes are (y,x) from resized img)
    # So we don't need to scale G's coordinates, but we should use the resized image for background if available.
    # original_img passed here *is* the resized one from load_and_preprocess? 
    # Wait, load_and_preprocess returns the numpy array of the *resized* image if it was resized.
    # Yes: img = np.array(pil_img) after resize block.
    
    plt.figure(figsize=(12, 12))
    plt.imshow(original_img, cmap='gray')
    
    # Draw edges
    for u, v, data in G.edges(data=True):
        y1, x1 = u
        y2, x2 = v
        plt.plot([x1, x2], [y1, y2], c='red', linewidth=2, alpha=0.7)
        
    # Draw nodes
    for node in G.nodes():
        y, x = node
        plt.plot(x, y, 'bo', markersize=3)
        
    plt.title("Extracted Navigation Graph")
    plt.axis('off')
    plt.savefig(output_path)
    plt.close() # Close to free memory
    print(f"Graph visualization saved to {output_path}")

def save_graph_json(G, output_path):
    # Convert graph to serializable format
    nodes = []
    # Map node tuples to string IDs
    
    for n in G.nodes():
        node_data = {"id": f"{n[0]},{n[1]}", "y": int(n[0]), "x": int(n[1])}
        if 'type' in G.nodes[n]:
            node_data['type'] = G.nodes[n]['type']
        if 'width' in G.nodes[n]:
            node_data['width'] = G.nodes[n]['width']
        nodes.append(node_data)
        
    edges = []
    for u, v, data in G.edges(data=True):
        edges.append({
            "source": f"{u[0]},{u[1]}",
            "target": f"{v[0]},{v[1]}",
            "weight": float(data['weight'])
        })
        
    data = {"nodes": nodes, "edges": edges}
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Graph data saved to {output_path}")

import argparse

def main():
    parser = argparse.ArgumentParser(description="Extract graph from floor plan image.")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("--output_json", default="graph_data.json", help="Path to output JSON")
    parser.add_argument("--output_img", default="graph_overlay.png", help="Path to output visualization")
    args = parser.parse_args()
    
    image_path = args.image_path
    if not os.path.exists(image_path):
        print(f"Error: {image_path} not found.")
        return

    # 1. Preprocess
    try:
        img_resized, binary_navigable, scale_factor = load_and_preprocess(image_path)
    except Exception as e:
        print(e)
        return
    
    # 2. Skeletonize
    skeleton = extract_skeleton(binary_navigable)
    
    # Compute distance transform
    distance_map = cv2.distanceTransform(binary_navigable.astype(np.uint8), cv2.DIST_L2, 5)
    
    # 3. Convert to Graph (Tracing)
    G = find_nodes_and_edges(skeleton, distance_map)
    
    # 4. Detect Exits (Green and Red markers)
    # Reload generic color image for detection
    img_color = cv2.imread(image_path)
    # Resize to match the processing scale
    if scale_factor != 1.0:
        img_color = cv2.resize(img_color, (img_resized.shape[1], img_resized.shape[0]))
    
    # Convert to HSV
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    
    # Define Green Range (Exits)
    # Hue 40-80 is typical green
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    
    # Find connected components for green blobs
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_green, connectivity=8)
    
    exit_nodes = []
    
    # For each green blob, find nearest graph node
    # Nodes in G are tuples (r, c) which correspond to (y, x)
    node_coords = np.array([(n[0], n[1]) for n in G.nodes()])
    node_ids = list(G.nodes())
    
    # If we have green blobs and nodes
    if num_labels > 1 and len(node_ids) > 0:
        print(f"Found {num_labels-1} potential green exit markers.")
        for i in range(1, num_labels): # Skip background 0
            # Centroid of the blob
            cx, cy = centroids[i]
            
            # Find nearest node
            # (y, x) format for nodes
            dists = np.sqrt((node_coords[:,0] - cy)**2 + (node_coords[:,1] - cx)**2)
            min_idx = np.argmin(dists)
            nearest_dist = dists[min_idx]
            
            # Accept if reasonably close (e.g. within 50 pixels)
            if nearest_dist < 100:
                nid = node_ids[min_idx]
                G.nodes[nid]['type'] = 'exit'
                exit_nodes.append(nid)
                print(f"  Marker {i} mapped to node {nid} (dist={nearest_dist:.1f})")
    
    if exit_nodes:
        print(f"Identified {len(exit_nodes)} explicit exits from green markers.")
    else:
        print("No green exit markers found. Will rely on heuristic simulation.")

    # 4. Save and Visualize
    save_graph_json(G, args.output_json)
    visualize_graph(img_resized, G, args.output_img)

    
if __name__ == "__main__":
    main()
