#!/usr/bin/env python3
"""
Semantic Graph Builder - Converts detections to k-NN graph
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
import json
import math

class SemanticGraphBuilder:
    """
    Builds attributed graphs from object detections
    Graph: nodes = semantic entities, edges = spatial relations
    """
    
    def __init__(self, k_neighbors=3):
        self.k = k_neighbors
        
        # Semantic class encoding (one-hot like)
        self.semantic_classes = [
            'cone', 'barrier', 'car', 'pillar', 'traffic_light',
            'stop_sign', 'person', 'vehicle', 'unknown'
        ]
        self.class_to_idx = {c: i for i, c in enumerate(self.semantic_classes)}
    
    def build_graph(self, detections, robot_pose=None):
        """
        Build graph from detections
        
        Args:
            detections: List of dicts with bbox, class_name, confidence, center
            robot_pose: [x, y, theta] in world frame (optional)
        
        Returns:
            dict: Graph with nodes and edges
        """
        if len(detections) < 2:
            return self._empty_graph()
        
        # Extract node features
        nodes = []
        positions = []
        
        for i, det in enumerate(detections):
            # Node feature vector x_i
            feature = self._compute_node_feature(det)
            
            # Position in image coordinates (normalized)
            pos = np.array(det['center'])
            positions.append(pos)
            
            nodes.append({
                'id': i,
                'class': det['class_name'],
                'confidence': det['confidence'],
                'feature': feature.tolist(),
                'position': pos.tolist()
            })
        
        positions = np.array(positions)
        
        # Build k-NN edges
        if len(positions) > self.k:
            nbrs = NearestNeighbors(n_neighbors=min(self.k + 1, len(positions)), metric='euclidean')
            nbrs.fit(positions)
            distances, indices = nbrs.kneighbors(positions)
        else:
            # Full connectivity for small graphs
            indices = []
            distances = []
            for i in range(len(positions)):
                neighbors = [j for j in range(len(positions)) if j != i]
                indices.append(neighbors)
                dists = [np.linalg.norm(positions[i] - positions[j]) for j in neighbors]
                distances.append(dists)
        
        # Build edges
        edges = []
        for i in range(len(nodes)):
            for j_idx, j in enumerate(indices[i]):
                if i != j:
                    d = distances[i][j_idx]
                    # Compute relative bearing angle
                    dx = positions[j][0] - positions[i][0]
                    dy = positions[j][1] - positions[i][1]
                    theta = math.atan2(dy, dx)
                    
                    edges.append({
                        'source': i,
                        'target': j,
                        'distance': float(d),
                        'cos_theta': float(math.cos(theta)),
                        'sin_theta': float(math.sin(theta))
                    })
        
        return {
            'nodes': nodes,
            'edges': edges,
            'num_nodes': len(nodes),
            'num_edges': len(edges)
        }
    
    def _compute_node_feature(self, detection):
        """
        Compute node feature vector x_i ∈ ℝ^d
        x_i = [one_hot(c_i), p_i]
        """
        class_name = detection['class_name']
        
        # Map to semantic classes
        semantic_class = class_name
        for anchor, target in self.semantic_anchors.items():
            if anchor in class_name.lower() or target in class_name.lower():
                semantic_class = anchor
                break
        
        # One-hot encoding
        one_hot = np.zeros(len(self.semantic_classes))
        if semantic_class in self.class_to_idx:
            one_hot[self.class_to_idx[semantic_class]] = 1.0
        else:
            one_hot[self.class_to_idx['unknown']] = 1.0
        
        # Confidence score
        confidence = detection['confidence']
        
        # Concatenate
        feature = np.concatenate([one_hot, [confidence]])
        
        return feature
    
    def _empty_graph(self):
        return {
            'nodes': [],
            'edges': [],
            'num_nodes': 0,
            'num_edges': 0
        }
    
    def to_message(self, graph, robot_id, timestamp):
        """Convert graph to serializable message"""
        return json.dumps({
            'robot_id': robot_id,
            'timestamp': timestamp,
            'graph': graph
        })


# Add semantic anchors mapping
SemanticGraphBuilder.semantic_anchors = {
    'cone': 'cone',
    'barrier': 'barrier',
    'vehicle': 'car',
    'pillar': 'pillar',
    'car': 'car',
    'truck': 'car'
}
