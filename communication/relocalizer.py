#!/usr/bin/env python3
"""
Latent-Space Relocalizer
Matches UAV anchors to UGV local hypotheses
"""

import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
import json

class LatentRelocalizer:
    """
    Performs relocalization by matching latent anchors
    ŷ = argmin_y ||z_UGV(y) - z_UAV*||²
    """
    
    def __init__(self, model, latent_dim=64, history_length=10):
        self.model = model
        self.latent_dim = latent_dim
        self.history_length = history_length
        
        # Store local hypotheses
        self.hypotheses = deque(maxlen=history_length)
        self.uav_anchor = None
        
        # Drift correction
        self.cumulative_drift = np.zeros(3)  # [x, y, theta]
        self.correction_history = []
        
    def update_uav_anchor(self, anchor):
        """Receive UAV anchor during communication window"""
        if isinstance(anchor, list):
            anchor = np.array(anchor)
        self.uav_anchor = anchor
        
    def add_hypothesis(self, graph, pose):
        """
        Add local graph hypothesis with associated pose
        
        Args:
            graph: semantic graph dict
            pose: [x, y, theta] in robot frame
        """
        # Encode graph to latent anchor
        with torch.no_grad():
            # Convert graph to tensor format
            graph_tensor = self._graph_to_tensor(graph)
            if graph_tensor['nodes'].shape[0] == 0:
                return
            
            # Forward pass
            z = self.model(graph_tensor).cpu().numpy()
        
        self.hypotheses.append({
            'anchor': z,
            'pose': np.array(pose),
            'timestamp': len(self.hypotheses)
        })
    
    def relocalize(self):
        """
        Find best matching hypothesis
        Returns corrected pose if match found
        """
        if self.uav_anchor is None or len(self.hypotheses) == 0:
            return None
        
        # Find best match
        best_match = None
        best_distance = float('inf')
        
        for hyp in self.hypotheses:
            # Compute Euclidean distance in latent space
            distance = np.linalg.norm(hyp['anchor'] - self.uav_anchor)
            
            if distance < best_distance:
                best_distance = distance
                best_match = hyp
        
        # Threshold check
        if best_distance > 2.0:  # Threshold in latent space
            return None
        
        # Compute drift correction
        corrected_pose = best_match['pose']
        
        return {
            'pose': corrected_pose,
            'confidence': 1.0 / (1.0 + best_distance),
            'distance': best_distance
        }
    
    def apply_correction(self, current_pose, correction):
        """
        Apply drift correction as bounded state reset
        """
        if correction is None:
            return current_pose
        
        # Compute offset
        offset = correction['pose'] - current_pose
        
        # Update cumulative drift
        self.cumulative_drift += offset
        self.correction_history.append({
            'timestamp': len(self.correction_history),
            'offset': offset.tolist(),
            'confidence': correction['confidence']
        })
        
        return correction['pose']
    
    def _graph_to_tensor(self, graph):
        """Convert graph dict to tensor format for model"""
        import torch
        
        nodes = graph.get('nodes', [])
        edges = graph.get('edges', [])
        
        if len(nodes) == 0:
            return {
                'nodes': torch.zeros(0, 10),
                'edges': torch.zeros(2, 0, dtype=torch.long),
                'edge_attrs': torch.zeros(0, 3)
            }
        
        # Build node features
        node_features = []
        for node in nodes:
            feature = node.get('feature', [0] * 10)
            node_features.append(feature)
        
        node_features = torch.tensor(node_features, dtype=torch.float32)
        
        # Build edges
        if len(edges) == 0:
            edges_tensor = torch.zeros(2, 0, dtype=torch.long)
            edge_attrs = torch.zeros(0, 3)
        else:
            edge_list = []
            edge_attrs = []
            for edge in edges:
                edge_list.append([edge['source'], edge['target']])
                edge_attrs.append([edge['distance'], edge['cos_theta'], edge['sin_theta']])
            
            edges_tensor = torch.tensor(edge_list, dtype=torch.long).t()
            edge_attrs = torch.tensor(edge_attrs, dtype=torch.float32)
        
        return {
            'nodes': node_features,
            'edges': edges_tensor,
            'edge_attrs': edge_attrs
        }
    
    def get_statistics(self):
        """Return relocalization statistics"""
        return {
            'num_hypotheses': len(self.hypotheses),
            'cumulative_drift': self.cumulative_drift.tolist(),
            'num_corrections': len(self.correction_history),
            'avg_confidence': np.mean([c['confidence'] for c in self.correction_history]) if self.correction_history else 0
        }
