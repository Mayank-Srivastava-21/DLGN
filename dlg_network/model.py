#!/usr/bin/env python3
"""
Decentralized Latent Graph Network (DLGN)
Graph Convolutional Network for Semantic Anchor Generation
Supports ablation studies via use_edge_attrs parameter
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class EdgeMLP(nn.Module):
    """MLP for encoding edge attributes"""
    
    def __init__(self, edge_dim=3, hidden_dim=32, output_dim=64):
        super().__init__()
        if edge_dim > 0:
            self.mlp = nn.Sequential(
                nn.Linear(edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            )
        else:
            self.mlp = None
    
    def forward(self, edge_attrs):
        if self.mlp is not None and edge_attrs.shape[1] > 0:
            return self.mlp(edge_attrs)
        else:
            # Return ones with correct shape when no edge attributes
            return torch.ones(edge_attrs.shape[0], self.mlp[-1].out_features if self.mlp else 64, 
                            device=edge_attrs.device)


class GraphConvLayer(nn.Module):
    """
    Graph Convolution Layer with edge-aware aggregation
    h_i^(l+1) = σ(∑_{j∈N(i)} (1/c_ij) · W^(l) h_j^(l) ⊙ φ(a_ij))
    
    Handles edge_dim=0 for ablation studies
    """
    
    def __init__(self, in_dim, out_dim, edge_dim=3):
        super().__init__()
        self.weight = nn.Linear(in_dim, out_dim, bias=False)
        self.edge_dim = edge_dim
        
        # Only create edge_mlp if edge_dim > 0
        if edge_dim > 0:
            self.edge_mlp = EdgeMLP(edge_dim, out_dim // 2, out_dim)
            self.use_edge_attrs = True
        else:
            self.edge_mlp = None
            self.use_edge_attrs = False
        
        self.activation = nn.ReLU()
        self.norm = nn.LayerNorm(out_dim)
    
    def forward(self, node_features, edge_indices, edge_attrs, num_nodes):
        """
        Args:
            node_features: [N, in_dim]
            edge_indices: [2, E]
            edge_attrs: [E, edge_dim] or [E, 0] if no edge attributes
            num_nodes: int
        """
        # Transform node features: W^(l) h_j
        transformed = self.weight(node_features)  # [N, out_dim]
        
        # Encode edges: φ(a_ij) - only if edge attributes exist
        if self.use_edge_attrs and edge_attrs.shape[1] > 0:
            edge_weights = self.edge_mlp(edge_attrs)  # [E, out_dim]
        else:
            # Use uniform weights when no edge attributes
            edge_weights = torch.ones(
                edge_indices.shape[1], 
                transformed.shape[1], 
                device=node_features.device
            )
        
        # Message passing
        messages = torch.zeros(num_nodes, transformed.shape[1], device=node_features.device)
        
        for e_idx, (src, dst) in enumerate(edge_indices.t()):
            # element-wise multiplication: W h_j ⊙ φ(a_ij)
            msg = transformed[src] * edge_weights[e_idx]
            messages[dst] += msg
        
        # Normalize (simplified - degree normalization)
        degrees = torch.bincount(edge_indices[1], minlength=num_nodes).float().clamp(min=1)
        messages = messages / degrees.unsqueeze(1)
        
        # Activation and residual
        output = self.activation(messages)
        output = self.norm(output)
        
        return output


class DLGN(nn.Module):
    """
    Decentralized Latent Graph Network
    Encodes semantic graph to compact latent anchor z ∈ ℝ^k
    
    Supports ablation via:
    - edge_dim=0: No edge attributes
    - num_layers=0: MLP-only (no graph convolutions)
    """
    
    def __init__(self, node_feat_dim, edge_dim=3, hidden_dim=128, latent_dim=64, num_layers=3):
        super().__init__()
        
        self.node_feat_dim = node_feat_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.edge_dim = edge_dim
        
        # Input projection
        self.input_proj = nn.Linear(node_feat_dim, hidden_dim)
        
        # Graph convolution layers (or empty if num_layers=0)
        if num_layers > 0:
            self.convs = nn.ModuleList([
                GraphConvLayer(hidden_dim, hidden_dim, edge_dim)
                for _ in range(num_layers)
            ])
        else:
            self.convs = None
        
        # Readout: global mean pooling + MLP
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # For contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim)
        )
    
    def forward(self, graph):
        """
        Args:
            graph: dict with:
                - nodes: [N, node_feat_dim]
                - edges: [2, E]
                - edge_attrs: [E, edge_dim] or [E, 0]
        
        Returns:
            z: latent anchor [latent_dim]
        """
        node_features = graph['nodes']
        edge_indices = graph['edges']
        edge_attrs = graph['edge_attrs']
        
        # Handle empty graph
        if node_features.shape[0] == 0:
            return torch.zeros(self.latent_dim, device=node_features.device)
        
        # Input projection
        h = self.input_proj(node_features)  # [N, hidden_dim]
        
        # Graph convolutions (if enabled)
        if self.convs is not None:
            for conv in self.convs:
                h = conv(h, edge_indices, edge_attrs, node_features.shape[0])
        
        # Global mean pooling (permutation invariant)
        z = torch.mean(h, dim=0)  # [hidden_dim]
        
        # Readout to latent space
        z = self.readout(z)  # [latent_dim]
        
        return z
    
    def forward_projection(self, graph):
        """Forward pass with projection head for contrastive learning"""
        z = self.forward(graph)
        return z, self.projection_head(z)
    
    def compute_similarity(self, z1, z2):
        """Compute cosine similarity between latent anchors"""
        return F.cosine_similarity(z1.unsqueeze(0), z2.unsqueeze(0))


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for matching locations
    L = y * ||z_a - z_b||² + (1-y) * max(0, m - ||z_a - z_b||)²
    """
    
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, z_a, z_b, label):
        """
        Args:
            z_a, z_b: latent embeddings
            label: 1 for positive pair, 0 for negative pair
        """
        distance = torch.norm(z_a - z_b, p=2, dim=-1)
        
        positive_loss = label * distance ** 2
        negative_loss = (1 - label) * torch.clamp(self.margin - distance, min=0) ** 2
        
        loss = torch.mean(positive_loss + negative_loss)
        
        return loss


def build_graph_tensor(detections, k_neighbors=3, use_edge_attrs=True):
    """
    Convert detection list to graph tensor format
    
    Args:
        detections: List of detection dicts with class_name, confidence, center
        k_neighbors: Number of neighbors for k-NN graph construction
        use_edge_attrs: If False, returns empty edge_attrs for ablation studies
    
    Returns:
        dict with:
            'nodes': tensor [N, node_feat_dim]
            'edges': tensor [2, E]
            'edge_attrs': tensor [E, 3] or [E, 0] if use_edge_attrs=False
    """
    from sklearn.neighbors import NearestNeighbors
    
    # Handle empty detections
    if len(detections) < 2:
        edge_dim = 3 if use_edge_attrs else 0
        return {
            'nodes': torch.zeros(0, 10),  # 9 semantic classes + 1 confidence
            'edges': torch.zeros(2, 0, dtype=torch.long),
            'edge_attrs': torch.zeros(0, edge_dim)
        }
    
    # Semantic classes for one-hot encoding
    semantic_classes = ['cone', 'barrier', 'car', 'pillar', 'traffic_light',
                        'stop_sign', 'person', 'vehicle', 'unknown']
    class_to_idx = {c: i for i, c in enumerate(semantic_classes)}
    
    # Build node features and positions
    nodes = []
    positions = []
    
    for det in detections:
        # Map class name to semantic class
        class_name = det.get('class_name', 'unknown')
        semantic_class = 'unknown'
        for anchor in ['cone', 'barrier', 'car', 'pillar', 'traffic_light', 'stop_sign']:
            if anchor in class_name.lower():
                semantic_class = anchor
                break
        
        # One-hot encoding for semantic class
        one_hot = np.zeros(len(semantic_classes))
        if semantic_class in class_to_idx:
            one_hot[class_to_idx[semantic_class]] = 1.0
        else:
            one_hot[class_to_idx['unknown']] = 1.0
        
        # Add confidence score
        confidence = det.get('confidence', 0.5)
        
        # Feature vector: [one_hot(9), confidence(1)] = 10-dim
        feature = np.concatenate([one_hot, [confidence]])
        nodes.append(feature)
        
        # Store position for edge building
        center = det.get('center', [0, 0])
        positions.append(center)
    
    # Convert to tensors
    nodes = torch.tensor(np.array(nodes), dtype=torch.float32)
    positions = np.array(positions)
    
    # Build edges with k-NN
    if len(positions) > k_neighbors:
        nbrs = NearestNeighbors(
            n_neighbors=min(k_neighbors + 1, len(positions)), 
            metric='euclidean'
        )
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
    
    # Build edge list and attributes
    edges = []
    edge_attrs = []
    
    for i in range(len(positions)):
        for j_idx, j in enumerate(indices[i]):
            if i != j:
                d = distances[i][j_idx]
                dx = positions[j][0] - positions[i][0]
                dy = positions[j][1] - positions[i][1]
                theta = np.arctan2(dy, dx)
                
                edges.append([i, j])
                
                # Only add edge attributes if requested
                if use_edge_attrs:
                    edge_attrs.append([d, np.cos(theta), np.sin(theta)])
    
    # Convert edges to tensor [2, E]
    edges = torch.tensor(edges, dtype=torch.long).t() if edges else torch.zeros(2, 0, dtype=torch.long)
    
    # Convert edge attributes to tensor
    if use_edge_attrs and len(edge_attrs) > 0:
        edge_attrs = torch.tensor(np.array(edge_attrs), dtype=torch.float32)
    else:
        # Empty edge attributes with correct shape [E, 0]
        edge_attrs = torch.zeros(len(edges[0]) if edges.numel() > 0 else 0, 0)
    
    return {
        'nodes': nodes,
        'edges': edges,
        'edge_attrs': edge_attrs
    }