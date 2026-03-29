#!/usr/bin/env python3
"""Minimal test without full ROS"""

import torch
import numpy as np
import sys
sys.path.insert(0, '.')

print("Testing imports...")

# Test DLGN
from dlg_network.model import DLGN, build_graph_tensor
print("✓ DLGN imported")

# Test graph builder
from perception.graph_builder import SemanticGraphBuilder
print("✓ Graph builder imported")

# Create dummy detections
dummy_detections = [
    {'class_name': 'cone', 'confidence': 0.9, 'center': [100, 200]},
    {'class_name': 'car', 'confidence': 0.85, 'center': [300, 250]},
    {'class_name': 'barrier', 'confidence': 0.8, 'center': [500, 180]},
]

# Build graph
builder = SemanticGraphBuilder()
graph = builder.build_graph(dummy_detections)
print(f"✓ Graph built: {graph['num_nodes']} nodes")

# Convert to tensor
graph_tensor = build_graph_tensor(dummy_detections)
print(f"✓ Graph tensor: nodes {graph_tensor['nodes'].shape}, edges {graph_tensor['edges'].shape}")

# Run model
model = DLGN(node_feat_dim=10, edge_dim=3, hidden_dim=64, latent_dim=32)
model.eval()
with torch.no_grad():
    z = model(graph_tensor)
print(f"✓ Latent anchor: {z.shape}")

print("\nAll tests passed! System ready.")
