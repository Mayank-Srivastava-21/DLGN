#!/usr/bin/env python3
"""
Offline Batch Experiment for Paper Results
Simulates navigation, drift, and DLGN correction without live ROS 2 topics
"""
import torch
import numpy as np
import json
import os
import sys
from datetime import datetime

# Add path
sys.path.insert(0, os.path.expanduser('~/dl'))

from dlg_network.model import DLGN, build_graph_tensor
from perception.graph_builder import SemanticGraphBuilder

class OfflineExperiment:
    def __init__(self, duration=300, dt=0.5, packet_loss=0.9):
        self.duration = duration
        self.dt = dt
        self.packet_loss = packet_loss
        self.steps = int(duration / dt)
        
        # Initialize Model
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = DLGN(node_feat_dim=10, edge_dim=3, hidden_dim=128, latent_dim=64, num_layers=3)
        self.model.to(self.device)
        self.model.eval()
        
        self.graph_builder = SemanticGraphBuilder(k_neighbors=3)
        
        # Data storage
        self.gt_trajectory = []
        self.est_trajectory = []
        self.corrections = []
        self.packet_stats = {'sent': 0, 'received': 0}
        
        # State
        self.true_pose = np.array([0.0, 0.0, 0.0])  # x, y, theta
        self.est_pose = np.array([0.0, 0.0, 0.0])
        self.drift = np.array([0.0, 0.0, 0.0])
        
        # Map landmarks (static anchors)
        self.landmarks = [
            {'class': 'cone', 'pos': np.array([10.0, 10.0])},
            {'class': 'barrier', 'pos': np.array([20.0, 5.0])},
            {'class': 'car', 'pos': np.array([30.0, 15.0])},
            {'class': 'pillar', 'pos': np.array([40.0, 0.0])},
        ]

    def simulate_motion(self, step):
        """Simulate robot moving with some noise"""
        # Simple circular path + forward
        speed = 1.0
        turn_rate = 0.1
        
        # Ground Truth Motion
        self.true_pose[0] += speed * np.cos(self.true_pose[2]) * self.dt
        self.true_pose[1] += speed * np.sin(self.true_pose[2]) * self.dt
        self.true_pose[2] += turn_rate * self.dt
        
        # Estimated Motion (with drift)
        drift_noise = np.random.normal(0, 0.05, 3)  # Odometry noise
        self.est_pose[0] += (speed * np.cos(self.est_pose[2]) + drift_noise[0]) * self.dt
        self.est_pose[1] += (speed * np.sin(self.est_pose[2]) + drift_noise[1]) * self.dt
        self.est_pose[2] += (turn_rate + drift_noise[2]) * self.dt
        
        # Accumulate drift
        self.drift = self.est_pose - self.true_pose

    def generate_detections(self, pose):
        """Generate synthetic detections based on proximity to landmarks"""
        detections = []
        for lm in self.landmarks:
            dist = np.linalg.norm(pose[:2] - lm['pos'])
            if dist < 15.0:  # Detection range
                # Add noise to relative position
                noise = np.random.normal(0, 0.5, 2)
                rel_pos = lm['pos'] - pose[:2] + noise
                # Convert to image-like coordinates (simple projection)
                img_x = (rel_pos[0] / 20.0) * 320 + 320
                img_y = (rel_pos[1] / 20.0) * 240 + 240
                
                detections.append({
                    'class_name': lm['class'],
                    'confidence': np.random.uniform(0.7, 0.99),
                    'center': [float(img_x), float(img_y)]
                })
        return detections

    def run_correction(self, step):
        """Simulate UAV communication and DLGN correction"""
        self.packet_stats['sent'] += 1
        
        # Simulate Packet Loss
        if np.random.random() > self.packet_loss:
            self.packet_stats['received'] += 1
            
            # Generate detections from "UAV" (Ground Truth based)
            uav_detections = self.generate_detections(self.true_pose)
            uav_graph = self.graph_builder.build_graph(uav_detections)
            
            if uav_graph['num_nodes'] > 1:
                uav_tensor = build_graph_tensor(uav_detections)
                # Move to device
                for k in uav_tensor:
                    if isinstance(uav_tensor[k], torch.Tensor):
                        uav_tensor[k] = uav_tensor[k].to(self.device)
                
                # Get UAV Anchor
                with torch.no_grad():
                    uav_anchor = self.model(uav_tensor).cpu().numpy()
                
                # Generate detections from "UGV" (Estimated pose based)
                ugv_detections = self.generate_detections(self.est_pose)
                ugv_graph = self.graph_builder.build_graph(ugv_detections)
                
                if ugv_graph['num_nodes'] > 1:
                    ugv_tensor = build_graph_tensor(ugv_detections)
                    for k in ugv_tensor:
                        if isinstance(ugv_tensor[k], torch.Tensor):
                            ugv_tensor[k] = ugv_tensor[k].to(self.device)
                    
                    # Get UGV Anchor
                    with torch.no_grad():
                        ugv_anchor = self.model(ugv_tensor).cpu().numpy()
                    
                    # Compare Anchors
                    dist = np.linalg.norm(uav_anchor - ugv_anchor)
                    
                    # If match found (threshold)
                    if dist < 2.0:
                        # Apply Correction (reduce drift)
                        correction_factor = 0.8
                        self.est_pose = self.est_pose - (self.drift * correction_factor)
                        self.corrections.append({
                            'step': step,
                            'drift_before': float(np.linalg.norm(self.drift)),
                            'anchor_distance': float(dist)
                        })
                        return True
        return False

    def run(self):
        print(f"Starting Offline Experiment (Steps: {self.steps})...")
        for step in range(self.steps):
            # 1. Move
            self.simulate_motion(step)
            
            # 2. Try Correction
            self.run_correction(step)
            
            # 3. Log Data
            self.gt_trajectory.append(self.true_pose.copy().tolist())
            self.est_trajectory.append(self.est_pose.copy().tolist())
            
            if step % 50 == 0:
                print(f"Step {step}/{self.steps}, Drift: {np.linalg.norm(self.drift):.2f}m")
        
        self.save_results()

    def save_results(self):
        os.makedirs('results', exist_ok=True)
        filename = f"results/offline_exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        data = {
            'parameters': {
                'duration': self.duration,
                'packet_loss': self.packet_loss,
                'steps': self.steps
            },
            'ground_truth': self.gt_trajectory,
            'estimated': self.est_trajectory,
            'corrections': self.corrections,
            'packet_stats': self.packet_stats,
            'final_drift': float(np.linalg.norm(self.drift))
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Results saved to {filename}")

if __name__ == '__main__':
    exp = OfflineExperiment(duration=100, packet_loss=0.9)  # 100 seconds sim
    exp.run()
