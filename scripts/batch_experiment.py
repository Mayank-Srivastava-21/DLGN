#!/usr/bin/env python3
"""Run multiple trials for statistical analysis"""
import json
import numpy as np
import os
import sys
from datetime import datetime
sys.path.insert(0, os.path.expanduser('~/dl'))

from dlg_network.model import DLGN, build_graph_tensor
from perception.graph_builder import SemanticGraphBuilder

def run_single_trial(trial_id, duration=100, packet_loss=0.9):
    """Run one trial and return metrics"""
    np.random.seed(42 + trial_id)
    
    # Initialize components
    model = DLGN(node_feat_dim=10, edge_dim=3, hidden_dim=128, latent_dim=64)
    model.eval()
    builder = SemanticGraphBuilder(k_neighbors=3)
    
    # Simulation state
    true_pose = np.array([0.0, 0.0, 0.0])
    est_pose = np.array([0.0, 0.0, 0.0])
    drift_history = []
    corrections = 0
    packets_sent = 0
    packets_received = 0
    
    landmarks = [
        {'class': 'cone', 'pos': np.array([10.0, 10.0])},
        {'class': 'barrier', 'pos': np.array([20.0, 5.0])},
        {'class': 'car', 'pos': np.array([30.0, 15.0])},
    ]
    
    steps = int(duration / 0.5)
    for step in range(steps):
        # Motion with noise
        speed, turn_rate = 1.0, 0.1
        true_pose[0] += speed * np.cos(true_pose[2]) * 0.5
        true_pose[1] += speed * np.sin(true_pose[2]) * 0.5
        true_pose[2] += turn_rate * 0.5
        
        est_pose[0] += (speed * np.cos(est_pose[2]) + np.random.normal(0, 0.05)) * 0.5
        est_pose[1] += (speed * np.sin(est_pose[2]) + np.random.normal(0, 0.05)) * 0.5
        est_pose[2] += (turn_rate + np.random.normal(0, 0.02)) * 0.5
        
        drift = np.linalg.norm(est_pose[:2] - true_pose[:2])
        drift_history.append(drift)
        
        # Simulate communication & correction
        packets_sent += 1
        if np.random.random() > packet_loss:
            packets_received += 1
            # Simplified correction logic
            if drift > 0.5 and np.random.random() > 0.3:
                est_pose = est_pose - (est_pose - true_pose) * 0.7
                corrections += 1
    
    # Compute metrics
    final_ate = drift_history[-1]
    mean_ate = np.mean(drift_history)
    max_ate = np.max(drift_history)
    
    return {
        'trial_id': trial_id,
        'final_ate': final_ate,
        'mean_ate': mean_ate,
        'max_ate': max_ate,
        'corrections': corrections,
        'packet_success_rate': packets_received / max(1, packets_sent),
        'drift_history': drift_history
    }

def main():
    print("Running batch experiments (10 trials)...")
    results = []
    
    for i in range(10):
        print(f"Trial {i+1}/10...")
        result = run_single_trial(i)
        results.append(result)
    
    # Aggregate statistics
    final_ates = [r['final_ate'] for r in results]
    mean_ates = [r['mean_ate'] for r in results]
    corrections = [r['corrections'] for r in results]
    
    summary = {
        'timestamp': datetime.now().isoformat(),
        'num_trials': 10,
        'final_ate': {
            'mean': np.mean(final_ates),
            'std': np.std(final_ates),
            'min': np.min(final_ates),
            'max': np.max(final_ates)
        },
        'mean_ate': {
            'mean': np.mean(mean_ates),
            'std': np.std(mean_ates)
        },
        'corrections': {
            'mean': np.mean(corrections),
            'std': np.std(corrections)
        },
        'individual_trials': results
    }
    
    # Save
    os.makedirs('results', exist_ok=True)
    filename = f"results/batch_exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(filename, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✅ Batch results saved to {filename}")
    print(f"\n📊 Summary (90% packet loss):")
    print(f"   Final ATE: {summary['final_ate']['mean']:.2f}m ± {summary['final_ate']['std']:.2f}m")
    print(f"   Mean ATE:  {summary['mean_ate']['mean']:.2f}m ± {summary['mean_ate']['std']:.2f}m")
    print(f"   Corrections: {summary['corrections']['mean']:.1f} ± {summary['corrections']['std']:.1f} per trial")

if __name__ == '__main__':
    main()
