#!/usr/bin/env python3
"""
Generate IEEE-style plots from experiment results
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import os
import glob

def load_latest_results():
    files = glob.glob('results/offline_exp_*.json')
    if not files:
        print("No result files found! Run offline_experiment.py first.")
        return None
    latest = sorted(files)[-1]
    with open(latest, 'r') as f:
        return json.load(f), latest

def plot_trajectory(gt, est, save_path):
    gt = np.array(gt)
    est = np.array(est)
    
    plt.figure(figsize=(8, 6))
    plt.plot(gt[:, 0], gt[:, 1], 'g-', label='Ground Truth', linewidth=2)
    plt.plot(est[:, 0], est[:, 1], 'r--', label='Estimated (w/ Drift)', linewidth=2)
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('Robot Trajectory Comparison')
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()

def plot_ate(gt, est, save_path):
    gt = np.array(gt)
    est = np.array(est)
    ate = np.linalg.norm(gt[:, :2] - est[:, :2], axis=1)
    steps = np.arange(len(ate))
    
    plt.figure(figsize=(8, 6))
    plt.plot(steps, ate, 'b-', linewidth=2)
    plt.xlabel('Time Step')
    plt.ylabel('Absolute Trajectory Error (m)')
    plt.title('Localization Error Over Time')
    plt.grid(True)
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.close()

def main():
    data, filename = load_latest_results()
    if not data:
        return
    
    base_name = filename.replace('.json', '')
    
    print("Generating plots...")
    plot_trajectory(data['ground_truth'], data['estimated'], f'{base_name}_trajectory.png')
    plot_ate(data['ground_truth'], data['estimated'], f'{base_name}_ate.png')
    
    print("\nStatistics:")
    print(f"Packet Loss: {data['parameters']['packet_loss']*100}%")
    print(f"Corrections Applied: {len(data['corrections'])}")
    print(f"Final Drift: {data['final_drift']:.2f}m")

if __name__ == '__main__':
    main()
