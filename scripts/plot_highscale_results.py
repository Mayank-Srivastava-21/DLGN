#!/usr/bin/env python3
"""
Plotting script for high-scale experiment results
Generates publication-quality figures
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.figsize': (8, 6),
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42  # For LaTeX compatibility
})

def load_latest_results(pattern='results/high_scale/full_results_*.json'):
    """Load the most recent results file"""
    files = glob.glob(pattern)
    if not files:
        print(f"No files matching {pattern}")
        return None
    latest = sorted(files)[-1]
    with open(latest, 'r') as f:
        return json.load(f), latest

def plot_ate_vs_packet_loss(data, save_path):
    """Plot ATE as function of packet loss rate"""
    packet_losses = [0.7, 0.85, 0.9, 0.95]
    
    means = []
    stds = []
    
    for pl in packet_losses:
        key = f'packet_loss_{pl}'
        if key in data['summary']:
            stats_data = data['summary'][key]['final_ate']
            means.append(stats_data['mean'])
            stds.append(stats_data['std'])
    
    if not means:
        print("No packet loss data found")
        return
    
    x = [pl * 100 for pl in packet_losses[:len(means)]]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(x, means, yerr=stds, marker='o', capsize=5, 
                linewidth=2, markersize=8, color='#2E86AB')
    
    ax.set_xlabel('Packet Loss Rate (%)')
    ax.set_ylabel('Final Absolute Trajectory Error (m)')
    ax.set_title('Localization Accuracy vs. Communication Reliability')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([65, 100])
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_ate_distribution(data, save_path):
    """Plot histogram of final ATE across all trials"""
    all_ates = [t['metrics']['final_ate'] for t in data['individual_trials']]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Histogram with KDE
    ax.hist(all_ates, bins=30, density=True, alpha=0.6, 
            color='#A23B72', edgecolor='black', label='Trials')
    
    # KDE curve
    kde = stats.gaussian_kde(all_ates)
    x_range = np.linspace(min(all_ates), max(all_ates), 100)
    ax.plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')
    
    # Statistics
    mean_ate = np.mean(all_ates)
    median_ate = np.median(all_ates)
    ax.axvline(mean_ate, color='blue', linestyle='--', label=f'Mean: {mean_ate:.2f}m')
    ax.axvline(median_ate, color='green', linestyle=':', label=f'Median: {median_ate:.2f}m')
    
    ax.set_xlabel('Final Absolute Trajectory Error (m)')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'Distribution of Final ATE\n({len(all_ates)} trials)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_corrections_vs_ate(data, save_path):
    """Plot relationship between corrections and final ATE"""
    corrections = [t['corrections']['count'] for t in data['individual_trials']]
    final_ates = [t['metrics']['final_ate'] for t in data['individual_trials']]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Scatter with transparency
    ax.scatter(corrections, final_ates, alpha=0.3, s=20, color='#06A77D')
    
    # Trend line
    z = np.polyfit(corrections, final_ates, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(corrections), max(corrections), 100)
    ax.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Trend: y={z[0]:.3f}x+{z[1]:.2f}')
    
    ax.set_xlabel('Number of Successful Corrections')
    ax.set_ylabel('Final Absolute Trajectory Error (m)')
    ax.set_title('Effect of Relocalization on Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Correlation coefficient
    #corr, _ = np.corrcoef(corrections, final_ates)
    #ax.text(0.05, 0.95, f'Correlation: {corr[0,1]:.3f}', 
    #        transform=ax.transAxes, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # Correlation coefficient (handle 1D/2D output)
    corr_matrix = np.corrcoef(corrections, final_ates)
    if corr_matrix.ndim == 2:
        corr_val = corr_matrix[0, 1]
    else:
        corr_val = corr_matrix[0] if len(corr_matrix) > 1 else 0.0
    ax.text(0.05, 0.95, f'Correlation: {corr_val:.3f}', 
            transform=ax.transAxes, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_environment_comparison(data, save_path):
    """Compare performance across different environments"""
    envs = ['disaster_1', 'disaster_2', 'disaster_3']
    labels = ['Dense Urban', 'Sparse Open', 'Mixed Complex']
    
    means = []
    stds = []
    
    for env in envs:
        key = f'env_{env}'
        if key in data['summary']:
            means.append(data['summary'][key]['final_ate_mean'])
            stds.append(data['summary'][key]['final_ate_std'])
    
    if not means:
        return
    
    x_pos = np.arange(len(envs))
    
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, 
                  color=['#E63946', '#F1FAEE', '#A8DADC'], edgecolor='black')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('Final ATE (m)')
    ax.set_title('Performance Across Environment Types')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std,
                f'{mean:.2f}±{std:.2f}', ha='center', va='bottom')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_speed_sensitivity(data, save_path):
    """Plot ATE vs. robot speed"""
    speeds = [0.5, 1.0, 1.5]
    speed_data = {}
    
    # Group by speed
    for trial in data['individual_trials']:
        speed = trial['config']['speed']
        if speed not in speed_data:
            speed_data[speed] = []
        speed_data[speed].append(trial['metrics']['final_ate'])
    
    means = [np.mean(speed_data[s]) for s in speeds if s in speed_data]
    stds = [np.std(speed_data[s]) for s in speeds if s in speed_data]
    
    if not means:
        return
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(speeds, means, yerr=stds, marker='s', capsize=5,
                linewidth=2, markersize=8, color='#457B9D', linestyle='-')
    
    ax.set_xlabel('Robot Speed (m/s)')
    ax.set_ylabel('Final Absolute Trajectory Error (m)')
    ax.set_title('Speed Sensitivity Analysis')
    ax.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def main():
    data, filename = load_latest_results()
    if not data:
        return
    
    base_name = filename.replace('.json', '').replace('results/high_scale/', '')
    print(f"Generating plots from: {filename}")
    
    plot_ate_vs_packet_loss(data, f'results/high_scale/{base_name}_packet_loss.png')
    plot_ate_distribution(data, f'results/high_scale/{base_name}_distribution.png')
    plot_corrections_vs_ate(data, f'results/high_scale/{base_name}_corrections.png')
    plot_environment_comparison(data, f'results/high_scale/{base_name}_environments.png')
    plot_speed_sensitivity(data, f'results/high_scale/{base_name}_speed.png')
    
    print("\n✅ All high-scale plots generated!")
    print(f"📁 Files in: results/high_scale/")

if __name__ == '__main__':
    main()
