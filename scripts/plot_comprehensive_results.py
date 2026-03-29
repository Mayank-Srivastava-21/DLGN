#!/usr/bin/env python3
"""
Comprehensive plotting for high-scale experiments
Generates publication-quality figures with detailed analysis
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from scipy import stats
from scipy.signal import savgol_filter
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'figure.figsize': (10, 7),
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42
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
    """Plot ATE as function of packet loss rate with confidence intervals"""
    packet_losses = [0.7, 0.85, 0.9, 0.95]
    
    means = []
    stds = []
    medians = []
    q25 = []
    q75 = []
    
    for pl in packet_losses:
        key = f'packet_loss_{pl}'
        if key in data['summary']:
            stats_data = data['summary'][key]['final_ate']
            means.append(stats_data['mean'])
            stds.append(stats_data['std'])
            medians.append(stats_data['median'])
            q25.append(stats_data.get('q25', stats_data['mean'] - stats_data['std']))
            q75.append(stats_data.get('q75', stats_data['mean'] + stats_data['std']))
    
    if not means:
        print("No packet loss data found")
        return
    
    x = [pl * 100 for pl in packet_losses[:len(means)]]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot mean with std error
    ax.errorbar(x, means, yerr=stds, marker='o', capsize=5, 
                linewidth=2.5, markersize=10, color='#2E86AB', 
                label='Mean ± Std', alpha=0.8)
    
    # Plot median with IQR
    ax.errorbar([xi + 2 for xi in x], medians, 
                yerr=[[m - q25[i] for i, m in enumerate(medians)], 
                      [q75[i] - m for i, m in enumerate(medians)]],
                marker='s', capsize=5, linewidth=2, markersize=8, 
                color='#E63946', label='Median (IQR)', alpha=0.7)
    
    ax.set_xlabel('Packet Loss Rate (%)', fontsize=13)
    ax.set_ylabel('Final Absolute Trajectory Error (m)', fontsize=13)
    ax.set_title('Localization Accuracy vs. Communication Reliability\n(2000s trials)', fontsize=14)
    ax.legend(loc='upper left', frameon=True)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([65, 100])
    
    # Add trend line
    z = np.polyfit(x, means, 1)
    p = np.poly1d(z)
    ax.plot(x, p(x), '--', color='gray', alpha=0.5, label=f'Trend: slope={z[0]:.3f}')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_ate_time_series(data, save_path, trial_idx=0):
    """Plot ATE evolution over time for sample trials"""
    trial = data['individual_trials'][trial_idx]
    times = np.array(trial['trajectories']['ground_truth']['x'])  # Use x as time proxy
    ate_history = np.array(trial['metrics']['ate_history'])
    
    # Smooth the ATE curve
    if len(ate_history) > 10:
        ate_smooth = savgol_filter(ate_history, 11, 3)
    else:
        ate_smooth = ate_history
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(times, ate_history, 'b-', alpha=0.3, label='Raw ATE', linewidth=1)
    ax.plot(times, ate_smooth, 'b-', linewidth=2.5, label='Smoothed ATE')
    
    # Mark corrections
    corrections = trial['corrections']['details']
    if corrections:
        corr_times = [c['time'] for c in corrections]
        corr_ates = [ate_history[min(int(t * 2), len(ate_history)-1)] for t in corr_times]
        ax.scatter(corr_times, corr_ates, c='red', s=100, marker='x', 
                  label='Corrections', zorder=5, linewidths=3)
    
    ax.set_xlabel('Time (s)', fontsize=13)
    ax.set_ylabel('Absolute Trajectory Error (m)', fontsize=13)
    ax.set_title(f'ATE Evolution Over Time (Trial {trial_idx + 1})\nDuration: 2000s', fontsize=14)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    # Add statistics
    stats_text = f'Mean ATE: {np.mean(ate_history):.2f}m\n'
    stats_text += f'Std ATE: {np.std(ate_history):.2f}m\n'
    stats_text += f'Final ATE: {ate_history[-1]:.2f}m\n'
    stats_text += f'Corrections: {len(corrections)}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            verticalalignment='top', fontsize=11)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_corrections_analysis(data, save_path):
    """Detailed analysis of correction effectiveness"""
    corrections_count = []
    final_ates = []
    avg_confidences = []
    
    for trial in data['individual_trials']:
        corrections_count.append(trial['corrections']['count'])
        final_ates.append(trial['metrics']['final_ate'])
        avg_confidences.append(trial['corrections']['avg_confidence'])
    
    corrections_count = np.array(corrections_count)
    final_ates = np.array(final_ates)
    avg_confidences = np.array(avg_confidences)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Corrections vs Final ATE (scatter with trend)
    ax1 = axes[0, 0]
    scatter = ax1.scatter(corrections_count, final_ates, c=avg_confidences, 
                         cmap='RdYlGn', alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Trend line
    z = np.polyfit(corrections_count, final_ates, 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, max(corrections_count), 100)
    ax1.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
    
    ax1.set_xlabel('Number of Successful Corrections', fontsize=12)
    ax1.set_ylabel('Final ATE (m)', fontsize=12)
    ax1.set_title('Correction Frequency vs. Accuracy', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add correlation (FIXED - handle 1D/2D array)
    corr_matrix = np.corrcoef(corrections_count, final_ates)
    if corr_matrix.ndim == 2 and corr_matrix.shape[0] > 1:
        corr_val = corr_matrix[0, 1]
    elif corr_matrix.ndim == 1 and len(corr_matrix) > 1:
        corr_val = corr_matrix[1]
    else:
        corr_val = 0.0
    
    ax1.text(0.05, 0.95, f'Correlation: {corr_val:.3f}', 
            transform=ax1.transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Histogram of corrections
    ax2 = axes[0, 1]
    ax2.hist(corrections_count, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Number of Corrections', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distribution of Correction Events', fontsize=13)
    ax2.grid(True, alpha=0.3)
    
    # 3. Confidence vs ATE reduction
    ax3 = axes[1, 0]
    ax3.scatter(avg_confidences, final_ates, alpha=0.6, color='green', s=50)
    ax3.set_xlabel('Average Correction Confidence', fontsize=12)
    ax3.set_ylabel('Final ATE (m)', fontsize=12)
    ax3.set_title('Confidence vs. Final Accuracy', fontsize=13)
    ax3.grid(True, alpha=0.3)
    
    # 4. Box plot of ATE by correction count bins
    ax4 = axes[1, 1]
    bins = [0, 2, 5, 10, 20, 100]
    bin_labels = ['0-2', '2-5', '5-10', '10-20', '20+']
    bin_data = []
    for i in range(len(bins)-1):
        mask = (corrections_count >= bins[i]) & (corrections_count < bins[i+1])
        if np.sum(mask) > 0:
            bin_data.append(final_ates[mask])
        else:
            bin_data.append([0])
    
    bp = ax4.boxplot(bin_data, labels=bin_labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax4.set_xlabel('Correction Count Range', fontsize=12)
    ax4.set_ylabel('Final ATE (m)', fontsize=12)
    ax4.set_title('ATE Distribution by Correction Frequency', fontsize=13)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_speed_sensitivity(data, save_path):
    """Plot ATE vs. robot speed with detailed analysis"""
    speeds = [0.5, 1.0, 1.5]
    speed_data = {}
    
    # Group by speed
    for trial in data['individual_trials']:
        speed = trial['config']['speed']
        if speed not in speed_data:
            speed_data[speed] = []
        speed_data[speed].append(trial['metrics']['final_ate'])
    
    means = []
    stds = []
    medians = []
    valid_speeds = []
    
    for s in speeds:
        if s in speed_data:
            valid_speeds.append(s)
            means.append(np.mean(speed_data[s]))
            stds.append(np.std(speed_data[s]))
            medians.append(np.median(speed_data[s]))
    
    if not means:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_pos = np.arange(len(valid_speeds))
    width = 0.35
    
    # Bar plot for mean
    bars1 = ax.bar(x_pos - width/2, means, width, yerr=stds, 
                   label='Mean ± Std', color='#457B9D', capsize=5)
    
    # Scatter for median
    ax.scatter(x_pos + width/2, medians, color='#E63946', s=100, 
              label='Median', marker='s', zorder=5)
    
    ax.set_xlabel('Robot Speed (m/s)', fontsize=13)
    ax.set_ylabel('Final Absolute Trajectory Error (m)', fontsize=13)
    ax.set_title('Speed Sensitivity Analysis\n(2000s trials)', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'{s:.1f}' for s in valid_speeds])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(valid_speeds, means, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(valid_speeds), max(valid_speeds), 100)
    ax.plot(x_line, p(x_line), '--', color='gray', alpha=0.7, 
           label=f'Linear fit: slope={z[0]:.2f} m/s')
    
    # Add value labels
    for bar, mean, std in zip(bars1, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.5,
               f'{mean:.1f}±{std:.1f}', ha='center', va='bottom', fontsize=10)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_environment_comparison(data, save_path):
    """Compare performance across different environments"""
    envs = ['disaster_1', 'disaster_2', 'disaster_3']
    labels = ['Dense Urban', 'Sparse Open', 'Mixed Complex']
    
    means = []
    stds = []
    medians = []
    
    for env in envs:
        key = f'env_{env}'
        if key in data['summary']:
            means.append(data['summary'][key]['final_ate_mean'])
            stds.append(data['summary'][key]['final_ate_std'])
            # Calculate median from individual trials
            env_trials = [t['metrics']['final_ate'] for t in data['individual_trials'] 
                         if t['config']['env_name'] == env]
            medians.append(np.median(env_trials))
    
    if not means:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_pos = np.arange(len(envs))
    width = 0.6
    
    # Create gradient colors
    colors = ['#E63946', '#A8DADC', '#457B9D']
    
    bars = ax.bar(x_pos, means, yerr=stds, capsize=8, color=colors, 
                  edgecolor='black', linewidth=1.5, alpha=0.8)
    
    # Add median markers
    ax.scatter(x_pos, medians, color='black', s=100, marker='*', zorder=5, 
              label='Median')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=12)
    ax.set_ylabel('Final ATE (m)', fontsize=13)
    ax.set_title('Performance Across Environment Types\n(2000s trials)', fontsize=14)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, mean, std, median in zip(bars, means, stds, medians):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.3,
               f'{mean:.2f}±{std:.2f}\n(med: {median:.2f})', 
               ha='center', va='bottom', fontsize=10)
    
    # Add statistical comparison
    if len(means) >= 2:
        stat_text = f'Max diff: {max(means) - min(means):.2f}m\n'
        stat_text += f'Variance: {np.std(means):.2f}m'
        ax.text(0.02, 0.98, stat_text, transform=ax.transAxes,
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               verticalalignment='top', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_distribution_detailed(data, save_path):
    """Detailed distribution analysis with KDE and statistics"""
    all_ates = [t['metrics']['final_ate'] for t in data['individual_trials']]
    all_ates = np.array(all_ates)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Histogram with KDE
    ax1 = axes[0, 0]
    ax1.hist(all_ates, bins=30, density=True, alpha=0.6, 
            color='#A23B72', edgecolor='black', label='Trials')
    
    # KDE curve
    kde = stats.gaussian_kde(all_ates)
    x_range = np.linspace(min(all_ates), max(all_ates), 100)
    ax1.plot(x_range, kde(x_range), 'r-', linewidth=2.5, label='KDE')
    
    # Statistics lines
    mean_ate = np.mean(all_ates)
    median_ate = np.median(all_ates)
    ax1.axvline(mean_ate, color='blue', linestyle='--', linewidth=2, label=f'Mean: {mean_ate:.2f}m')
    ax1.axvline(median_ate, color='green', linestyle=':', linewidth=2, label=f'Median: {median_ate:.2f}m')
    
    ax1.set_xlabel('Final Absolute Trajectory Error (m)', fontsize=12)
    ax1.set_ylabel('Probability Density', fontsize=12)
    ax1.set_title(f'Distribution of Final ATE\n({len(all_ates)} trials, 2000s each)', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. QQ plot (quantile-quantile)
    ax2 = axes[0, 1]
    stats.probplot(all_ates, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normality Check)', fontsize=13)
    ax2.grid(True, alpha=0.3)
    
    # 3. Cumulative distribution
    ax3 = axes[1, 0]
    sorted_ates = np.sort(all_ates)
    cum_prob = np.arange(1, len(sorted_ates) + 1) / len(sorted_ates)
    ax3.plot(sorted_ates, cum_prob, 'b-', linewidth=2)
    ax3.axvline(mean_ate, color='red', linestyle='--', label=f'Mean: {mean_ate:.2f}m')
    ax3.axhline(0.5, color='green', linestyle=':', label='Median')
    ax3.set_xlabel('Final ATE (m)', fontsize=12)
    ax3.set_ylabel('Cumulative Probability', fontsize=12)
    ax3.set_title('Cumulative Distribution Function', fontsize=13)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Box plot by packet loss
    ax4 = axes[1, 1]
    packet_losses = [0.7, 0.85, 0.9, 0.95]
    box_data = []
    for pl in packet_losses:
        pl_ates = [t['metrics']['final_ate'] for t in data['individual_trials'] 
                  if t['config']['packet_loss'] == pl]
        box_data.append(pl_ates)
    
    bp = ax4.boxplot(box_data, labels=[f'{pl*100:.0f}%' for pl in packet_losses], 
                    patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    ax4.set_xlabel('Packet Loss Rate', fontsize=12)
    ax4.set_ylabel('Final ATE (m)', fontsize=12)
    ax4.set_title('ATE Distribution by Packet Loss', fontsize=13)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def plot_recovery_time_analysis(data, save_path):
    """Analyze time between corrections and recovery patterns"""
    recovery_times = []
    correction_intervals = []
    
    for trial in data['individual_trials']:
        corrections = trial['corrections']['details']
        if len(corrections) >= 2:
            times = [c['time'] for c in corrections]
            intervals = np.diff(times)
            correction_intervals.extend(intervals.tolist())
            recovery_times.append(trial['corrections']['avg_interval'])
    
    if not correction_intervals:
        print("No correction interval data available")
        return
    
    correction_intervals = np.array(correction_intervals)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Histogram of intervals
    ax1 = axes[0, 0]
    ax1.hist(correction_intervals, bins=20, color='teal', edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Time Between Corrections (s)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of Correction Intervals', fontsize=13)
    ax1.grid(True, alpha=0.3)
    
    # 2. CDF of intervals
    ax2 = axes[0, 1]
    sorted_intervals = np.sort(correction_intervals)
    cum_prob = np.arange(1, len(sorted_intervals) + 1) / len(sorted_intervals)
    ax2.plot(sorted_intervals, cum_prob, 'b-', linewidth=2)
    ax2.axvline(np.median(correction_intervals), color='red', linestyle='--', 
               label=f'Median: {np.median(correction_intervals):.1f}s')
    ax2.set_xlabel('Interval (s)', fontsize=12)
    ax2.set_ylabel('Cumulative Probability', fontsize=12)
    ax2.set_title('CDF of Correction Intervals', fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Recovery vs packet loss
    ax3 = axes[1, 0]
    packet_losses = [0.7, 0.85, 0.9, 0.95]
    avg_intervals = []
    for pl in packet_losses:
        pl_trials = [t for t in data['individual_trials'] 
                    if t['config']['packet_loss'] == pl]
        if pl_trials:
            avg_int = np.mean([t['corrections']['avg_interval'] for t in pl_trials 
                             if t['corrections']['avg_interval'] > 0])
            avg_intervals.append(avg_int)
    
    if avg_intervals:
        ax3.plot([pl*100 for pl in packet_losses[:len(avg_intervals)]], avg_intervals, 
                'o-', linewidth=2, markersize=8, color='purple')
        ax3.set_xlabel('Packet Loss Rate (%)', fontsize=12)
        ax3.set_ylabel('Avg Recovery Interval (s)', fontsize=12)
        ax3.set_title('Recovery Time vs. Communication Quality', fontsize=13)
        ax3.grid(True, alpha=0.3)
    
    # 4. Success rate over time
    ax4 = axes[1, 1]
    # Calculate success rate (corrections per 100s)
    success_rates = []
    for trial in data['individual_trials']:
        duration = trial['config']['duration']
        num_corr = trial['corrections']['count']
        rate = (num_corr / duration) * 100  # per 100s
        success_rates.append(rate)
    
    ax4.hist(success_rates, bins=15, color='orange', edgecolor='black', alpha=0.7)
    ax4.set_xlabel('Correction Rate (per 100s)', fontsize=12)
    ax4.set_ylabel('Frequency', fontsize=12)
    ax4.set_title('Relocalization Success Rate Distribution', fontsize=13)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()

def main():
    data, filename = load_latest_results()
    if not data:
        return
    
    base_name = filename.replace('.json', '').replace('results/high_scale/', '')
    print(f"Generating comprehensive plots from: {filename}")
    print(f"Total trials: {len(data['individual_trials'])}")
    print(f"Duration per trial: {data['metadata']['duration']}s")
    
    # Generate all plots
    plot_ate_vs_packet_loss(data, f'results/high_scale/{base_name}_packet_loss.png')
    plot_ate_time_series(data, f'results/high_scale/{base_name}_time_series.png')
    plot_corrections_analysis(data, f'results/high_scale/{base_name}_corrections.png')
    plot_speed_sensitivity(data, f'results/high_scale/{base_name}_speed.png')
    plot_environment_comparison(data, f'results/high_scale/{base_name}_environments.png')
    plot_distribution_detailed(data, f'results/high_scale/{base_name}_distribution.png')
    plot_recovery_time_analysis(data, f'results/high_scale/{base_name}_recovery.png')
    
    print("\n✅ All comprehensive plots generated!")
    print(f"📁 Files in: results/high_scale/")

if __name__ == '__main__':
    main()
