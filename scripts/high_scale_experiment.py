#!/usr/bin/env python3
"""
High-Scale Experiment Runner
Long duration, many trials, multiple conditions for paper-ready statistics
"""
import torch
import numpy as np
import json
import os
import sys
import time
import random
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp

sys.path.insert(0, os.path.expanduser('~/dl'))

from dlg_network.model import DLGN, build_graph_tensor
from perception.graph_builder import SemanticGraphBuilder

class HighScaleExperiment:
    """Run comprehensive experiments with statistical rigor"""
    
    def __init__(self, 
                 num_trials=100, 
                 duration=600,  # 10 minutes per trial
                 packet_losses=[0.7, 0.85, 0.9, 0.95],
                 environments=['disaster_1', 'disaster_2', 'disaster_3'],
                 speeds=[0.5, 1.0, 1.5, 2.0],
                 seed_base=42):
        
        self.num_trials = num_trials
        self.duration = duration
        self.packet_losses = packet_losses
        self.environments = environments
        self.speeds = speeds
        self.seed_base = seed_base
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Model configuration
        self.model_config = {
            'node_feat_dim': 10,
            'edge_dim': 3,
            'hidden_dim': 128,
            'latent_dim': 64,
            'num_layers': 3
        }
        
        # Results storage
        self.results = {}
        
        # Landmark configurations for different environments
        self.env_landmarks = {
            'disaster_1': [  # Dense urban debris
                {'class': 'cone', 'pos': np.array([5.0, 10.0])},
                {'class': 'barrier', 'pos': np.array([15.0, 5.0])},
                {'class': 'car', 'pos': np.array([25.0, 15.0])},
                {'class': 'pillar', 'pos': np.array([35.0, 0.0])},
                {'class': 'cone', 'pos': np.array([45.0, 20.0])},
                {'class': 'barrier', 'pos': np.array([10.0, 30.0])},
            ],
            'disaster_2': [  # Sparse open area
                {'class': 'car', 'pos': np.array([20.0, 20.0])},
                {'class': 'pillar', 'pos': np.array([40.0, 10.0])},
                {'class': 'cone', 'pos': np.array([10.0, 40.0])},
                {'class': 'barrier', 'pos': np.array([50.0, 30.0])},
            ],
            'disaster_3': [  # Mixed complexity
                {'class': 'cone', 'pos': np.array([8.0, 12.0])},
                {'class': 'barrier', 'pos': np.array([18.0, 8.0])},
                {'class': 'car', 'pos': np.array([28.0, 18.0])},
                {'class': 'pillar', 'pos': np.array([38.0, 14.0])},
                {'class': 'traffic_light', 'pos': np.array([48.0, 24.0])},
                {'class': 'stop_sign', 'pos': np.array([12.0, 34.0])},
                {'class': 'vehicle', 'pos': np.array([32.0, 28.0])},
            ]
        }
        
        print(f"🔬 High-Scale Experiment Config:")
        print(f"   Trials: {num_trials} × {len(packet_losses)} packet losses × {len(environments)} envs")
        print(f"   Duration: {duration}s per trial")
        print(f"   Total simulated time: {num_trials * len(packet_losses) * len(environments) * duration / 3600:.1f} hours")
        print(f"   Device: {self.device}")
    
    def generate_trajectory(self, speed, duration, env_name, seed):
        """Generate ground truth trajectory with environment-aware path"""
        np.random.seed(seed)
        
        # Path type based on environment
        if env_name == 'disaster_1':
            # Complex winding path
            times = np.linspace(0, duration, int(duration * 2))  # 2 Hz
            x = 10 * np.sin(0.1 * times) + 0.5 * times * speed * 0.3
            y = 10 * np.cos(0.15 * times) + 0.5 * times * speed * 0.4
            theta = np.arctan2(np.gradient(y), np.gradient(x))
            
        elif env_name == 'disaster_2':
            # Straight with occasional turns
            times = np.linspace(0, duration, int(duration * 2))
            x = times * speed * 0.8
            y = 5 * np.sin(0.05 * times)
            theta = np.arctan2(np.gradient(y), np.gradient(x))
            
        else:  # disaster_3
            # Figure-8 pattern
            times = np.linspace(0, duration, int(duration * 2))
            x = 15 * np.sin(0.1 * times)
            y = 15 * np.sin(0.05 * times) * np.cos(0.1 * times)
            theta = np.arctan2(np.gradient(y), np.gradient(x))
        
        # Add small noise to ground truth
        x += np.random.normal(0, 0.01, len(times))
        y += np.random.normal(0, 0.01, len(times))
        
        return {
            'times': times.tolist(),
            'x': x.tolist(),
            'y': y.tolist(),
            'theta': theta.tolist()
        }
    
    def generate_detections(self, pose, landmarks, noise_level=0.1, detection_range=20.0):
        """Generate synthetic detections based on robot pose and landmarks"""
        detections = []
        
        for lm in landmarks:
            dist = np.linalg.norm(pose[:2] - lm['pos'])
            if dist < detection_range:
                # Detection probability decreases with distance
                prob = max(0, 1 - dist / detection_range)
                if np.random.random() < prob:
                    # Add noise to relative position
                    noise = np.random.normal(0, noise_level * dist, 2)
                    rel_pos = lm['pos'] - pose[:2] + noise
                    
                    # Project to image coordinates (simplified)
                    img_x = (rel_pos[0] / 30.0) * 320 + 320
                    img_y = (rel_pos[1] / 30.0) * 240 + 240
                    
                    detections.append({
                        'class_name': lm['class'],
                        'confidence': np.random.uniform(0.7, 0.99),
                        'center': [float(img_x), float(img_y)],
                        'world_pos': (lm['pos'] + noise).tolist()
                    })
        
        return detections
    
    def simulate_drift(self, true_pose, step, speed, drift_rate=0.02):
        """Simulate odometry drift accumulation"""
        # Drift accumulates over time with some randomness
        accumulated_drift = drift_rate * step * speed
        drift_noise = np.random.normal(0, 0.01 * accumulated_drift, 3)
        
        # Apply drift to estimated pose
        est_pose = true_pose.copy()
        est_pose[0] += accumulated_drift * np.cos(true_pose[2]) + drift_noise[0]
        est_pose[1] += accumulated_drift * np.sin(true_pose[2]) + drift_noise[1]
        est_pose[2] += drift_noise[2] * 0.1
        
        return est_pose
    
    def run_single_trial(self, trial_config):
        """
        Run a single trial with given configuration
        Returns dict with metrics
        """
        # Unpack config
        trial_id = trial_config['trial_id']
        packet_loss = trial_config['packet_loss']
        env_name = trial_config['env_name']
        speed = trial_config['speed']
        seed = trial_config['seed']
        
        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        
        # Initialize components
        model = DLGN(**self.model_config)
        model.to(self.device)
        model.eval()
        builder = SemanticGraphBuilder(k_neighbors=3)
        
        # Generate trajectory
        gt_trajectory = self.generate_trajectory(speed, self.duration, env_name, seed)
        times = np.array(gt_trajectory['times'])
        gt_x = np.array(gt_trajectory['x'])
        gt_y = np.array(gt_trajectory['y'])
        gt_theta = np.array(gt_trajectory['theta'])
        
        # Simulation state
        est_trajectory = []
        corrections = []
        packets_sent = 0
        packets_received = 0
        ate_history = []
        
        landmarks = self.env_landmarks[env_name]
        
        # Main simulation loop
        for step, t in enumerate(times):
            # Ground truth pose
            true_pose = np.array([gt_x[step], gt_y[step], gt_theta[step]])
            
            # Estimated pose with drift
            est_pose = self.simulate_drift(true_pose, step, speed)
            
            # Generate detections from estimated pose (what robot "sees")
            ugv_detections = self.generate_detections(
                est_pose, landmarks, noise_level=0.15, detection_range=18.0
            )
            
            # Generate detections from ground truth (what UAV "sees")
            uav_detections = self.generate_detections(
                true_pose, landmarks, noise_level=0.08, detection_range=25.0
            )
            
            # Try relocalization if both have detections
            if len(ugv_detections) >= 2 and len(uav_detections) >= 2:
                packets_sent += 1
                
                # Simulate packet loss
                if np.random.random() > packet_loss:
                    packets_received += 1
                    
                    # Build graphs
                    ugv_graph = builder.build_graph(ugv_detections)
                    uav_graph = builder.build_graph(uav_detections)
                    
                    if ugv_graph['num_nodes'] >= 2 and uav_graph['num_nodes'] >= 2:
                        # Convert to tensors
                        ugv_tensor = build_graph_tensor(ugv_detections)
                        uav_tensor = build_graph_tensor(uav_detections)
                        
                        # Move to device
                        for k in ugv_tensor:
                            if isinstance(ugv_tensor[k], torch.Tensor):
                                ugv_tensor[k] = ugv_tensor[k].to(self.device)
                        for k in uav_tensor:
                            if isinstance(uav_tensor[k], torch.Tensor):
                                uav_tensor[k] = uav_tensor[k].to(self.device)
                        
                        # Get latent anchors
                        with torch.no_grad():
                            z_ugv = model(ugv_tensor)
                            z_uav = model(uav_tensor)
                        
                        # Compute distance in latent space
                        distance = torch.norm(z_ugv - z_uav).item()
                        
                        # Correction if match found
                        threshold = 2.0
                        if distance < threshold:
                            # Apply correction with confidence-based strength
                            confidence = 1.0 / (1.0 + distance)
                            correction_strength = 0.6 + 0.3 * confidence
                            
                            # Reduce drift
                            drift = est_pose - true_pose
                            est_pose = est_pose - drift * correction_strength
                            
                            corrections.append({
                                'time': float(t),
                                'distance': float(distance),
                                'confidence': float(confidence),
                                'drift_before': float(np.linalg.norm(drift))
                            })
            
            # Store estimated trajectory
            est_trajectory.append(est_pose.copy())
            
            # Compute ATE
            ate = np.linalg.norm(np.array([gt_x[step], gt_y[step]]) - est_pose[:2])
            ate_history.append(float(ate))
        
        # Compute final metrics
        est_trajectory = np.array(est_trajectory)
        ate_history = np.array(ate_history)
        
        final_ate = float(ate_history[-1])
        mean_ate = float(np.mean(ate_history))
        max_ate = float(np.max(ate_history))
        std_ate = float(np.std(ate_history))
        
        # Compute recovery metrics
        correction_times = [c['time'] for c in corrections]
        if len(correction_times) >= 2:
            avg_recovery_interval = np.mean(np.diff(correction_times))
        else:
            avg_recovery_interval = float('inf')
        
        return {
            'trial_id': trial_id,
            'config': {
                'packet_loss': packet_loss,
                'env_name': env_name,
                'speed': speed,
                'duration': self.duration
            },
            'metrics': {
                'final_ate': final_ate,
                'mean_ate': mean_ate,
                'max_ate': max_ate,
                'std_ate': std_ate,
                'ate_history': ate_history.tolist()
            },
            'corrections': {
                'count': len(corrections),
                'avg_confidence': np.mean([c['confidence'] for c in corrections]) if corrections else 0,
                'avg_interval': avg_recovery_interval if avg_recovery_interval != float('inf') else -1,
                'details': corrections[:10]  # Store first 10 for analysis
            },
            'communication': {
                'packets_sent': packets_sent,
                'packets_received': packets_received,
                'actual_loss_rate': 1 - packets_received / max(1, packets_sent)
            },
            'trajectories': {
                'ground_truth': {'x': gt_x.tolist(), 'y': gt_y.tolist()},
                'estimated': {'x': est_trajectory[:, 0].tolist(), 'y': est_trajectory[:, 1].tolist()}
            }
        }
    
    def run_all_experiments(self, parallel=True, max_workers=4):
        """Run all experiment combinations"""
        # Generate all trial configurations
        configs = []
        config_id = 0
        
        for packet_loss in self.packet_losses:
            for env_name in self.environments:
                for speed in self.speeds:
                    for trial in range(self.num_trials):
                        configs.append({
                            'trial_id': config_id,
                            'packet_loss': packet_loss,
                            'env_name': env_name,
                            'speed': speed,
                            'seed': self.seed_base + config_id
                        })
                        config_id += 1
        
        print(f"\n📊 Total trials to run: {len(configs)}")
        print(f"   Estimated time: {len(configs) * self.duration / 60 / max_workers:.1f} minutes (with {max_workers} workers)")
        
        results = []
        
        if parallel and self.device == 'cpu':
            # Use multiprocessing for CPU-bound tasks
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                for result in tqdm(executor.map(self.run_single_trial, configs), total=len(configs)):
                    results.append(result)
        else:
            # Sequential or GPU-bound (GPU doesn't parallelize well across processes)
            for config in tqdm(configs, desc="Running trials"):
                result = self.run_single_trial(config)
                results.append(result)
                
                # Save checkpoint every 20 trials
                if len(results) % 20 == 0:
                    self._save_checkpoint(results, f"checkpoint_{len(results)}.json")
        
        self.results = results
        self._save_final_results()
        self._print_summary()
        
        return results
    
    def _save_checkpoint(self, results, filename):
        """Save intermediate results"""
        os.makedirs('results/high_scale', exist_ok=True)
        filepath = os.path.join('results/high_scale', filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
    
    def _save_final_results(self):
        """Save complete results"""
        os.makedirs('results/high_scale', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = os.path.join('results/high_scale', f'full_results_{timestamp}.json')
        
        # Aggregate statistics
        summary = self._compute_summary()
        
        with open(filepath, 'w') as f:
            json.dump({
                'metadata': {
                    'timestamp': timestamp,
                    'num_trials': self.num_trials,
                    'duration': self.duration,
                    'packet_losses': self.packet_losses,
                    'environments': self.environments,
                    'speeds': self.speeds,
                    'device': self.device
                },
                'summary': summary,
                'individual_trials': self.results
            }, f, indent=2)
        
        print(f"💾 Full results saved to: {filepath}")
    
    def _compute_summary(self):
        """Compute aggregated statistics"""
        summary = {}
        
        # Group by packet loss
        for pl in self.packet_losses:
            trials = [r for r in self.results if r['config']['packet_loss'] == pl]
            if trials:
                final_ates = [r['metrics']['final_ate'] for r in trials]
                mean_ates = [r['metrics']['mean_ate'] for r in trials]
                corrections = [r['corrections']['count'] for r in trials]
                
                summary[f'packet_loss_{pl}'] = {
                    'num_trials': len(trials),
                    'final_ate': {
                        'mean': np.mean(final_ates),
                        'std': np.std(final_ates),
                        'median': np.median(final_ates),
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
                    }
                }
        
        # Group by environment
        for env in self.environments:
            trials = [r for r in self.results if r['config']['env_name'] == env]
            if trials:
                final_ates = [r['metrics']['final_ate'] for r in trials]
                summary[f'env_{env}'] = {
                    'num_trials': len(trials),
                    'final_ate_mean': np.mean(final_ates),
                    'final_ate_std': np.std(final_ates)
                }
        
        # Overall statistics
        all_final_ates = [r['metrics']['final_ate'] for r in self.results]
        all_corrections = [r['corrections']['count'] for r in self.results]
        
        summary['overall'] = {
            'total_trials': len(self.results),
            'final_ate': {
                'mean': np.mean(all_final_ates),
                'std': np.std(all_final_ates)
            },
            'corrections': {
                'mean': np.mean(all_corrections),
                'std': np.std(all_corrections)
            }
        }
        
        return summary
    
    def _print_summary(self):
        """Print human-readable summary"""
        print("\n" + "=" * 70)
        print("📊 HIGH-SCALE EXPERIMENT SUMMARY")
        print("=" * 70)
        
        summary = self._compute_summary()
        
        print(f"\n🔹 Overall Results ({summary['overall']['total_trials']} trials):")
        print(f"   Final ATE: {summary['overall']['final_ate']['mean']:.2f}m ± {summary['overall']['final_ate']['std']:.2f}m")
        print(f"   Corrections: {summary['overall']['corrections']['mean']:.1f} ± {summary['overall']['corrections']['std']:.1f}/trial")
        
        print(f"\n🔹 By Packet Loss:")
        for pl in self.packet_losses:
            key = f'packet_loss_{pl}'
            if key in summary:
                s = summary[key]
                print(f"   {pl*100:.0f}% loss: ATE={s['final_ate']['mean']:.2f}±{s['final_ate']['std']:.2f}m, "
                      f"Corrections={s['corrections']['mean']:.1f}/trial")
        
        print(f"\n🔹 By Environment:")
        for env in self.environments:
            key = f'env_{env}'
            if key in summary:
                s = summary[key]
                print(f"   {env}: ATE={s['final_ate_mean']:.2f}±{s['final_ate_std']:.2f}m")
        
        print("=" * 70)


def main():
    """Main entry point"""
    # Configuration for paper-ready results
    exp = HighScaleExperiment(
        num_trials=50,           # 50 trials per condition
        duration=300,            # 5 minutes per trial
        packet_losses=[0.7, 0.85, 0.9, 0.95],  # Multiple loss rates
        environments=['disaster_1', 'disaster_2', 'disaster_3'],
        speeds=[0.5, 1.0, 1.5],  # Multiple speeds
        seed_base=42
    )
    
    # Run with parallel processing (CPU only for stability)
    exp.run_all_experiments(parallel=True, max_workers=4)
    
    print("\n✅ High-scale experiments completed!")
    print("📁 Check results/high_scale/ for output files")


if __name__ == '__main__':
    main()
