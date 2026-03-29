#!/usr/bin/env python3
"""
Main experiment runner
Coordinates all components and runs blackout navigation experiments
"""

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
import numpy as np
import torch
import json
import os
import math
from datetime import datetime
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

# Import custom modules
import sys
sys.path.append(os.path.expanduser('~/dl'))

from perception.detector import SemanticDetector
from perception.graph_builder import SemanticGraphBuilder
from dlg_network.model import DLGN, build_graph_tensor, ContrastiveLoss
from communication.comm_manager import CommunicationManager
from communication.relocalizer import LatentRelocalizer


class ExperimentNode(Node):
    """Main experiment coordinator"""
    
    def __init__(self):
        super().__init__('experiment_node')
        
        # Parameters
        self.declare_parameter('packet_loss', 0.9)
        self.declare_parameter('experiment_duration', 60)  # 60 seconds for testing
        self.declare_parameter('seed', 42)
        
        self.packet_loss = self.get_parameter('packet_loss').value
        self.duration = self.get_parameter('experiment_duration').value
        
        # Set seed for reproducibility
        np.random.seed(self.get_parameter('seed').value)
        torch.manual_seed(self.get_parameter('seed').value)
        
        # Initialize components
        self.ugv_detector = SemanticDetector(robot_id='ugv')
        self.uav_detector = SemanticDetector(robot_id='uav')
        self.graph_builder = SemanticGraphBuilder(k_neighbors=3)
        self.comm_manager = CommunicationManager(packet_loss=self.packet_loss)
        
        # Initialize DLGN model
        self.model = DLGN(
            node_feat_dim=10,  # 9 semantic classes + confidence
            edge_dim=3,
            hidden_dim=128,
            latent_dim=64,
            num_layers=3
        )
        
        # Use GPU if available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize relocalizer
        self.relocalizer = LatentRelocalizer(self.model, latent_dim=64)
        
        # Trajectory storage
        self.ugv_trajectory = []
        self.uav_trajectory = []
        self.correction_events = []
        
        # Subscribers for ground truth
        self.odom_sub = self.create_subscription(
            Odometry,
            '/ugv/odom',
            self.ugv_odom_callback,
            10
        )
        
        # Timer for periodic processing
        self.timer = self.create_timer(0.5, self.process_cycle)  # 2 Hz
        
        # Experiment timer
        self.start_time = self.get_clock().now()
        self.end_timer = self.create_timer(self.duration, self.end_experiment)
        
        # Store UAV anchor
        self.latest_uav_anchor = None
        self.uav_anchor_sub = self.create_subscription(
            String,
            '/uav/latent_anchor',
            self.uav_anchor_callback,
            10
        )
        
        self.get_logger().info(f'Experiment started - Duration: {self.duration}s, Packet Loss: {self.packet_loss*100}%')
    
    def ugv_odom_callback(self, msg):
        """Store UGV ground truth trajectory"""
        # Extract yaw from quaternion
        quat = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (quat.w * quat.z + quat.x * quat.y),
                         1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z))
        
        self.ugv_trajectory.append({
            'timestamp': msg.header.stamp.sec,
            'x': msg.pose.pose.position.x,
            'y': msg.pose.pose.position.y,
            'theta': yaw
        })
        
        # Limit storage
        if len(self.ugv_trajectory) > 10000:
            self.ugv_trajectory = self.ugv_trajectory[-5000:]
    
    def uav_anchor_callback(self, msg):
        """Receive UAV anchor"""
        try:
            data = json.loads(msg.data)
            self.latest_uav_anchor = np.array(data['anchor'])
            self.get_logger().debug(f'Received UAV anchor: {self.latest_uav_anchor[:5]}...')
        except Exception as e:
            self.get_logger().error(f'Error parsing UAV anchor: {e}')
    
    def process_cycle(self):
        """Main processing loop (2 Hz)"""
        
        # 1. Get detections from UGV
        ugv_dets = self.ugv_detector.get_detections()
        
        # 2. Build graph from detections
        current_pose = self._get_current_pose()
        graph = self.graph_builder.build_graph(ugv_dets, current_pose)
        
        # 3. Add hypothesis to relocalizer
        self.relocalizer.add_hypothesis(graph, current_pose)
        
        # 4. Check for UAV anchor and relocalize
        if self.latest_uav_anchor is not None:
            self.relocalizer.update_uav_anchor(self.latest_uav_anchor)
            correction = self.relocalizer.relocalize()
            
            if correction is not None and correction['distance'] < 1.5:  # Threshold
                self.get_logger().info(f'Relocalization correction: pose={correction["pose"]}, confidence={correction["confidence"]:.3f}')
                self.correction_events.append(correction)
                
                # Apply correction
                corrected_pose = self.relocalizer.apply_correction(current_pose, correction)
                self.get_logger().info(f'Corrected pose: {corrected_pose}')
    
    def _get_current_pose(self):
        """Get current UGV pose from latest odometry"""
        if len(self.ugv_trajectory) > 0:
            latest = self.ugv_trajectory[-1]
            return np.array([latest['x'], latest['y'], latest['theta']])
        return np.zeros(3)
    
    def end_experiment(self):
        """End experiment and save results"""
        self.get_logger().info('Experiment completed!')
        
        # Compute statistics
        comm_stats = self.comm_manager.get_statistics()
        reloc_stats = self.relocalizer.get_statistics()
        
        # Save results
        results = {
            'timestamp': datetime.now().isoformat(),
            'parameters': {
                'duration': self.duration,
                'packet_loss': self.packet_loss,
                'seed': self.get_parameter('seed').value
            },
            'trajectory': self.ugv_trajectory,
            'corrections': self.correction_events,
            'statistics': {
                'num_corrections': len(self.correction_events),
                'avg_confidence': np.mean([c['confidence'] for c in self.correction_events]) if self.correction_events else 0,
                'trajectory_length': len(self.ugv_trajectory),
                'communication': comm_stats,
                'relocalization': reloc_stats
            }
        }
        
        # Save to file
        output_dir = os.path.expanduser('~/dl/results')
        os.makedirs(output_dir, exist_ok=True)
        
        output_file = os.path.join(output_dir, f'experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.get_logger().info(f'Results saved to {output_file}')
        
        # Print summary
        self.get_logger().info('=' * 50)
        self.get_logger().info('EXPERIMENT SUMMARY')
        self.get_logger().info('=' * 50)
        self.get_logger().info(f'Duration: {self.duration}s')
        self.get_logger().info(f'Packet Loss: {self.packet_loss*100}%')
        self.get_logger().info(f'Number of corrections: {len(self.correction_events)}')
        self.get_logger().info(f'Average confidence: {results["statistics"]["avg_confidence"]:.3f}')
        self.get_logger().info(f'Packets sent: {comm_stats["packets_sent"]}')
        self.get_logger().info(f'Packets received: {comm_stats["packets_received"]}')
        self.get_logger().info(f'Packet loss rate: {comm_stats["packet_loss_rate"]*100:.1f}%')
        self.get_logger().info('=' * 50)
        
        # Shutdown
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    
    experiment = ExperimentNode()
    
    executor = MultiThreadedExecutor()
    executor.add_node(experiment)
    
    try:
        executor.spin()
    except KeyboardInterrupt:
        experiment.get_logger().info('Experiment interrupted')
    finally:
        experiment.end_experiment()


if __name__ == '__main__':
    main()