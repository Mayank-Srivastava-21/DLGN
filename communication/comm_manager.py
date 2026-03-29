#!/usr/bin/env python3
"""
Communication Manager - Simulates packet loss (90%)
Only transmits latent anchors, not raw data
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32MultiArray
import numpy as np
import random
import json
import torch

class CommunicationManager(Node):
    """
    Manages UAV-UGV communication with packet loss simulation
    Only transmits compact latent anchors z ∈ ℝ^k
    """
    
    def __init__(self, packet_loss=0.9):
        super().__init__('comm_manager')
        
        self.packet_loss = packet_loss
        
        # Subscribers
        self.uav_anchor_sub = self.create_subscription(
            String,
            '/uav/latent_anchor',
            self.uav_anchor_callback,
            10
        )
        
        # Publishers (with packet loss)
        self.uav_to_ugv_pub = self.create_publisher(
            Float32MultiArray,
            '/ugv/uav_anchor',
            10
        )
        
        # Statistics
        self.packets_sent = 0
        self.packets_received = 0
        
        self.get_logger().info(f'Comm Manager initialized with {packet_loss*100}% packet loss')
    
    def uav_anchor_callback(self, msg):
        """Process UAV anchor and simulate transmission to UGV"""
        self.packets_sent += 1
        
        # Simulate packet loss
        if random.random() > self.packet_loss:
            # Packet received
            self.packets_received += 1
            
            # Parse anchor vector
            data = json.loads(msg.data)
            anchor = np.array(data['anchor'])
            
            # Create message
            array_msg = Float32MultiArray()
            array_msg.data = anchor.tolist()
            
            # Publish to UGV
            self.uav_to_ugv_pub.publish(array_msg)
            
            self.get_logger().debug(f'Packet transmitted (received: {self.packets_received}/{self.packets_sent})')
        else:
            self.get_logger().debug(f'Packet dropped (loss: {self.packets_sent - self.packets_received}/{self.packets_sent})')
    
    def get_statistics(self):
        """Return communication statistics"""
        return {
            'packets_sent': self.packets_sent,
            'packets_received': self.packets_received,
            'packet_loss_rate': 1 - self.packets_received / max(1, self.packets_sent)
        }


def main(args=None):
    rclpy.init(args=args)
    comm = CommunicationManager(packet_loss=0.9)
    rclpy.spin(comm)
    comm.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
