#!/usr/bin/env python3
"""
YOLOv11-Tiny Object Detector for Semantic Node Extraction
"""

import cv2
import numpy as np
import torch
import os
import sys

# Add virtual environment site-packages if needed
venv_path = os.path.expanduser('~/dl/venv/lib/python3.12/site-packages')
if os.path.exists(venv_path):
    sys.path.insert(0, venv_path)

from ultralytics import YOLO
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

# Handle cv_bridge import with NumPy 2.0 compatibility
try:
    from cv_bridge import CvBridge
except ImportError as e:
    print(f"Warning: cv_bridge import issue: {e}")
    print("Trying alternative import...")
    # Fallback for cv_bridge
    import sys
    sys.path.insert(0, '/opt/ros/jazzy/lib/python3.12/site-packages')
    from cv_bridge import CvBridge

import json

class SemanticDetector(Node):
    """
    Real-time object detector with YOLOv11-Tiny
    Outputs: semantic nodes with bounding boxes and confidence scores
    """
    
    def __init__(self, robot_id="ugv"):
        super().__init__(f'semantic_detector_{robot_id}')
        
        self.robot_id = robot_id
        self.bridge = CvBridge()
        
        # Load YOLO model
        model_path = self._get_model_path()
        self.model = YOLO(model_path)
        
        # Use GPU if available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')
        
        # Move model to GPU
        if self.device == 'cuda':
            self.model.to('cuda')
        
        # Detection parameters
        self.conf_threshold = 0.5
        self.min_box_size = 20
        
        # Class mapping
        self.class_map = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
            4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck',
            8: 'boat', 9: 'traffic_light', 10: 'fire_hydrant',
            11: 'stop_sign', 12: 'parking_meter', 13: 'bench',
            14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse',
            18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
            22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella',
            26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
            30: 'skis', 31: 'snowboard', 32: 'sports_ball', 33: 'kite',
            34: 'baseball_bat', 35: 'baseball_glove', 36: 'skateboard',
            37: 'surfboard', 38: 'tennis_racket', 39: 'bottle',
            40: 'wine_glass', 41: 'cup', 42: 'fork', 43: 'knife',
            44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple',
            48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot',
            52: 'hot_dog', 53: 'pizza', 54: 'donut', 55: 'cake',
            56: 'chair', 57: 'couch', 58: 'potted_plant', 59: 'bed',
            60: 'dining_table', 61: 'toilet', 62: 'tv', 63: 'laptop',
            64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell_phone',
            68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink',
            72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase',
            76: 'scissors', 77: 'teddy_bear', 78: 'hair_drier', 79: 'toothbrush'
        }
        
        # Subscribers
        self.image_sub = self.create_subscription(
            Image,
            f'/{robot_id}/camera/image_raw',
            self.image_callback,
            10
        )
        
        # Publishers
        self.nodes_pub = self.create_publisher(
            String,
            f'/{robot_id}/semantic_nodes',
            10
        )
        
        # Detection storage
        self.latest_detections = []
        self.detection_count = 0
        
        self.get_logger().info('Semantic Detector initialized')
    
    def _get_model_path(self):
        """Download and cache YOLOv11-Tiny model"""
        model_dir = os.path.expanduser('~/dl/models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, 'yolo11n.pt')
        
        if not os.path.exists(model_path):
            self.get_logger().info('Downloading YOLOv11 model...')
            temp_model = YOLO('yolo11n.pt')
            temp_model.save(model_path)
        
        return model_path
    
    def image_callback(self, msg):
        """Process incoming RGB image"""
        try:
            # Convert ROS Image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            
            # Run detection
            results = self.model(cv_image, conf=self.conf_threshold, verbose=False)
            
            # Parse detections
            detections = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Filter small detections
                    if width >= self.min_box_size and height >= self.min_box_size:
                        detections.append({
                            'bbox': [float(x1), float(y1), float(width), float(height)],
                            'class_id': cls,
                            'class_name': self.class_map.get(cls, 'unknown'),
                            'confidence': conf,
                            'center': [float(x1 + width/2), float(y1 + height/2)]
                        })
            
            self.latest_detections = detections
            self.detection_count += 1
            
            # Publish every 0.5 seconds (2 Hz)
            if self.detection_count % 2 == 0:
                self.publish_nodes()
                
        except Exception as e:
            self.get_logger().error(f'Detection error: {e}')
    
    def publish_nodes(self):
        """Publish semantic nodes as JSON"""
        nodes_msg = String()
        nodes_msg.data = json.dumps({
            'robot_id': self.robot_id,
            'timestamp': self.get_clock().now().to_msg().sec,
            'detections': self.latest_detections
        })
        self.nodes_pub.publish(nodes_msg)
    
    def get_detections(self):
        """Return current detections"""
        return self.latest_detections


def main(args=None):
    rclpy.init(args=args)
    detector = SemanticDetector(robot_id='ugv')
    try:
        rclpy.spin(detector)
    except KeyboardInterrupt:
        pass
    finally:
        detector.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()