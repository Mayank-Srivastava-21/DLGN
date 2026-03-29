#!/usr/bin/env python3
"""
Test script to verify all components are working
"""

import sys
import os

# Add paths
sys.path.insert(0, os.path.expanduser('~/dl'))

print("=" * 50)
print("Testing Environment Setup")
print("=" * 50)

# Test 1: PyTorch
try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA capability: {torch.cuda.get_device_capability(0)}")
except Exception as e:
    print(f"✗ PyTorch: {e}")

# Test 2: Ultralytics YOLO
try:
    from ultralytics import YOLO
    print("✓ Ultralytics YOLO installed")
except Exception as e:
    print(f"✗ Ultralytics: {e}")

# Test 3: OpenCV
try:
    import cv2
    print(f"✓ OpenCV version: {cv2.__version__}")
except Exception as e:
    print(f"✗ OpenCV: {e}")

# Test 4: ROS 2
try:
    import rclpy
    print("✓ ROS 2 rclpy installed")
except Exception as e:
    print(f"✗ ROS 2: {e}")

# Test 5: sklearn
try:
    import sklearn
    print(f"✓ scikit-learn version: {sklearn.__version__}")
except Exception as e:
    print(f"✗ scikit-learn: {e}")

# Test 6: Custom modules
try:
    from dlg_network.model import DLGN
    print("✓ DLGN model imported")
except Exception as e:
    print(f"✗ DLGN model: {e}")

try:
    from perception.graph_builder import SemanticGraphBuilder
    print("✓ Graph builder imported")
except Exception as e:
    print(f"✗ Graph builder: {e}")

print("=" * 50)
print("Test complete!")
