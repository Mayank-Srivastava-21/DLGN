#!/bin/bash
# Installation script for all dependencies

echo "========================================="
echo "Installing Decentralized Latent Graph Navigation System"
echo "========================================="

# Update system
sudo apt update
sudo apt upgrade -y

# Install ROS 2 Jazzy dependencies
sudo apt install -y python3-pip python3-colcon-common-extensions python3-rosdep
sudo rosdep init
rosdep update

# Install Gazebo Harmonic (already installed)
echo "Gazebo Harmonic already installed"

# Install Python dependencies
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip3 install ultralytics scikit-learn opencv-python numpy matplotlib
pip3 install rclpy rosbags transforms3d

# Install ROS 2 packages
sudo apt install -y ros-jazzy-ros-gz ros-jazzy-cv-bridge ros-jazzy-vision-msgs

# Create workspace
mkdir -p ~/dl_ws/src
cd ~/dl_ws
colcon build

# Set up environment
echo "source ~/dl_ws/install/setup.bash" >> ~/.bashrc

# Create directories
mkdir -p ~/dl/models
mkdir -p ~/dl/results

# Download YOLO model
python3 -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

echo "========================================="
echo "Installation complete!"
echo "========================================="
echo ""
echo "To run the experiment:"
echo "cd ~/dl"
echo "python3 scripts/run_experiment.py"
echo ""
echo "To launch the simulation:"
echo "cd ~/dl/disaster_world"
echo "colcon build && source install/setup.bash"
echo "ros2 launch disaster_world disaster_launch.py"
