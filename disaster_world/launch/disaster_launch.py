import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_path

def generate_launch_description():
    pkg_path = get_package_share_path('disaster_world')
    world_path = os.path.join(pkg_path, 'worlds', 'disaster_zone.sdf')
    
    # Gazebo simulation
    gazebo = ExecuteProcess(
        cmd=['gz', 'sim', str(world_path), '-r'],
        output='screen'
    )
    
    # ROS-GZ Bridge for camera topics
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
        output='screen'
    )
    
    # RViz2 for visualization
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(pkg_path, 'config', 'rviz.rviz')],
        condition=LaunchConfiguration('gui', default=True)
    )
    
    return LaunchDescription([
        gazebo,
        bridge,
        rviz,
    ])
