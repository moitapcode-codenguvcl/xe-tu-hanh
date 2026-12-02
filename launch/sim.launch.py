"""Launch the city demo: Gazebo Sim + robot + bridge + TFs + goal_manager (+ RViz, panel, avoid, CNN, SLAM)."""

import os
import sys
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from xe_tu_hanh.city_world import build_city, info_to_json


def _static_tf(name, x, y, z, yaw, parent, child, use_sim_time):
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name=name,
        output='log',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '--x', f'{x:.6f}', '--y', f'{y:.6f}', '--z', f'{z:.6f}',
            '--roll', '0.0', '--pitch', '0.0', '--yaw', f'{yaw:.6f}',
            '--frame-id', parent, '--child-frame-id', child,
            '--ros-args', '--log-level', 'error',
        ],
    )


def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('xe_tu_hanh')
    slam_pkg_share = get_package_share_directory('slam_toolbox')

    def flag(name):
        return LaunchConfiguration(name).perform(context).strip().lower() in ('true', '1', 'yes')

    gui, use_rviz, use_panel = flag('gui'), flag('rviz'), flag('panel')
    use_avoid, use_cnn, use_slam = flag('avoid'), flag('cnn'), flag('slam')
    use_sim_time = flag('use_sim_time')

    city = build_city(
        rows=int(LaunchConfiguration('rows').perform(context)),
        cols=int(LaunchConfiguration('cols').perform(context)),
        cell_size=float(LaunchConfiguration('cell_size').perform(context)),
        rtf=float(LaunchConfiguration('rtf').perform(context)),
        render_engine=LaunchConfiguration('render_engine').perform(context),
    )
    start_x, start_y, start_yaw = city['start']

    world_path = os.path.join(pkg_share, 'worlds', 'room.sdf')
    maps_dir = os.path.join(pkg_share, 'maps')
    os.makedirs(maps_dir, exist_ok=True)
    os.makedirs(os.path.dirname(world_path), exist_ok=True)
    with open(world_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(city['sdf'])
    with open(os.path.join(maps_dir, 'current_scenario_info.json'), 'w', encoding='utf-8') as f:
        f.write(info_to_json(city['info']))

    model_path = os.path.join(pkg_share, 'models', 'xe_tu_hanh', 'model.sdf')
    cfg = lambda fn: os.path.join(pkg_share, 'config', fn)
    quiet_args = ['--ros-args', '--log-level', 'error']

    actions = [
        ExecuteProcess(
            cmd=['gz', 'sim', '-v', '0', '-r', world_path] if gui else ['gz', 'sim', '-v', '0', '-s', '-r', world_path],
            additional_env={'QT_QPA_PLATFORM': 'xcb'},
            output='log',
        ),
        Node(
            package='ros_gz_sim', executable='create', name='spawn_xe_tu_hanh', output='log',
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=['-world', 'room_world', '-file', model_path, '-name', 'xe_tu_hanh',
                       '-x', f'{start_x:.4f}', '-y', f'{start_y:.4f}', '-z', '0.01', '-Y', f'{start_yaw:.4f}'],
        ),
        Node(
            package='ros_gz_bridge', executable='parameter_bridge', name='ros_gz_bridge', output='log',
            parameters=[{'config_file': cfg('bridge.yaml')}, {'use_sim_time': use_sim_time}],
            arguments=quiet_args,
        ),
        _static_tf('world_to_map_tf', start_x, start_y, 0.0, start_yaw, 'world', 'map', use_sim_time),
        _static_tf('base_to_laser_tf', 0.0, 0.0, 0.0585, 0.0, 'base_link', 'laser_frame', use_sim_time),
        _static_tf('base_to_camera_tf', 0.15, 0.0, 0.0185, 0.0, 'base_link', 'camera_link', use_sim_time),
        _static_tf('base_to_imu_tf', 0.0, 0.0, 0.0, 0.0, 'base_link', 'imu_link', use_sim_time),
        Node(
            package='xe_tu_hanh', executable='goal_manager', name='goal_manager', output='log',
            parameters=[{'use_sim_time': use_sim_time, 'start_x': start_x, 'start_y': start_y, 'start_yaw': start_yaw}],
            arguments=quiet_args,
        ),
    ]

    if use_slam:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(slam_pkg_share, 'launch', 'online_async_launch.py')),
            launch_arguments={
                'slam_params_file': cfg('slam_params_maze.yaml'),
                'use_sim_time': 'true' if use_sim_time else 'false',
                'autostart': 'true',
                'use_lifecycle_manager': 'false',
            }.items(),
        ))
    else:
        actions.append(_static_tf('map_to_odom_fallback_tf', 0.0, 0.0, 0.0, 0.0, 'map', 'odom', use_sim_time))

    if use_rviz:
        actions.append(Node(
            package='rviz2', executable='rviz2', name='rviz2', output='log',
            additional_env={'QT_QPA_PLATFORM': 'xcb'},
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=['-d', cfg('rviz.rviz'), *quiet_args],
        ))

    if use_panel:
        actions.append(Node(
            package='xe_tu_hanh', executable='control_panel', name='control_panel', output='log',
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=quiet_args,
        ))

    if use_avoid:
        actions.append(Node(
            package='xe_tu_hanh', executable='avoid_obstacle', name='avoid_obstacle', output='log',
            parameters=[cfg('avoid_params_maze.yaml'), {'use_sim_time': use_sim_time}],
            arguments=quiet_args,
        ))

    if use_cnn:
        raw_venv = LaunchConfiguration('venv_site_packages').perform(context).strip()
        default_venv = os.environ.get(
            'XE_VENV_SITE_PACKAGES',
            os.path.join(os.path.expanduser('~'), 'venvs', 'xe', 'lib',
                         f'python{sys.version_info.major}.{sys.version_info.minor}', 'site-packages'),
        )
        venv_site = os.path.expanduser(raw_venv if raw_venv else default_venv)
        if not os.path.isdir(venv_site):
            raise RuntimeError(f"PyTorch venv site-packages not found: '{venv_site}'")
        cur_py = os.environ.get('PYTHONPATH', '')
        actions.append(Node(
            package='xe_tu_hanh', executable='classify_obstacle', name='classify_obstacle', output='log',
            additional_env={'PYTHONPATH': f'{venv_site}:{cur_py}' if cur_py else venv_site},
            parameters=[cfg('cnn_params.yaml'), {'use_sim_time': use_sim_time}],
            arguments=quiet_args,
        ))

    return actions


def generate_launch_description():
    default_venv = os.environ.get(
        'XE_VENV_SITE_PACKAGES',
        os.path.join(os.path.expanduser('~'), 'venvs', 'xe', 'lib',
                     f'python{sys.version_info.major}.{sys.version_info.minor}', 'site-packages'),
    )
    return LaunchDescription([
        DeclareLaunchArgument('venv_site_packages', default_value=default_venv),
        DeclareLaunchArgument('cell_size', default_value='1.4'),
        DeclareLaunchArgument('rows', default_value='21'),
        DeclareLaunchArgument('cols', default_value='21'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('panel', default_value='false'),
        DeclareLaunchArgument('avoid', default_value='false'),
        DeclareLaunchArgument('cnn', default_value='false'),
        DeclareLaunchArgument('slam', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('render_engine', default_value='ogre2'),
        DeclareLaunchArgument('rtf', default_value='2.0'),
        OpaqueFunction(function=_launch_setup),
    ])
