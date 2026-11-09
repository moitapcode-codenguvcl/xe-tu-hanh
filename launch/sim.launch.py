"""Launch Gazebo Sim 10.5 + xe_tu_hanh robot + ros_gz_bridge + static TFs + RViz2 + optional Node A (avoid), Node B (cnn), Node C (slam), & goal_manager."""

import json
import os
import sys
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from xe_tu_hanh.gen_world import generate_world_sdf
from xe_tu_hanh.maze_world import info_to_json, render_preview, resolve_scenario


def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('xe_tu_hanh')
    slam_pkg_share = get_package_share_directory('slam_toolbox')

    layout_str = LaunchConfiguration('layout').perform(context).strip().lower()
    seed_str = LaunchConfiguration('seed').perform(context).strip()
    special_str = LaunchConfiguration('special').perform(context).strip()
    cell_size_str = LaunchConfiguration('cell_size').perform(context).strip()
    rows_str = LaunchConfiguration('rows').perform(context).strip()
    cols_str = LaunchConfiguration('cols').perform(context).strip()
    loops_str = LaunchConfiguration('loops').perform(context).strip()
    start_str = LaunchConfiguration('start').perform(context).strip()
    start_cell_str = LaunchConfiguration('start_cell').perform(context).strip()
    start_yaw_str = LaunchConfiguration('start_yaw').perform(context).strip()
    goal_str = LaunchConfiguration('goal').perform(context).strip()
    goal_cell_str = LaunchConfiguration('goal_cell').perform(context).strip()
    obstacles_str = LaunchConfiguration('obstacles').perform(context).strip()
    obstacle_seed_str = LaunchConfiguration('obstacle_seed').perform(context).strip()
    obstacle_types_str = LaunchConfiguration('obstacle_types').perform(context).strip()

    gui_str = LaunchConfiguration('gui').perform(context).lower()
    rviz_str = LaunchConfiguration('rviz').perform(context).lower()
    panel_str = LaunchConfiguration('panel').perform(context).lower()
    avoid_str = LaunchConfiguration('avoid').perform(context).lower()
    cnn_str = LaunchConfiguration('cnn').perform(context).lower()
    slam_str = LaunchConfiguration('slam').perform(context).lower()
    use_sim_time_str = LaunchConfiguration('use_sim_time').perform(context).lower()
    render_engine_str = LaunchConfiguration('render_engine').perform(context)
    rtf_str = LaunchConfiguration('rtf').perform(context)

    seed = int(seed_str)
    special = int(special_str)
    cell_size = float(cell_size_str)
    rows = int(rows_str)
    cols = int(cols_str)
    loops = int(loops_str)
    obstacles = int(obstacles_str)
    obstacle_seed = int(obstacle_seed_str)

    gui = gui_str in ('true', '1', 'yes')
    use_rviz = rviz_str in ('true', '1', 'yes')
    use_panel = panel_str in ('true', '1', 'yes')
    use_avoid = avoid_str in ('true', '1', 'yes')
    use_cnn = cnn_str in ('true', '1', 'yes')
    use_slam = slam_str in ('true', '1', 'yes')
    use_sim_time = use_sim_time_str in ('true', '1', 'yes')
    rtf = float(rtf_str)

    world_path = os.path.join(pkg_share, 'worlds', 'room.sdf')
    maps_dir = os.path.join(pkg_share, 'maps')
    os.makedirs(maps_dir, exist_ok=True)

    # Preserve exact room.sdf generation path when layout=='room' and no Step 5 scenario overrides are set
    is_default_room = (
        layout_str == 'room'
        and start_str in ('', '0,0,0', '0.0,0.0,0.0')
        and start_cell_str == ''
        and goal_str == ''
        and goal_cell_str == ''
        and obstacles == 0
    )

    if is_default_room:
        world_xml = generate_world_sdf(
            seed=seed,
            render_engine=render_engine_str,
            rtf=rtf,
            special=special,
        )
        start_x, start_y, start_yaw = 0.0, 0.0, 0.0
        has_initial_goal = False
        goal_x, goal_y = 0.0, 0.0
        scenario_info = {
            'layout': 'room',
            'seed': seed,
            'start_pose': {'x': 0.0, 'y': 0.0, 'yaw': 0.0},
            'goal_pose': None,
            'shortest_path_length_m': None,
            'obstacles': [],
        }
    else:
        effective_start = start_str
        if layout_str == 'room' and effective_start == '' and start_cell_str == '':
            effective_start = '0.0,0.0,0.0'

        sc = resolve_scenario(
            layout=layout_str,
            seed=seed,
            special=special,
            render_engine=render_engine_str,
            rtf=rtf,
            cell_size=cell_size,
            rows=rows,
            cols=cols,
            loops=loops,
            start=effective_start,
            start_cell=start_cell_str,
            start_yaw=start_yaw_str,
            goal=goal_str,
            goal_cell=goal_cell_str,
            obstacles=obstacles,
            obstacle_seed=obstacle_seed,
            obstacle_types=obstacle_types_str,
        )
        world_xml = sc['sdf']
        scenario_info = sc['info']
        start_x, start_y, start_yaw = sc['start']
        if sc['goal'] is not None:
            has_initial_goal = True
            goal_x, goal_y = sc['goal']
        else:
            has_initial_goal = False
            goal_x, goal_y = 0.0, 0.0

        if layout_str == 'maze':
            preview_path = os.path.join(maps_dir, f'maze_seed{seed}_preview.png')
            render_preview(sc, preview_path)
            scenario_info['preview_png'] = preview_path

        print(
            f"[sim.launch.py] Scenario resolved: layout={layout_str}, seed={seed}, "
            f"start=({start_x:.3f}, {start_y:.3f}, yaw={start_yaw:.3f} rad), "
            f"goal={f'({goal_x:.3f}, {goal_y:.3f})' if has_initial_goal else 'None'}, "
            f"shortest_path_m={scenario_info.get('shortest_path_m')}, "
            f"obstacles={len(scenario_info.get('obstacles', []))}",
            flush=True,
        )

    with open(world_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(world_xml)

    info_path = os.path.join(maps_dir, 'current_scenario_info.json')
    try:
        with open(info_path, 'w', encoding='utf-8') as f:
            f.write(info_to_json(scenario_info))
    except OSError:
        pass

    model_path = os.path.join(pkg_share, 'models', 'xe_tu_hanh', 'model.sdf')
    bridge_config = os.path.join(pkg_share, 'config', 'bridge.yaml')
    rviz_config = os.path.join(pkg_share, 'config', 'rviz.rviz')
    avoid_config = os.path.join(
        pkg_share,
        'config',
        'avoid_params_maze.yaml' if layout_str == 'maze' else 'avoid_params.yaml',
    )
    cnn_config = os.path.join(pkg_share, 'config', 'cnn_params.yaml')
    slam_config = os.path.join(
        pkg_share,
        'config',
        'slam_params_maze.yaml' if layout_str == 'maze' else 'slam_params.yaml',
    )

    # 1. Gazebo Sim 10.5: headless (-s -r) by default, or with GUI (-r) if gui:=true
    gz_cmd = ['gz', 'sim', '-r', world_path] if gui else ['gz', 'sim', '-s', '-r', world_path]
    gz_sim_proc = ExecuteProcess(
        cmd=gz_cmd,
        additional_env={'QT_QPA_PLATFORM': 'xcb'},
        output='screen',
    )

    # 2. Spawn robot entity in Gazebo at resolved start pose (world frame)
    spawn_robot_node = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_xe_tu_hanh',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '-world', 'room_world',
            '-file', model_path,
            '-name', 'xe_tu_hanh',
            '-x', f'{start_x:.4f}',
            '-y', f'{start_y:.4f}',
            '-z', '0.01',
            '-Y', f'{start_yaw:.4f}',
        ],
    )

    # 3. Single ros_gz_bridge configured via config/bridge.yaml
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
        output='screen',
        parameters=[
            {'config_file': bridge_config},
            {'use_sim_time': use_sim_time},
        ],
    )

    # 4. Static TF world -> map: slam_toolbox initializes 'map' at the robot's starting pose in 'world'
    static_tf_world_map = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='world_to_map_tf',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '--x', f'{start_x:.6f}',
            '--y', f'{start_y:.6f}',
            '--z', '0.0',
            '--roll', '0.0',
            '--pitch', '0.0',
            '--yaw', f'{start_yaw:.6f}',
            '--frame-id', 'world',
            '--child-frame-id', 'map',
        ],
    )

    # 5. Fixed joint static transforms: base_link -> laser_frame, camera_link, imu_link
    static_tf_laser = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_to_laser_tf',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '--x', '0.0',
            '--y', '0.0',
            '--z', '0.0585',
            '--roll', '0.0',
            '--pitch', '0.0',
            '--yaw', '0.0',
            '--frame-id', 'base_link',
            '--child-frame-id', 'laser_frame',
        ],
    )

    static_tf_camera = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_to_camera_tf',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '--x', '0.15',
            '--y', '0.0',
            '--z', '0.0185',
            '--roll', '0.0',
            '--pitch', '0.0',
            '--yaw', '0.0',
            '--frame-id', 'base_link',
            '--child-frame-id', 'camera_link',
        ],
    )

    static_tf_imu = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_to_imu_tf',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=[
            '--x', '0.0',
            '--y', '0.0',
            '--z', '0.0',
            '--roll', '0.0',
            '--pitch', '0.0',
            '--yaw', '0.0',
            '--frame-id', 'base_link',
            '--child-frame-id', 'imu_link',
        ],
    )

    # 6. Goal Manager node (handles start/goal markers, world->map goal conversion, and RViz /goal_pose)
    goal_manager_node = Node(
        package='xe_tu_hanh',
        executable='goal_manager',
        name='goal_manager',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'start_x': start_x,
            'start_y': start_y,
            'start_yaw': start_yaw,
            'has_initial_goal': has_initial_goal,
            'goal_world_x': goal_x,
            'goal_world_y': goal_y,
            'goal_world_yaw': 0.0,
        }],
    )

    actions = [
        gz_sim_proc,
        spawn_robot_node,
        bridge_node,
        static_tf_world_map,
        static_tf_laser,
        static_tf_camera,
        static_tf_imu,
        goal_manager_node,
    ]

    # 7. SLAM (Node C: slam_toolbox online async) vs fallback identity map->odom when slam:=false
    if use_slam:
        slam_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slam_pkg_share, 'launch', 'online_async_launch.py')
            ),
            launch_arguments={
                'slam_params_file': slam_config,
                'use_sim_time': 'true' if use_sim_time else 'false',
                'autostart': 'true',
                'use_lifecycle_manager': 'false',
            }.items(),
        )
        actions.append(slam_launch)
    else:
        static_tf_map_odom = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='map_to_odom_fallback_tf',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=[
                '--x', '0.0',
                '--y', '0.0',
                '--z', '0.0',
                '--roll', '0.0',
                '--pitch', '0.0',
                '--yaw', '0.0',
                '--frame-id', 'map',
                '--child-frame-id', 'odom',
            ],
        )
        actions.append(static_tf_map_odom)

    # 8. RViz2 (with QT_QPA_PLATFORM=xcb for WSLg X11/GLX compatibility)
    if use_rviz:
        rviz_node = Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            additional_env={'QT_QPA_PLATFORM': 'xcb'},
            parameters=[{'use_sim_time': use_sim_time}],
            arguments=['-d', rviz_config],
        )
        actions.append(rviz_node)

    # 8b. Interactive 2D Control Panel GUI (enabled when panel:=true)
    if use_panel:
        panel_node = Node(
            package='xe_tu_hanh',
            executable='control_panel',
            name='control_panel',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        )
        actions.append(panel_node)

    # 9. Node A: Autonomous Obstacle Avoidance (enabled when avoid:=true)
    if use_avoid:
        avoid_node = Node(
            package='xe_tu_hanh',
            executable='avoid_obstacle',
            name='avoid_obstacle',
            output='screen',
            parameters=[
                avoid_config,
                {'use_sim_time': use_sim_time},
            ],
        )
        actions.append(avoid_node)

    # 10. Node B: CNN Obstacle Classifier (enabled when cnn:=true)
    if use_cnn:
        raw_venv_arg = LaunchConfiguration('venv_site_packages').perform(context).strip()
        default_venv = os.environ.get(
            'XE_VENV_SITE_PACKAGES',
            os.path.join(
                os.path.expanduser('~'),
                'venvs',
                'xe',
                'lib',
                f'python{sys.version_info.major}.{sys.version_info.minor}',
                'site-packages',
            ),
        )
        venv_site = os.path.expanduser(raw_venv_arg if raw_venv_arg else default_venv)
        if not os.path.isdir(venv_site):
            raise RuntimeError(
                f"[sim.launch.py] Node B (cnn:=true) requires PyTorch site-packages, "
                f"but directory '{venv_site}' was not found. Pass "
                f"venv_site_packages:=/path/to/site-packages or set env XE_VENV_SITE_PACKAGES."
            )
        cur_py_path = os.environ.get('PYTHONPATH', '')
        merged_py_path = f'{venv_site}:{cur_py_path}' if cur_py_path else venv_site
        cnn_node = Node(
            package='xe_tu_hanh',
            executable='classify_obstacle',
            name='classify_obstacle',
            output='screen',
            additional_env={'PYTHONPATH': merged_py_path},
            parameters=[
                cnn_config,
                {'use_sim_time': use_sim_time},
            ],
        )
        actions.append(cnn_node)

    return actions


def generate_launch_description():
    default_venv_site = os.environ.get(
        'XE_VENV_SITE_PACKAGES',
        os.path.join(
            os.path.expanduser('~'),
            'venvs',
            'xe',
            'lib',
            f'python{sys.version_info.major}.{sys.version_info.minor}',
            'site-packages',
        ),
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'venv_site_packages',
            default_value=default_venv_site,
            description='Path to Python virtualenv site-packages containing PyTorch for Node B (or set env XE_VENV_SITE_PACKAGES)',
        ),
        DeclareLaunchArgument(
            'layout',
            default_value='room',
            description='World layout type: room (default, preserves Step 1-4 hashes) or maze',
        ),
        DeclareLaunchArgument(
            'seed',
            default_value='0',
            description='Random seed for deterministic world generation (room or maze)',
        ),
        DeclareLaunchArgument(
            'special',
            default_value='0',
            description='Number of room obstacles replaced with person/vehicle (default 0 preserves base room hash)',
        ),
        DeclareLaunchArgument(
            'cell_size',
            default_value='1.4',
            description='Maze cell pitch in meters (default 1.4m -> 1.25m clear corridor width >= 1.20m)',
        ),
        DeclareLaunchArgument(
            'rows',
            default_value='6',
            description='Number of maze rows (default 6)',
        ),
        DeclareLaunchArgument(
            'cols',
            default_value='6',
            description='Number of maze columns (default 6)',
        ),
        DeclareLaunchArgument(
            'loops',
            default_value='4',
            description='Number of internal maze walls removed to form loops for SLAM (default 4)',
        ),
        DeclareLaunchArgument(
            'start',
            default_value='',
            description='Start pose in WORLD coordinates "x,y" or "x,y,yaw" (default 0,0,0 in room; cell 0,0 in maze)',
        ),
        DeclareLaunchArgument(
            'start_cell',
            default_value='',
            description='Start cell in maze "r,c" (overrides start if specified)',
        ),
        DeclareLaunchArgument(
            'start_yaw',
            default_value='',
            description='Optional start yaw in radians when using start_cell (auto-faces open neighbor if omitted)',
        ),
        DeclareLaunchArgument(
            'goal',
            default_value='',
            description='Goal position in WORLD coordinates "x,y"',
        ),
        DeclareLaunchArgument(
            'goal_cell',
            default_value='',
            description='Goal cell in maze "r,c" (defaults to "5,5" in maze when goal is omitted)',
        ),
        DeclareLaunchArgument(
            'obstacles',
            default_value='0',
            description='Number of corridor obstacles to place in maze (default 0)',
        ),
        DeclareLaunchArgument(
            'obstacle_seed',
            default_value='0',
            description='Independent random seed for corridor obstacle placement and types',
        ),
        DeclareLaunchArgument(
            'obstacle_types',
            default_value='box,cylinder,person,vehicle',
            description='Comma-separated list of obstacle classes to sample from',
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='false',
            description='Run Gazebo with GUI window if true, headless (-s -r) if false',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 window if true',
        ),
        DeclareLaunchArgument(
            'panel',
            default_value='false',
            description='Launch interactive 2D Control Panel GUI (Tkinter) if true',
        ),
        DeclareLaunchArgument(
            'avoid',
            default_value='false',
            description='Start Node A (avoid_obstacle) if true',
        ),
        DeclareLaunchArgument(
            'cnn',
            default_value='false',
            description='Start Node B (classify_obstacle PyTorch CNN) if true',
        ),
        DeclareLaunchArgument(
            'slam',
            default_value='false',
            description='Start Node C (slam_toolbox online async) if true',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation clock for all ROS 2 nodes',
        ),
        DeclareLaunchArgument(
            'render_engine',
            default_value='ogre2',
            description='Gazebo sensor rendering engine (ogre2 or ogre)',
        ),
        DeclareLaunchArgument(
            'rtf',
            default_value='1.0',
            description='Target Gazebo real_time_factor (default 1.0)',
        ),
        OpaqueFunction(function=_launch_setup),
    ])
