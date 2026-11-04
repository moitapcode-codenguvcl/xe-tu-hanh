from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'xe_tu_hanh'


def files_in(pattern: str):
    return [f for f in glob(pattern) if os.path.isfile(f)]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), files_in('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), files_in('config/*')),
        (os.path.join('share', package_name, 'worlds'), files_in('worlds/*.sdf')),
        (os.path.join('share', package_name, 'scripts'), files_in('scripts/*')),
        (os.path.join('share', package_name, 'models', 'xe_tu_hanh'), files_in('models/xe_tu_hanh/*')),
        (os.path.join('share', package_name, 'models', 'cnn'), files_in('models/cnn/*')),
        (os.path.join('share', package_name, 'maps'), files_in('maps/*')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Đoàn Huỳnh Anh Vũ',
    maintainer_email='maintainer@todo.todo',
    description='Autonomous mobile robot simulation package for ROS 2 Lyrical and Gazebo Sim 10.5',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'gen_world = xe_tu_hanh.gen_world:main',
            'avoid_obstacle = xe_tu_hanh.avoid_obstacle:main',
            'classify_obstacle = xe_tu_hanh.classify_obstacle:main',
            'goal_manager = xe_tu_hanh.goal_manager:main',
        ],
    },
)
