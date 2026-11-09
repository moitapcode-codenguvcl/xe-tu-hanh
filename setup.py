from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'xe_tu_hanh'


def files_in(pattern):
    return [p for p in glob(pattern) if os.path.isfile(p)]


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), files_in('launch/*.py')),
        (os.path.join('share', package_name, 'config'), files_in('config/*')),
        (os.path.join('share', package_name, 'worlds'), files_in('worlds/*')),
        (os.path.join('share', package_name, 'models', 'xe_tu_hanh'),
            files_in('models/xe_tu_hanh/*')),
        (os.path.join('share', package_name, 'models', 'cnn'),
            files_in('models/cnn/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='doanhuynhanhvu',
    maintainer_email='doanhuynhanhvu@todo.todo',
    description='Do an xe tu hanh 4 banh: Gazebo Sim + ROS 2 lyrical + SLAM + CNN',
    license='MIT',
    extras_require={
        'test': ['pytest'],
    },
    entry_points={
        'console_scripts': [
            'avoid_obstacle = xe_tu_hanh.avoid_obstacle:main',
            'classify_obstacle = xe_tu_hanh.classify_obstacle:main',
            'control_panel = xe_tu_hanh.control_panel:main',
            'gen_world = xe_tu_hanh.gen_world:main',
            'goal_manager = xe_tu_hanh.goal_manager:main',
        ],
    },
)
