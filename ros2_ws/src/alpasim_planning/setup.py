from setuptools import find_packages, setup

package_name = 'alpasim_planning'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        (
            "share/" + package_name,
            ["package.xml"],
        ),
        (
            "share/" + package_name + "/config",
            ["config/vavam_planner.yaml"],
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='lab',
    maintainer_email='liyang08.wang@polyu.edu.hk',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        "console_scripts": [
            'alpamayo2_edge_trajectory_planner = alpasim_planning.alpamayo2_edge_trajectory_planner:main',
            (
                "synthetic_trajectory_planner = "
                "alpasim_planning.synthetic_trajectory_planner:main"
            ),
            (
                "vavam_trajectory_planner = "
                "alpasim_planning.vavam_trajectory_planner:main"
            ),
            (
                "ground_truth_replay_planner = "
                "alpasim_planning.ground_truth_replay_planner:main"
            ),
        ],
    },
)
