from glob import glob

from setuptools import find_packages, setup

package_name = "warehouse_lab"
nodes = {
    "simulator_node": "simulator_node:SimulatorNode",
    "robot_tf_node": "robot_tf_node:RobotTfNode",
    "sensor_model_node": "sensor_model_node:SensorModelNode",
    "motion_model_node": "motion_model_node:MotionModelNode",
    "localizer_node": "localizer_node:LocalizerNode",
    "patrol_node": "patrol_node:PatrolNode",
}

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Ashrith Sagar",
    maintainer_email="ashrithy@wilp.bits-pilani.ac.in",
    description="Sensor model, motion models and localisation of a warehouse robot.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        # `ros2 run warehouse_lab <name>` runs <Class>.main()
        "console_scripts": [
            f"{name} = {package_name}.nodes.{target}.main"
            for name, target in nodes.items()
        ],
    },
)
