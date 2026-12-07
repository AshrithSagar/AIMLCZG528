from glob import glob

from setuptools import find_packages, setup

package_name = "warehouse_ml"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/data", glob("data/*.csv")),
        (f"share/{package_name}/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Ashrith Sagar",
    maintainer_email="ashrithy@wilp.bits-pilani.ac.in",
    description="A small ML model that picks the localizer's grid size.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            f"generate_grid_dataset = {package_name}.dataset:GenerateDatasetApp.main",
            f"train_grid_model = {package_name}.trainer:TrainModelApp.main",
            f"compare_grid_localization = {package_name}.comparison:CompareApp.main",
            f"grid_recommender_node = {package_name}.nodes.grid_recommender_node:GridRecommenderNode.main",
        ],
    },
)
