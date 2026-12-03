cmake_minimum_required(VERSION 3.8)
project(warehouse_description)

find_package(ament_cmake REQUIRED)

# Data-only package: install the folders so other packages can find them with get_package_share_directory().
install(DIRECTORY urdf config launch rviz DESTINATION share/${PROJECT_NAME})

ament_package()
