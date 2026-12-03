# ros2_warehouse_ws

A small warehouse robot for the AIMLCZG528 lab webinars (ROS 2 Jazzy):

- **W1, sensor and motion model:** what a LiDAR beam tells the robot, how odometry drifts, and how the two together localise the robot.
- **W2, ML for localisation:** builds on W1. A small classifier picks how many candidate poses the localiser checks.

Everything runs on a CPU. Gazebo is optional (`sim:=gazebo`).

## Build

```shell
source /opt/ros/jazzy/setup.bash
sudo apt install -y ros-jazzy-xacro ros-jazzy-joint-state-publisher ros-jazzy-joint-state-publisher-gui \
                    ros-jazzy-teleop-twist-keyboard python3-numpy python3-yaml python3-sklearn python3-joblib
cd ros2_warehouse_ws
colcon build --symlink-install
source install/setup.bash
```

Optional, for Gazebo: `sudo apt install -y ros-jazzy-ros-gz`.

## Run (W1)

Drive the robot in a second terminal: `ros2 run teleop_twist_keyboard teleop_twist_keyboard`.

```shell
# Part 1: the beam model at a known pose. Red = measured beams (z_m), green = expected beams (z_e)
ros2 launch warehouse_lab sensor_model.launch.py
ros2 param set /simulator_node num_beams 9            # more beams
ros2 param set /simulator_node range_noise 0.3        # a noisier sensor
ros2 param set /sensor_model_node sigma_hit 0.3       # a more tolerant model

# Part 2a: a motion model on its own. The particle cloud spreads as the robot drives
ros2 launch warehouse_lab motion_model.launch.py                          # velocity model
ros2 launch warehouse_lab motion_model.launch.py motion_model:=odometry   # odometry model
ros2 service call /motion_model/reset std_srvs/srv/Trigger

# Part 2b: motion + sensor = localisation (the robot patrols by itself)
ros2 launch warehouse_lab localization.launch.py                      # perfect odometry
ros2 launch warehouse_lab localization.launch.py odom_noise:=0.1      # drifting odometry, corrected by the scans
ros2 param set /localizer_node correct false                          # dead reckoning only
ros2 param set /localizer_node num_candidates 9                       # more hypotheses
ros2 param set /simulator_node odom_turn_bias 0.05                    # a systematic turning error

# In Gazebo, and just the robot model
ros2 launch warehouse_lab sensor_model.launch.py sim:=gazebo          # any launch file, in Gazebo
ros2 launch warehouse_description display.launch.py
```

## Run (W2)

```shell
# The ML workflow: data -> train + check -> model file
ros2 run warehouse_ml generate_grid_dataset --rows 3000 --out grid_dataset.csv   # optional: a dataset ships in data/
ros2 run warehouse_ml train_grid_model                                # accuracy, confusion matrix, the rules it learnt
ros2 run warehouse_ml train_grid_model --data grid_dataset.csv        # train on your own dataset

# The model in ROS: odometry slips now and then; compare
ros2 launch warehouse_ml ml_localization.launch.py grid:=3     # always 3x3 (27 candidates): slow to recover
ros2 launch warehouse_ml ml_localization.launch.py grid:=7     # always 7x7 (147 candidates): recovers, 5x the work
ros2 launch warehouse_ml ml_localization.launch.py             # grid:=ml, the model picks 3x3 / 5x5 / 7x7 per scan
ros2 topic echo /grid_size
```

The model file is `~/.ros/warehouse_ml/grid_model.joblib` (parameter `model_path` of `grid_recommender_node`). If it doesn't exist, the node trains one from the shipped dataset on start-up.

## What is where

```plaintext
src/
├── warehouse_description/        the robot and the warehouse (data only)
│   ├── urdf/warehouse_bot.urdf.xacro
│   ├── config/warehouse.yaml     THE map: walls, shelves, dock (used by everything, including Gazebo)
│   └── config/gz_bridge.yaml     which Gazebo topics are mirrored into ROS
└── warehouse_lab/
    ├── warehouse_lab/models/     the ideas, without ROS (plain Python + numpy)
    │   ├── world.py              WarehouseMap: the map m, and ray casting (what a beam should measure)
    │   ├── lidar.py              SimulatedLidar: a few noisy beams
    │   ├── sensor_model.py       SensorModel -> BeamModel: p(z | x, m)
    │   ├── motion_model.py       MotionModel -> VelocityMotionModel, OdometryMotionModel: p(x_t | u_t, x_t-1)
    │   └── localizer.py          candidate poses, scored by the sensor model; keep the most likely
    ├── warehouse_lab/nodes/      the ROS side: each node wraps one idea
    │   ├── simulator_node.py     the robot's world: /cmd_vel in; /ground_truth/odom, /odom, /scan out
    │   ├── sensor_model_node.py  W1 part 1
    │   ├── motion_model_node.py  W1 part 2a
    │   ├── localizer_node.py     W1 part 2b
    │   ├── patrol_node.py        drives the robot from code
    │   └── robot_tf_node.py      puts the robot in RViz
    ├── launch/                   one launch file per part
    ├── rviz/warehouse.rviz
    └── test/test_models.py       python3 -m pytest src/warehouse_lab/test
└── warehouse_ml/                 (W2)
    ├── warehouse_ml/features.py  GridFeatures: what the model sees (beams, odometry, pose, nearest obstacle, scan fit)
    ├── warehouse_ml/dataset.py   GridDatasetGenerator: rows from simulation, labelled with the smallest grid that works
    ├── warehouse_ml/trainer.py   GridModelTrainer: decision tree; accuracy, confusion matrix, rules; saves the model file
    ├── warehouse_ml/recommender.py  GridRecommender: loads the model file, recommends a grid size
    ├── warehouse_ml/nodes/grid_recommender_node.py   the model inside ROS: /scan + /odom + pose -> /grid_size
    ├── data/grid_dataset.csv     a ready-made dataset
    └── launch/ml_localization.launch.py
```

## Topics

| Topic | Type | From |
| --- | --- | --- |
| `/cmd_vel` | `geometry_msgs/Twist` | teleop, `patrol_node` |
| `/ground_truth/odom` | `nav_msgs/Odometry` | simulator (true pose; only a simulator knows it) |
| `/odom` | `nav_msgs/Odometry` | simulator (wheel odometry; drifts when `odom_noise` > 0) |
| `/scan` | `sensor_msgs/LaserScan` | simulator (`num_beams`, `fov_deg`, `range_noise`) |
| `/map`, `/map/obstacles` | `OccupancyGrid`, `MarkerArray` | simulator (latched) |
| `/sensor_model/expected_scan`, `/sensor_model/markers` | `LaserScan`, `MarkerArray` | `sensor_model_node` |
| `/motion_model/particles`, `/motion_model/path` | `PoseArray`, `Path` | `motion_model_node` |
| `/localizer/pose`, `/localizer/path/*`, `/localizer/markers` | `PoseStamped`, `Path`, `MarkerArray` | `localizer_node` |
| `/grid_size` | `std_msgs/Int32` | `grid_recommender_node` (W2) |

## How to ...

- **Add an obstacle:** add a box to `src/warehouse_description/config/warehouse.yaml`, rebuild, relaunch. RViz, the simulator, the models and Gazebo all read this one file.
- **Use another sensor model:** subclass `SensorModel` (implement `beam_probabilities`), and use it in the node.
- **Use another motion model:** subclass `MotionModel` (implement `predict` and `sample`).
- **Drive from code:** see `patrol_node.py`. It publishes `geometry_msgs/Twist` on `/cmd_vel`.
- **Use another ML model:** change `GridModelTrainer` (any scikit-learn classifier), retrain; the node only needs the model file.
- **Record data from ROS:** `ros2 bag record /scan /odom /localizer/pose /ground_truth/odom`, replay with `ros2 bag play`.
