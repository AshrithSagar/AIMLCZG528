# ros2_warehouse_ws

A small warehouse robot demo:

- **W1, sensor and motion model:** what a laser beam tells the robot, and how odometry drifts.
- **W2, ML for localisation:** builds on W1. A small classifier picks how many candidate poses the localiser checks.

Most of it runs on a CPU. Gazebo is optional (`sim:=gazebo`).

**Start here:**

- New to the lab? [Getting started](#getting-started) has the four setup steps.
- Something not working? Check [Troubleshooting](#troubleshooting) first.
- Questions from the webinar are answered in the [FAQs](#faqs-w1).

Contents: [Getting started](#getting-started) · [Run (W1)](#run-webinar-1) · [FAQs](#faqs-w1) · [Run (W2)](#run-w2) · [Troubleshooting](#troubleshooting) · [What is where](#what-is-where) · [Topics](#topics) · [How to ...](#how-to-)

## Getting started

### On the BITS virtual lab

ROS 2 Jazzy and the packages below are already installed.

```shell
conda deactivate                     # ROS uses the system Python, not conda's
cd ~/workspace                       # only this folder is kept when the VM is terminated
git clone https://github.com/AshrithSagar/AIMLCZG528.git
cd AIMLCZG528/ros2_warehouse_ws
colcon build --symlink-install
source install/setup.bash            # Have to do this in every new terminal opened.
```

Keep everything you want to keep inside the `workspace` folder: everything outside it is wiped when the VM is terminated.

## Run (Webinar-1)

Slides: [W1-slides.pdf](../slides/S1-26/W1-slides.pdf)

Drive the robot from a second terminal (after `source install/setup.bash`): `ros2 run teleop_twist_keyboard teleop_twist_keyboard`. Keys: `i` forward, `,` back, `j`/`l` turn.

### Part 1: the sensor model

```shell
ros2 launch warehouse_lab sensor_model.launch.py
ros2 param set /simulator_node num_beams 9            # more beams
ros2 param set /simulator_node range_noise 0.3        # a noisier sensor
ros2 param set /sensor_model_node sigma_hit 0.3       # a more tolerant model
```

What you see, with a known map m and the robot's known pose x:

- **red beams and dots:** what the laser measured, z_m;
- **green beams:** what the map says the laser _should_ measure from this pose, z_e;
- **text at each beam:** z_m, z_e, the error z_m − z_e, and p(z_k | x, m), how well that reading fits. The beam model scores the error: small error, high p.

### Part 2: the motion model

```shell
ros2 launch warehouse_lab motion_model.launch.py                          # velocity model
ros2 launch warehouse_lab motion_model.launch.py motion_model:=odometry   # odometry model
ros2 service call /motion_model/reset std_srvs/srv/Trigger                # start the cloud again
```

The **blue arrows** are possible poses (particles) predicted by the motion model alone. With no sensor to correct them, they spread out as the robot drives.

### A glimpse of localisation

```shell
ros2 launch warehouse_lab localization.launch.py odom_noise:=0.1     # the robot patrols by itself
ros2 param set /localizer_node correct false                         # switch the laser correction off
```

- **green path:** where the robot really is (only a simulator knows this);
- **red path:** where the robot thinks it is from its **wheels alone** (dead reckoning). It drifts;
- **blue path:** wheels **plus the laser** (the sensor model corrects the drift).

Localisation will be covered in more depth later, in webinar-2.

### FAQs (W1)

- **Is ROS 2's publish/subscribe MQTT?** Same idea, different system. ROS 2 uses DDS: nodes find each other directly on the network, with no central broker in between.
- **Can a topic carry anything?** Each topic has one fixed message type (e.g. `/scan` is always `sensor_msgs/LaserScan`). The type is the contract between publisher and subscriber: `ros2 interface show sensor_msgs/msg/LaserScan`.
- **Gazebo vs RViz?** Different jobs. **Gazebo is a simulator**: with `sim:=gazebo` it replaces our light `simulator_node` and produces `/scan` and `/odom` with real physics. **RViz is a visualiser**: it only draws topics, in either case. The rest of the nodes don't change, because the topics are the same.
- **`ros2 run` vs `ros2 launch`?** `ros2 run <package> <node>` starts one node. `ros2 launch <package> <file>.launch.py` starts several nodes with their parameters (see `launch/`).
- **Where do I add an obstacle?** In `src/warehouse_description/config/warehouse.yaml` (not the URDF, which describes the robot). Rebuild, relaunch.
- **How do I start my own node?** Subclass `rclpy.node.Node`, give it a name, create its subscriptions (with a callback) and publishers, then `rclpy.spin(node)`. Every node in `warehouse_lab/nodes/` has this shape.

## Run (Webinar-2)

Slides: [W2-slides.pdf](../slides/S1-26/W2-slides.pdf) · Notes: [W2-notes.pdf](../slides/S1-26/W2-notes.pdf)

First time only: `sudo apt install -y python3-sklearn python3-joblib` (the ML libraries, for the system Python that ROS uses), then `ros2 run warehouse_ml train_grid_model` once.

```shell
# The ML workflow: data -> train + check -> model file
ros2 run warehouse_ml generate_grid_dataset --rows 3000 --out grid_dataset.csv   # optional: a dataset ships in data/
ros2 run warehouse_ml train_grid_model                                # accuracy, confusion matrix, the rules it learnt
ros2 run warehouse_ml train_grid_model --data grid_dataset.csv        # train on your own dataset
ros2 run warehouse_ml compare_grid_localization                       # with vs without ML, one table, ~10 s, no RViz

# The model in ROS: odometry slips now and then; compare
ros2 launch warehouse_ml ml_localization.launch.py grid:=3     # always 3x3 (27 candidates): slow to recover
ros2 launch warehouse_ml ml_localization.launch.py grid:=11    # always 11x11 (363 candidates): recovers, 13x the work
ros2 launch warehouse_ml ml_localization.launch.py             # grid:=ml, the model picks 3x3 / 7x7 / 11x11 per scan
ros2 topic echo /grid_size

# Without and with ML side by side: one robot, the same slips
ros2 launch warehouse_ml compare_localization.launch.py             # fixed 3x3 (red) vs ML (blue); green = truth
ros2 launch warehouse_ml compare_localization.launch.py fixed:=11   # fixed 11x11 vs ML
ros2 launch warehouse_ml compare_localization.launch.py model_path:=$HOME/grid_model.joblib   # a model you trained with --out
```

In RViz, the grid cells are coloured by how likely the robot is to be there: dark purple unlikely, yellow likely; the green arrow is the best pose. The text under the robot shows each localiser's error, its grid size and the candidates it checks per scan on average.

What the localiser shows of its grid, switchable while it runs (`/ml/localizer_node` in the side-by-side launch):

```shell
ros2 param set /localizer_node show_headings true   # every hypothesis as a small arrow: 7x7 grid = 49 cells x 3 headings = 147
ros2 param set /localizer_node show_top 5           # the top 5 instead of the top 3 (#1 green, then orange); 0 hides them
ros2 param set /localizer_node print_grid true      # every probability in the terminal, one table per heading, + the top 3
ros2 param set /localizer_node show_grid false      # hide the coloured cells
```

In RViz, tick **Floor cells (0.1 m)** to see the whole floor cut into cells of the same size as the candidate grid: the localiser only scores the small window around its estimate (local), not all 100 x 80 = 8,000 cells of the floor x 3 headings = 24,000 hypotheses (global).

`compare_grid_localization` drives the same patrol (with the same slips) three times, fixed 3x3, fixed 11x11 and ML, and prints:

```plaintext
grid size          candidates/scan  ms/scan  mean error  time > 15 cm  sizes used
fixed 3x3                       27      0.7     0.095 m           14%  3x3 100%
fixed 11x11                    363      9.4     0.065 m            3%  11x11 100%
ML (3x3/7x7/11x11)              36      1.2     0.068 m            4%  3x3 96%, 7x7 2%, 11x11 2%
```

With ML: about the accuracy of 11x11, at about the cost of 3x3. Try `--slip-size 0.8` or `--laps 2 --seeds 3`.

The model file is `~/.ros/warehouse_ml/grid_model.joblib` (parameter `model_path` of `grid_recommender_node`). If it doesn't exist, the node trains one from the shipped dataset on start-up.

## Troubleshooting

| Problem                                                     | Fix                                                                 |
| ----------------------------------------------------------- | ------------------------------------------------------------------- |
| `ros2: command not found`                                   | `source /opt/ros/jazzy/setup.bash`                                  |
| `Package 'warehouse_lab' not found` / `No executable found` | build, then `source install/setup.bash` in this terminal            |
| Build errors about Python modules                           | `conda deactivate`, then `rm -rf build install log` and build again |
| My files disappeared                                        | keep them inside the `workspace` folder on the VM                   |
| RViz shows nothing                                          | Fixed Frame must be `map` (top-left panel)                          |
| Teleop does nothing                                         | the teleop terminal needs keyboard focus                            |

## What is where

```plaintext
src/
├── warehouse_description/        the robot and the warehouse (data only)
│   ├── urdf/warehouse_bot.urdf.xacro   the robot
│   ├── config/warehouse.yaml     the map: walls, shelves, dock (used by everything, including Gazebo)
│   └── config/gz_bridge.yaml     which Gazebo topics are mirrored into ROS
├── warehouse_lab/                (W1)
│   ├── warehouse_lab/models/     the ideas, without ROS (plain Python + numpy)
│   │   ├── world.py              WarehouseMap: the map m, and ray casting (z_e)
│   │   ├── lidar.py              SimulatedLidar: a few noisy beams (z_m)
│   │   ├── sensor_model.py       SensorModel -> BeamModel: p(z | x, m)
│   │   ├── motion_model.py       MotionModel -> VelocityMotionModel, OdometryMotionModel
│   │   ├── localizer.py          candidate poses, scored by the sensor model; keep the most likely
│   │   └── route.py              the patrol route (used by patrol_node and the W2 comparison)
│   ├── warehouse_lab/nodes/      the ROS side: each node wraps one idea
│   │   ├── simulator_node.py     the world: /cmd_vel in; /ground_truth/odom, /odom, /scan out
│   │   ├── sensor_model_node.py  part 1
│   │   ├── motion_model_node.py  part 2
│   │   ├── localizer_node.py     localisation
│   │   ├── patrol_node.py        drives the robot from code
│   │   └── robot_tf_node.py      puts the robot in RViz
│   ├── launch/                   one launch file per part
│   ├── rviz/warehouse.rviz       the RViz layout (File > Save Config overwrites it)
│   └── test/test_models.py       python3 -m pytest src/warehouse_lab/test
└── warehouse_ml/                 (W2)
    ├── warehouse_ml/features.py  what the model sees (beams, odometry, pose, nearest obstacle, scan fit)
    ├── warehouse_ml/dataset.py   rows from simulation, labelled with the smallest grid that works
    ├── warehouse_ml/trainer.py   decision tree; accuracy, confusion matrix, rules; saves the model file
    ├── warehouse_ml/recommender.py   loads the model file, recommends a grid size
    ├── warehouse_ml/comparison.py    with vs without ML, side by side, without ROS (compare_grid_localization)
    ├── warehouse_ml/nodes/grid_recommender_node.py   the model inside ROS: /scan + /odom + pose -> /grid_size
    ├── warehouse_ml/launch_tools.py  what the W2 launch files share (slipping simulator, the nodes)
    ├── data/grid_dataset.csv     a ready-made dataset
    ├── launch/ml_localization.launch.py       one localiser: grid:=3 | 5 | 7 | ml
    ├── launch/compare_localization.launch.py  fixed grid and ML side by side (namespaces /fixed, /ml)
    └── rviz/compare.rviz         the RViz layout for the side-by-side launch
```

## Topics

| Topic                                                        | Type                                 | From                                                     |
| ------------------------------------------------------------ | ------------------------------------ | -------------------------------------------------------- |
| `/cmd_vel`                                                   | `geometry_msgs/Twist`                | teleop, `patrol_node`                                    |
| `/ground_truth/odom`                                         | `nav_msgs/Odometry`                  | simulator (true pose; only a simulator knows it)         |
| `/odom`                                                      | `nav_msgs/Odometry`                  | simulator (wheel odometry; drifts when `odom_noise` > 0) |
| `/scan`                                                      | `sensor_msgs/LaserScan`              | simulator (`num_beams`, `fov_deg`, `range_noise`)        |
| `/map`, `/map/obstacles`                                     | `OccupancyGrid`, `MarkerArray`       | simulator (latched)                                      |
| `/sensor_model/expected_scan`, `/sensor_model/markers`       | `LaserScan`, `MarkerArray`           | `sensor_model_node`                                      |
| `/motion_model/particles`, `/motion_model/path`              | `PoseArray`, `Path`                  | `motion_model_node`                                      |
| `/localizer/pose`, `/localizer/path/*`, `/localizer/markers` | `PoseStamped`, `Path`, `MarkerArray` | `localizer_node`                                         |
| `/grid_size`                                                 | `std_msgs/Int32`                     | `grid_recommender_node` (W2)                             |
| `/fixed/localizer/*`, `/ml/localizer/*`, `/ml/grid_size`     | as above                             | `compare_localization.launch.py` (W2)                    |

## How to ...

- **Change the robot:** edit `src/warehouse_description/urdf/warehouse_bot.urdf.xacro` (e.g. `body_h`), rebuild, and check it with `ros2 launch warehouse_description display.launch.py`.
- **Change the simulation rates:** parameters `rate_hz` (motion, 20 Hz) and `scan_rate_hz` (laser, 5 Hz) of `simulator_node`, read at start-up.
- **Show a new topic in RViz:** publish it with a `header.frame_id` (e.g. `map`), then in RViz: Add → By topic.
- **Use another sensor model:** subclass `SensorModel` (implement `beam_probabilities`), and use it in the node.
- **Use another motion model:** subclass `MotionModel` (implement `predict` and `sample`).
- **Drive from code:** see `patrol_node.py`. It publishes `geometry_msgs/Twist` on `/cmd_vel`.
- **Use another ML model:** change `GridModelTrainer` (any scikit-learn classifier), retrain; the node only needs the model file.
- **Record data:** `ros2 bag record /scan /odom /ground_truth/odom`, replay with `ros2 bag play <folder>`.
