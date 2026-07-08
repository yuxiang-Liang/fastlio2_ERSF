# AGENTS.md

## Cursor Cloud specific instructions

This repo (`fast_lio` / **FAST-LIO-ERSF**) is a **ROS 1 Noetic** catkin C++ package
(LiDAR-inertial odometry). The base VM is Ubuntu 24.04, which has no native ROS 1, so
the environment is set up via **RoboStack (conda) ROS Noetic** and lives in the VM
snapshot. The pieces below already exist in the snapshot — you normally only build & run.

### Environment layout (already in the snapshot)
- Conda env `ros_env` (ROS Noetic desktop + `pcl-ros`, `eigen-conversions`, compilers, `cmake<4`) at `~/miniforge3`.
- Catkin workspace at `~/catkin_ws`:
  - `src/fast_lio` → symlink to `/workspace` (this repo, the actual package).
  - `src/livox_ros_driver` → a **message-only shim** package providing `CustomMsg`/`CustomPoint`.
    RoboStack has no `livox_ros_driver`; the repo only needs those message headers to compile
    (real Livox hardware/driver is not required to build or to run with Velodyne/Ouster data).
- `~/ros_toolchain/cxx17-g++` → compiler wrapper that appends `-std=c++17` (see gotchas).

### Activate the environment (every new shell)
```
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ros_env
source ~/catkin_ws/devel/setup.bash   # after a build exists
```

### Build
Build from the workspace root, passing the C++17 wrapper. Because of a message-generation
race in the repo's `CMakeLists.txt`, do a clean build in two steps:
```
cd ~/catkin_ws
catkin_make -DCMAKE_CXX_COMPILER=$HOME/ros_toolchain/cxx17-g++ fast_lio_generate_messages livox_ros_driver_generate_messages
catkin_make -DCMAKE_CXX_COMPILER=$HOME/ros_toolchain/cxx17-g++
```
Incremental rebuilds: just re-run the second command. Output binary: `~/catkin_ws/devel/lib/fast_lio/fastlio_mapping`.

### Non-obvious gotchas (important)
- **C++17 wrapper is required.** Conda ships PCL 1.15 which needs C++17, but the repo hardcodes
  `-std=c++14` and `set(CMAKE_CXX_STANDARD 14)`. The wrapper appends `-std=c++17` last (last `-std` wins in gcc).
  Do not drop `-DCMAKE_CXX_COMPILER=$HOME/ros_toolchain/cxx17-g++`.
- **CPATH is set in the conda env** (`$CONDA_PREFIX/etc/conda/activate.d/zz_cpath.sh`) so `$CONDA_PREFIX/include`
  is on the header path. The repo's `CMakeLists.txt` overwrites `CMAKE_CXX_FLAGS`, which otherwise drops
  conda's injected include path and breaks `ros/ros.h` / `boost/*`. Keep the env activation intact.
- **Message-generation race:** a from-scratch parallel build can fail once with
  `fast_lio/Pose6D.h: No such file or directory`. The two-step build above avoids it; otherwise just re-run `catkin_make`.
- `git submodule update --init --recursive` must have run — `include/ikd-Tree` is a required submodule.

### Run (end-to-end)
Three terminals (see `launch/` for `mapping_{avia,horizon,ouster64,velodyne}.launch`; sensor configs in `config/`):
```
roscore
roslaunch fast_lio mapping_velodyne.launch rviz:=false   # node: /laserMapping
```
Then feed LiDAR+IMU data. **No dataset/rosbag is included in the repo**, so either `rosbag play <bag>` or
publish synthetic data. Note the `velodyne.yaml` topics are `/livox/lidar_192_168_1_106` and
`/livox/imu_192_168_1_106`. The node publishes `/Odometry`, `/cloud_registered`, `/Laser_map`, `/path`.
RViz is available on `DISPLAY=:1`: `rviz -d /workspace/rviz_cfg/loam_livox.rviz`.

### Tests / lint
There is no C++ lint config and no runnable automated test suite (the `rostest`/`rosbag` deps in
`package.xml` are unused — no test files exist). The build succeeding + the node producing `/Odometry`
from LiDAR+IMU is the effective end-to-end check.
