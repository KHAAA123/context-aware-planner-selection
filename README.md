# Context-aware global planner selection for a hospital delivery robot

Simulation and analysis code for a hospital medication-delivery robot running ROS 2 Humble, Nav2 and the Regulated Pure Pursuit (RPP) controller in Gazebo Classic 11. The code:

- screens global planners on hospital maps;
- runs closed-loop navigation experiments with A*, Theta*, FM2 and a Voronoi-skeleton planner;
- evaluates context-aware planner selectors (AHP weights + TOPSIS ranking) offline on the recorded runs;
- runs pedestrian experiments with HuNavSim.

Run logs, result tables and analysis plans are not part of this repository; they are released separately with the data.

## Repository layout

| Folder | Content |
|---|---|
| `nav2_ws/src/hospital_planners` | C++ Nav2 global-planner plugins: FM2 (saturated fast marching square) and a Voronoi-skeleton planner |
| `nav2_ws/src/actor_collider` | Gazebo plugin that gives HuNavSim pedestrians a collision cylinder visible to the LiDAR |
| `robot_model` | URDF digital twin of the robot, mesh, simulation launch file, RViz config |
| `step_a_screening` | Docker image, map building from the simulated LiDAR, start–goal pair generation, geometric screening of planner configurations, Python reference planners (FM2, Voronoi), map 1 |
| `step_b` | Closed-loop runner (`scripts/run_step_b.py`), parallel launch scripts (`run_map.sh`, `run_official.sh`, `run_map_b6.sh`), Nav2 configurations, selector implementations (H1, H1.1, H1.2, H1.3, H1.3-RC) and offline evaluation and test scripts |
| `step_c` | Pedestrian simulation: agent configurations, world generation for HuNavSim, a patch for `hunav_gazebo_wrapper`, crowd evaluation |
| `map2_clinic` | Clinic world (map 2), built from the Open-RMF clinic, and its maps |
| `map3_hospital` | Procedurally generated inpatient floor (map 3), its narrowed layouts (`b1/`) and maps |
| `analysis` | Additional analysis scripts and the launchers of later experiment batches |
| `demo` | Launches one pedestrian run with the Gazebo and RViz windows open |

Comments and some file names are in Vietnamese.

## Requirements

- Docker with an NVIDIA GPU (optional). The image is defined in `step_a_screening/docker/Dockerfile`: Ubuntu 22.04, ROS 2 Humble, Nav2 1.1.20, Gazebo 11.
- Third-party assets, **not included**, to be fetched from their original repositories:
  - AWS RoboMaker Hospital World (MIT-0) and its Gazebo Fuel models: `step_a_screening/docker/setup_hospital_world.sh` places them in `third_party/aws-robomaker-hospital-world`.
  - Gazebo Fuel models used by the clinic world (`map2_clinic/world/fuel_models`).
  - HuNavSim and its Gazebo wrapper (MIT), built in `hunav_ws`, with `step_c/patches/hunav_gazebo_wrapper_HandleObstacles2.patch` applied, and lightsfm (BSD-3-Clause).

The scripts expect the repository at `/home/kha/hospital_delivery_robot`, the path at which `step_a_screening/docker/run.sh` mounts it into the container. Clone it there, or edit the `H=` / `ROOT` lines of the launch and analysis scripts.

## Build

```bash
docker build -t hospital_nav:humble --build-arg UID=$(id -u) --build-arg GID=$(id -g) step_a_screening/docker/
step_a_screening/docker/run.sh                 # shell in the container
cd /home/kha/hospital_delivery_robot/nav2_ws && colcon build --symlink-install
```

## Running

- **Planner screening (step A):** see `step_a_screening/README.md`.
- **Closed-loop runs (one map, one stack):**
  ```bash
  step_b/run_map.sh --domain D --port P --world W.world --model-path MP --map M.yaml --map-loc L.yaml \
      --spawn X Y --pairs pairs_H.csv --results DIR [--planners "AStar ThetaStar FM2 Voronoi"] [--params nav2.yaml]
  ```
  Each stack uses its own ROS domain and Gazebo port, so several stacks can run in parallel. An interrupted batch resumes, because `run_step_b.py` skips runs already in `runs.csv`. Examples for each map are in `analysis/chay_*.sh`.
- **Outcomes and offline evaluation:** `step_b/scripts/outcomes.py`, `evaluate_contexts.py` and the `test_*.py` scripts, run from `step_b/scripts`.
- **Pedestrians:** `step_c/make_crowd_world.sh` builds the crowd world; then run `run_map.sh --crowd step_c/worlds/<map> --runner-args "--people --replan 2"`.
- **Demo with GUI:** `demo/chay_minh_hoa_nguoi.sh <output dir> "FM2 Voronoi"` (needs a `pairs_H.csv` in the output directory); stop it with `demo/dung_minh_hoa.sh`.

Launch scripts kill only processes whose environment carries their own ROS domain or Gazebo port. Choose domains that no real robot on the network uses.

## License

No license has been chosen yet; all rights reserved by the authors. Third-party assets keep their own licenses.
