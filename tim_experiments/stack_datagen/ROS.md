# ROS 2 + Gazebo for stackgen (`ros/`)

A Docker image with ROS 2 Jazzy, Gazebo Harmonic, ros2_control, MoveIt 2 and the Annin Robotics AR4 arm.
Scanned objects and planner builds are exported to Gazebo worlds by `stackgen/export_sdf.py`.
`stackgen/place_plan.py` turns a build into an ordered list of pick-and-place steps.
Checks under `ros/tests/` show that each part runs. Nothing is installed on the host.

## Run

From `tim_experiments/stack_datagen`:

```
ros/run.sh build              # build the image stackgen-ros:jazzy (8 CPUs; ~3 min here, the base image was already local)
ros/run.sh test               # export the test worlds on the host, then run checks a-f in the container
ros/run.sh test g             # the optional AR4 demo (MoveIt to above the pick and the place pose of one step)
ros/run.sh test b d           # only some checks
ros/run.sh shell              # a bash shell in the container (ROS and the AR4 workspace are sourced)
ros/run.sh shell ros2 topic list
ros/run.sh gui                # Gazebo GUI on the desktop (see GUI below)
ros/run.sh gui --arm          # Gazebo GUI + AR4 + controllers + MoveIt + RViz
ros/run.sh down               # stop and remove this project's container and network
```

Export and plan on the host with the project venv:

```
MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.export_sdf asset scan_mug      # -> data/stackgen/ros/models/scan_mug
MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.export_sdf build scan_r3_app8_f5_rest_mix --table 0.75 --camera
                                                     # -> data/stackgen/ros/worlds/scan_r3_app8_f5_rest_mix
MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.place_plan scan_r3_app8_f5_rest_mix   # -> data/stackgen/ros/place_plans/
MUJOCO_GL=egl ../../.venv/bin/python -W ignore tests/test_export_sdf.py                         # 5 tests, a few seconds
```

`data/stackgen/ros/` (repo root) holds everything the container writes: worlds, models, camera frames,
check results (`checks/*.json`), logs and place plans. The container sees it at `/ws/out`.
The repo is mounted read-only at `/ws/repo`.

## What is in the image

| part | version |
|---|---|
| base image | `osrf/ros:jazzy-desktop` (Ubuntu 24.04), pinned by digest `sha256:2f520187...` |
| ROS 2 | Jazzy (ros-jazzy-desktop 0.11.0) |
| Gazebo | Harmonic, gz-sim 8.15.0 (ros-jazzy-gz-sim-vendor 0.0.13) |
| ros_gz (bridge, sim, image) | 1.0.25 |
| ros2_control / ros2_controllers | 4.50.0 / 4.43.1 |
| gz_ros2_control | 1.2.20 |
| MoveIt 2 | 2.12.4 (move_group, OMPL, Pilz, KDL) |
| AR4 | github.com/ycheng517/ar4_ros_driver at `4b88db1c924515f7ce343105d46a637ecf2d7659` (2026-04-04), built from source |

Why Jazzy and Harmonic: the AR4 driver's README says it is tested on Jazzy.
Harmonic is the Gazebo release paired with Jazzy (it comes with `ros-jazzy-ros-gz`).
The newer Lyrical + Jetty pair exists, but the AR4 packages are not tested there.

The full package list is in `/opt/stackgen_versions.txt` inside the image.
Image size: 6.67 GB (`docker images`). 5.61 GB of that is the base image, which was already on this machine.

## Isolation on a shared machine

Another project runs its own containers and possibly its own ROS and Gazebo on this machine. This setup stays apart:

- Compose project `stackgen-ros`, image `stackgen-ros:jazzy`. `ros/run.sh down` removes only this project's
  container and network.
- No host network. The network `stackgen-ros-net` is a private, internal bridge (no outside access).
- `ROS_DOMAIN_ID=87` and `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`: DDS stays inside the container.
- `GZ_PARTITION=stackgen_ros` and `GZ_IP=127.0.0.1`: Gazebo transport stays inside the container.
- 8 CPUs and 24 GB of memory at most (`cpus: 8`, `mem_limit`). The image build is limited to 8 CPUs too.
- The container runs as your user (uid 1000), with `HOME=/tmp/home`, so files in `data/stackgen/ros` stay yours.

## Rendering

The NVIDIA container runtime works. Gazebo renders with ogre2 on the GPU through EGL, without a display
(`--headless-rendering`). The renderer reported by Gazebo is `NVIDIA GeForce RTX 4090/PCIe/SSE2`.
The `libEGL warning: ... failed to create dri2 screen` lines in the logs are harmless: Mesa tries first, then
the NVIDIA EGL library is used.

## GUI

The tests never open a window. To look at a world yourself (Wayland session, so this goes through XWayland):

```
cd tim_experiments/stack_datagen
DISPLAY=:0 ros/run.sh gui                       # the camera table world of check d
DISPLAY=:0 ros/run.sh gui --arm                 # the AR4 world of check e, with MoveIt and RViz
DISPLAY=:0 ros/run.sh gui ../../data/stackgen/ros/worlds/<name>/world.sdf   # any exported world under data/stackgen/ros
```

`XAUTHORITY` is taken from your session (it is `/run/user/1000/.mutter-Xwaylandauth.*` here) and mounted
read-only. If the window does not open, run `xhost +si:localuser:$USER` once in your session.
The GUI container is removed when the window closes.

## Checks

`ros/run.sh test` writes each result to `data/stackgen/ros/checks/<check>.json` and prints PASS or FAIL.

Results of the last runs (2026-12-03; a-d from one `ros/run.sh test`, e-g from `ros/run.sh test e f g` after the
last launch-file change; a full run of a-f takes about 10 min):

| check | what | result |
|---|---|---|
| a | headless `gz sim` on the table world, `/clock` bridged to ROS 2 by `ros_gz_bridge` | PASS: 73525 messages, sim time 0 -> 188 s in 5 s wall (this world runs unthrottled), monotonic; first message 34 s after start |
| b | 5 scans (cereal box, cracker box, soup can, mug, sugar box) dropped 2 mm onto a table, 3 s in Gazebo and in MuJoCo, final poses compared | PASS: all within 2 cm; differences 0.2 mm (mug), 0.8 mm (can), 3.9, 4.9, 6.0 mm (sugar, cereal, cracker box); RTF 4.7 |
| c | planner build `scan_r3_app8_f5_rest_mix` (33 scans, wall 0.67 m high) at its final poses, 5 s | FAIL: 13/33 objects within 2 cm (MuJoCo from the same poses: 33/33); the top courses fall, largest move 884 mm; RTF 0.65 unthrottled; load 85 s |
| d | RGB camera, frame to ROS 2 through `ros_gz_image`, saved as PNG | PASS: 960x720 frame at `data/stackgen/ros/camera/check_d_rgb.png`, rendered on the RTX 4090 (EGL) |
| e | AR4 on the table under gz_ros2_control | PASS: 3 controllers active, `/joint_states` at 59 Hz, a 6-joint trajectory goal reached with 0.0000 rad error (tolerance 0.02), gripper open 13.5 mm per jaw (target 14), closed 0.5 mm; up in 43 s |
| f | MoveIt pose goal: `ee_link` 0.30 m in front of the base, 0.20 m above the table, gripper down; table and objects in the planning scene | PASS: MoveIt SUCCESS; measured `ee_link` 2.3 mm and 0.6 degrees from the goal; plan + execute 5.2 s; up in 73 s (one 30 s spawner retry, see below) |
| g (optional) | MoveIt to above the pick pose and above the place pose of one place-plan step | PASS: both goals reached (2.0 mm / 1.6 degrees and 2.5 mm / 1.8 degrees); but only 5 of the 10 objects of the partial build were within 2 cm of their planned poses, already before the arm moved (see below) |

In check b the boxes differ most. In MuJoCo they tilt by 1.5-3 degrees while settling (they move 4-6 mm);
in Gazebo they stay upright (under 1 mm). The can and the mug agree to under 1 mm.

Demo g uses `scan_app_20261203_133154` (10 small scans: two boot cans with apples on top, film cameras)
shrunk to 0.7x and centred 0.33 m in front of the arm (`data/stackgen/ros/place_plans/demo_scan_app_20261203_133154_k0.7.json`,
10/10 steps pass in MuJoCo). The world holds the objects of steps 0-8 at their place poses and the object of
step 9 (a film camera at 0.7x) at the staging spot. The arm moves with the gripper pointing down to 3 cm above
the object's top at the staging spot (`data/stackgen/ros/camera/demo_above_pick.png`), then over the place spot
at the plan's approach height (`demo_above_place.png`; fingertips 3 cm above where the object's top would be
at that height). Nothing is grasped. In Gazebo the partial build did not stay as planned:
one apple rolled off the table (1.6 m), three film cameras and one can moved 15-29 cm. That happened in the
first seconds of simulation, before the arm moved; the arm's motions moved nothing (same numbers after). This is the same
Bullet-versus-MuJoCo gap as in check c.

The frame of check d shows the table from the front with the five scans upright and correctly textured:
the Van's Honey Crunch cereal box on the left, the Cheez-It box turned 20 degrees, the soup can, the red
enamel mug with its handle, and the Domino sugar box on the right, with sun shadows on the table.

## Export to Gazebo (`stackgen/export_sdf.py`)

```
python -m stackgen.export_sdf asset <asset_id> [--out DIR] [--scale S] [--overwrite]
python -m stackgen.export_sdf build <name> [--out DIR] [--table HEIGHT] [--camera] [--step 0.001] [--rtf 1]
```

An asset becomes a Gazebo model `models/<asset_id>/` (or `<asset_id>__s<scale>` when scaled).
A build becomes `worlds/<name>/world.sdf`, `world.json` (names, assets, scales, poses, masses) and `models/`.
API: `export_asset`, `export_world(placements, out_dir, table=..., camera=...)`, `export_build`, plus
`read_model` and `read_world` for tests.

How the model matches stackgen.sim:

- Same frames: the model origin is the asset's canonical origin (bounding-box centre). Poses are written as
  SDF `x y z roll pitch yaw` with R = Rz(yaw) Ry(pitch) Rx(roll); `sdf_to_pose7` converts back.
- Scale `s` multiplies vertices and the centre of mass by s, the mass by s^3 and the inertia by s^5.
- Collision: the same convex pieces as stackgen.sim (one `<collision>` per piece). Each piece is an OBJ with
  `optimization="convex_hull"`, so Bullet uses a convex hull shape for it.
- Bullet adds a 1 mm margin around every convex shape. The exporter shrinks each piece by 1 mm to cancel it.
  Without that, objects rest 1-4 mm higher than in MuJoCo.
- Visual: the scan's textured mesh (`meshes/<asset_id>.obj/.mtl/.png`). The file and material names are unique
  per asset on purpose: Gazebo's renderer caches textures by file name, and with one shared name every scan
  showed the first scan's texture.
- Friction 0.6, as in stackgen.sim. Bullet multiplies the two surfaces' coefficients, so the exporter writes
  sqrt(0.6) = 0.775 for Bullet (0.775 x 0.775 = 0.6). DART takes the smaller one, so it gets 0.6.
  Torsional and rolling friction are 0. Restitution is 0.
- The table is one static link (top and four legs). Its top is at `--table HEIGHT`; the build is lifted by
  that height. Without a table the build stands on the ground plane.
- Physics engine: bullet-featherstone (the AR4's mimic gripper joint needs it), step 1 ms.
  DART also works (`--engine dart`), but it ran at ~0.2x real time with three meshes.

## Placement plans (`stackgen/place_plan.py`)

```
python -m stackgen.place_plan <build> [--arm-base X Y] [--staging X Y] [--check-time 2]
       [--workspace-scale K --workspace-center X Y] [--out FILE]
```

Output: `data/stackgen/ros/place_plans/<build>.json`. It knows nothing about the robot.

- Order: an object comes after every object that supports it (the build's `parents`). Among the objects that
  are ready, the lowest goes first (bottoms within 2 cm are one layer). Ties go far to near from the arm base,
  so the arm does not reach over what it has built.
- Per step: object id, scale, mass, pick pose (a staging spot on the table beside the build, in the same
  orientation as the place pose), place pose, and the approach: straight down from a height 5 cm above
  everything placed so far under the object's footprint. Whether the descent is clear is recorded too.
- Check per step: MuJoCo with only the objects placed so far, at their final poses, for 2 s.
  A step passes if nothing blows up and nothing moves more than 1.5 cm.
  Whether everything came to a full rest is recorded, but not required: planner builds often creep by a few mm.

Results (2 s per check; every descent was clear of the objects already placed):

| build | objects | steps that pass | fully at rest | largest move | time |
|---|---|---|---|---|---|
| `scan_r3_app8_f5_rest_mix` | 33 | 33/33 | 10/33 | 4.7 mm | 9 s |
| `scan_app_20261203_143903` | 20 | 20/20 | 20/20 | 3.1 mm | 4 s |
| `scan_app_20261203_123102` | 10 | 10/10 | 10/10 | 0.7 mm | 0.5 s |
| `scan_app_20261203_133154`, shrunk to 0.7x for the AR4 | 10 | 10/10 | 5/10 | 0.3 mm | 1.3 s |

In the 33-object wall, 23 partial walls still creep by 1.7-4.7 mm after 2 s. The finished build does the same in
the planner's own check ("quasi" static). With the old rule (full rest required) only 10 of 33 steps passed.

## The AR4 and our builds

The AR4 (mk3) is a small 6-axis arm. Its numbers:

| | AR4 | source |
|---|---|---|
| reach | 629 mm (maker); 600 mm in RoboDK and Encycam | [OSE wiki](https://wiki.opensourceecology.org/wiki/AR4_Robot_Arm), [review](https://www.cloudspress.com/?p=616629), [RoboDK](https://robodk.com/robot/Annin-Robotics/AR4), [Encycam](https://encycam.com/component-library/annin-ar4/) |
| payload | 1.9 kg (maker); 1 kg in RoboDK and Encycam | same |
| repeatability | 0.2 mm | same |
| gripper opening | 0.8 to 28.8 mm (each jaw moves 0-14 mm) | measured from the URDF meshes |
| reach for a top-down grasp | wrist centre at most 0.528 m from the shoulder; fingertips at most ~0.59 m out at table height, ~0.54 m at 0.3 m above it; in practice 0.2-0.55 m from the base axis | computed from the URDF link lengths and joint limits |

Our builds against that:

- Gripper: no object in any scan build fits between the jaws (28.8 mm open). Over all 2433 placements in
  the scan builds, the narrowest horizontal width is 35 mm (a foam brick at 0.66x), 5% are under 51 mm and
  the median is 88 mm. Per build, the median is 50-250 mm.
- Mass: in each build 50-100% of the objects weigh 1.9 kg or less. The heaviest objects in scaled builds
  weigh 3-12.7 kg. With the 1 kg figure, fewer fit.
- Size: most builds are 0.9-2 m wide (walls 1-1.7 m at 1-1.5x scale). From one base position the arm
  works in a ring 0.2-0.55 m from its base. A straight wall 0.2 m deep with its front 0.25 m from the base
  fits only if it is at most ~0.6 m long (its far corners must stay within 0.55 m). So our walls cannot be
  built from one position. They need a rail or a mobile base, or an arm with about twice the reach.
- Builds that do fit the workspace: `scan_app_20261203_133154` (0.32 x 0.27 x 0.34 m: apple, boot can,
  film camera), `scan_tower_real` (0.30 x 0.24 x 0.49 m), `scan_tower_mix` (0.29 x 0.31 x 0.69 m; its top is
  above comfortable reach) and `scan_app_20261203_132728` (0.51 x 0.31 x 0.16 m). Their objects are light enough,
  but the stock gripper still cannot hold them.

So the AR4 fits small table-top builds for motion and planning work. For real grasps of our objects it needs a
wider gripper (about 100 mm or more) or a suction cup on the flat tops of the boxes.

## The AR4 in Gazebo

`ros/launch/ar4_world.launch.py` starts a stackgen world, the AR4 (mk3, with gripper) under gz_ros2_control,
its three controllers, and optionally MoveIt's move_group and RViz. It follows the AR4's own
`annin_ar4_gazebo` and `annin_ar4_moveit_config` launch files, with these changes:

- Our worlds have gravity. The AR4's own world has gravity off.
- The URDF gives every joint `effort="-1"` (no limit). bullet-featherstone uses that number directly as the
  joint motor's force limit, so the motors had a negative limit and the arm sagged and lagged (first run: the
  trajectory aborted at 0.2 rad error). The launch file sets the limit to 100 (`effort:=` argument).
- In Gazebo, `link_1` (the turntable) has no collision shape. Its mesh ends 3.5 mm above the base plate, and
  Bullet puts a 1 cm margin around mesh shapes, so it rubbed on the table and friction held joint 1 at zero.
  MoveIt still has the full model.
- Controllers are spawned once the simulation runs (0.5 s of sim time on `/clock`), all three by one spawner.
  Gazebo needs about 40 s to load this world before its first step (see Limits), and controllers can only
  switch once it steps: with the default 5 s timeout the switch failed. Three separate spawners also blocked
  each other on their shared lock.
- With MoveIt running, the spawner's first request to the controller manager sometimes gets no reply.
  The spawner retries after 30 s and the retry worked every time; start-up then takes 1-3 min instead of 40 s.
- The arm stands on the table top at the spawn pose (`x y z yaw`, default 0 0 0.75 0). The robot's root frame
  `world` is the arm base. At joint zero the arm points along -y of that frame.

MoveIt plans in the robot frame. `ArmClient.add_world_to_scene` (in `ros/tests/arm.py`) gives MoveIt the
table top and each object's bounding box (from `world.json`, which now lists an `aabb` per object), so plans
go around them.

## Limits and what does not work

- Check c fails: a 33-object planner wall falls apart in Gazebo, though it stands in MuJoCo.
  See the check c row above and the physics notes below. Gazebo with Bullet is not a drop-in judge of
  our builds' stability.
- Load time. Gazebo takes 34 s to load the 5-object table world (28 collision pieces), about 40 s for the AR4
  world (26 pieces, the arm, a camera) and 80-90 s for the 33-object build (125 pieces). It grows with the
  number of collision pieces; the mug alone has 24. We did not profile where the time goes.
- Bullet uses mesh shapes with a 1 cm margin for the AR4's own links. The fingers are about 1 cm "fatter" in
  contact than they look. This matters for grasping (see the plan below).
- No grasping. The AR4 gripper opens 28.8 mm; none of our scanned objects is that narrow.
- The tests run one Gazebo at a time: all worlds use the world name `stackgen` and one Gazebo partition.
- The GUI command is written for this machine's XWayland session; it was not run here (no windows were opened).
- The `libEGL warning` lines in the logs are harmless.
- MoveIt's result does not report a planning time here (it is 0). Check f reports the wall time of plan plus
  execution instead.

## Plan for pick-and-place in Gazebo

What exists now: worlds with the build objects, the AR4 under ros2_control, MoveIt planning to pose goals,
and a place plan with an order, pick and place poses and approach heights.

What is missing:

1. Grasp generation. For each step: a grasp in the object's frame (two contact faces for jaws, or a flat
   face for suction), its pre-grasp and lift poses, and a check that the closed gripper does not hit the
   neighbours. The object widths above mean the AR4 needs a different end effector first.
2. Holding the object. Friction grasps in Gazebo slip unless contact is tuned well. Two simpler ways:
   - Gazebo's `DetachableJoint` system (one per object, with attach and detach topics): fix the object to the
     gripper link when the jaws close, release it at the place pose.
   - Spawn and remove instead of carrying: `/world/stackgen/create` and `/world/stackgen/remove` services
     (`ros_gz_sim create`, `gz service`), for tests of the placing order only.
3. Placing order and execution. A small ROS 2 node that reads `place_plan.json` and, per step:
   move above the pick pose, descend, close or attach, lift, move to the approach height above the place
   pose, descend straight down, open or detach, retreat. MoveIt `/move_action` for free motions,
   Cartesian paths (`/compute_cartesian_path`) or Pilz `LIN` for the straight descents.
4. Regrasp and reorientation. Place poses that are rotated (objects lying on a side) need the object turned
   on the way, or a regrasp at the staging spot. The plan keeps the place orientation at pick time, so a
   staging spot only works if the object can rest in that orientation.
5. Checking each step in Gazebo. After each release, read `/world/stackgen/pose/info` and compare with the
   plan, as check c does. Stop if an object moves more than 1.5 cm.

Interfaces in use:

| what | name | type |
|---|---|---|
| plan and execute | `/move_action` | `moveit_msgs/action/MoveGroup` |
| arm trajectory | `/joint_trajectory_controller/follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory` |
| gripper | `/gripper_controller/gripper_cmd` | `control_msgs/action/GripperCommand` (0 closed, 0.014 open) |
| joint state | `/joint_states` | `sensor_msgs/msg/JointState` |
| sim time | `/clock` (bridged) | `rosgraph_msgs/msg/Clock` |
| camera | `/stackgen/camera/image` (via `ros_gz_image`) | `sensor_msgs/msg/Image` |
| object poses | `/world/stackgen/pose/info` (Gazebo transport) | `gz.msgs.Pose_V` |
| add / remove objects | `/world/stackgen/create`, `/world/stackgen/remove` | Gazebo services |
| pause / step | `/world/stackgen/control` | `gz.msgs.WorldControl` |

Note: `/world/stackgen/scene/info` returns the poses the models were loaded with, not the current ones.
Use `pose/info`.

Physics settings that matter:

- Engine: bullet-featherstone. Its solver settings are fixed in gz-physics (50 iterations, erp2 0.02);
  SDF cannot change them. DART also loads our worlds but ran at ~0.2x real time with three mesh objects.
- Step: 1 ms (MuJoCo in stackgen.sim: 2 ms, with elliptic friction cones, impratio 10 and noslip, which hold
  stacks much better).
- Contact shapes: each convex piece becomes one convex hull (`optimization="convex_hull"`, built with VHACD at
  load, one hull per piece) with a 1 mm margin, which the exporter shrinks away. Meshes without `optimization`
  become concave GImpact shapes with a 1 cm margin. The AR4's own links are such meshes.
- Friction: Bullet multiplies the two coefficients; DART takes the smaller one. The exporter writes
  per-engine values so that the effective value is 0.6 in both. Torsional friction defaults to 1 in
  bullet-featherstone; the exporter sets it to 0, like MuJoCo's condim 3.
- Joint effort limits: must be finite and positive for bullet-featherstone's joint motors (see "The AR4 in
  Gazebo").
- What helps the 33-object wall (check c, objects within 2 cm after 5 s; MuJoCo 33/33):

  | setting | within 2 cm | largest move |
  |---|---|---|
  | step 1 ms, shrink 1 mm (default) | 13/33 | 884 mm |
  | step 0.5 ms | 17/33 | 834 mm |
  | shrink 2 mm (objects 1 mm smaller than in MuJoCo) | 22/33 | 896 mm |

  Both help a little; neither keeps the wall up. In all runs nothing moves more than 1.2 cm in the first
  0.1 s, then the upper courses slide and fall from about 0.25 s. A likely cause (not proven): the build
  poses come from MuJoCo, whose soft contacts let objects overlap slightly; Bullet pushes overlaps apart, and
  these walls rest on small contact patches. The better result with 2 mm shrink points that way.
  For stability checks keep MuJoCo as the judge; use Gazebo for the robot side.
- Grasping later: friction grasps need stiff finger contacts. Expect to tune the finger collision shapes
  (replace the meshes by boxes to avoid the 1 cm margin) and the grip force, or use a detachable joint.
