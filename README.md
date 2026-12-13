# Deep RL for Robotic Manipulation — TD3

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.3.7-00695C)
![robosuite](https://img.shields.io/badge/robosuite-1.5.2-455A64)
![Status](https://img.shields.io/badge/status-experimental-orange)

A robotics learning project exploring **Twin Delayed Deep Deterministic Policy Gradient (TD3)** for a Franka Panda arm in robosuite's **Door** task. The arm uses seven joint-velocity commands and one gripper command, with MuJoCo providing the physics simulation.

The published snapshot includes actor/critic networks, a replay buffer, and a checkpoint-free simulator test. The complete training loop and grasp/alignment experiments are under development in the local workspace; they are not yet included in the published snapshot. This repository does not claim a benchmark success rate or distribute trained weights.

## Simulation preview

[![Franka Panda moving beside the door in the MuJoCo simulator](assets/panda-door-demo.gif)](assets/panda-door-demo.mp4)

Eight seconds from the local Panda Door simulation, cropped to the MuJoCo viewer. [Watch the MP4 clip](assets/panda-door-demo.mp4).

## Quick start

Use Python 3.11 on Linux with a desktop session for the viewer. Headless simulation does not need a display or CUDA.

```bash
git clone https://github.com/Muhd-Mahmud/DeepRL-for-Robotic-Manipulation-TD3.git
cd DeepRL-for-Robotic-Manipulation-TD3
conda create -n td3-manipulator python=3.11 -y
conda activate td3-manipulator
python -m pip install -r requirements.txt
```

If the environment already exists, activate it instead of creating it again. The requirements include a CUDA 11.8 package index for PyTorch; choose a PyTorch build suitable for your machine when configuring GPU training. The simulator test itself does not import PyTorch.

Run the headless launch check:

```bash
python test.py
```

It creates the Panda Door environment, checks the eight-action interface, resets twice, and verifies finite observations and rewards while stepping the simulator. A successful run ends with:

```text
PASS: Panda Door | observations (64,) | actions (8,)
```

Open the native MuJoCo viewer:

```bash
python test.py --render --steps 200
```

This runs two short episodes using small random actions and closes automatically. It needs no checkpoint and does not train a policy or write model files. On macOS, the native viewer requires `mjpython` in place of `python`.

## Repairing the MuJoCo update

The verified combination is **robosuite 1.5.2 + MuJoCo 3.3.7**. Updating MuJoCo to 4.0.0 caused Panda initialization to fail with an `AssertionError` in robosuite's `get_joint_qpos_addr`. The dependency is now pinned in `requirements.txt`.

To repair an otherwise working existing environment without upgrading other packages:

```bash
conda activate td3-manipulator
python -m pip install --no-deps mujoco==3.3.7
python test.py
```

`--no-deps` is for the existing environment repair; use the full requirements installation for a fresh environment. Avoid upgrading MuJoCo independently of robosuite. Re-run the launch check after dependency changes.

For PyCharm, select the Python interpreter inside the `td3-manipulator` Conda environment and use the repository root as the working directory. Running the system Python can produce missing-package errors even when the Conda environment is installed.

## Project layout

| File | Purpose |
| --- | --- |
| `test.py` | Headless initialization/reset/step check and optional native viewer |
| `network.py` | PyTorch actor and critic network definitions and weight persistence |
| `buffer.py` | Replay buffer for off-policy learning |
| `main.py` | Environment/network entry point; differs between the published snapshot and local training workspace |
| `td3_agent.py` | TD3 work in progress; the published snapshot is not a complete runnable agent |
| `requirements.txt` | Dependencies, including the compatible MuJoCo pin |

The local development workspace additionally contains `train_td3.py`, `train_td3_grasp.py`, `train_td3_alignment_stage1.py`, `evaluate_td3_stage1.py`, and grasp diagnostics. Its populated `view_panda.py` loads a trained actor from `tmp/td3_reward_aligned_smoke/best/actor_td3`:

```bash
# Only in the development workspace with the trained actor present:
python view_panda.py
```

Check each experiment's source-actor path, output directory, and resume settings before training. Keep existing checkpoints and use a new output directory for a new experiment. Model files in `tmp/` and TensorBoard logs in `runs/` are excluded from Git.

## Experiment goals

- Learn continuous Panda joint-velocity and gripper control with TD3.
- Measure task completion separately from shaped training reward.
- Investigate finger-pad contact and handle alignment during door manipulation.

Opening the door, touching the handle, and achieving a stable grasp are different outcomes. Geometry-based alignment and contact-based reward experiments do not establish reliable grasping on their own.

## Contributing

Use a focused branch and pull request for a bug fix, documentation improvement, or experiment. Include the command used to validate the change; simulator changes should pass `python test.py` and viewer changes should also be checked with `--render`.

Credit genuine collaborators with GitHub's [co-authored commit format](https://docs.github.com/en/pull-requests/committing-changes-to-your-project/creating-and-editing-commits/creating-a-commit-with-multiple-authors). GitHub profile achievements are awarded by GitHub from qualifying activity; the technology badges above describe this project and are not achievement claims.

## References

- [TD3 paper — Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html)
- [robosuite documentation](https://robosuite.ai/docs/overview.html)
- [MuJoCo documentation](https://mujoco.readthedocs.io/)
