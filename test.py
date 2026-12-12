"""Check Panda Door initialization, reset and stepping without checkpoints.

Run ``python test.py`` headlessly or ``python test.py --render --steps 200``
to open the MuJoCo viewer. No training or checkpoint files are written.
"""

import argparse
from importlib.metadata import version
import time

import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper


def create_environment(*, render=False, steps=20):
    controller = suite.load_composite_controller_config(robot="Panda")
    velocity = suite.load_part_controller_config(default_controller="JOINT_VELOCITY")
    velocity["gripper"] = controller["body_parts"]["right"].get(
        "gripper", {"type": "GRIP"}
    )
    controller["body_parts"]["right"] = velocity

    raw = suite.make(
        "Door",
        robots=["Panda"],
        controller_configs=controller,
        has_renderer=render,
        renderer="mjviewer",
        has_offscreen_renderer=False,
        use_camera_obs=False,
        render_camera="frontview",
        horizon=steps,
        reward_shaping=True,
        control_freq=20,
    )
    return GymWrapper(raw)


def check_observation(observation, shape):
    if observation.shape != shape or not np.isfinite(observation).all():
        raise RuntimeError(f"Invalid observation: expected finite values with shape {shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Open the desktop viewer")
    parser.add_argument("--steps", type=int, default=20, help="Simulation steps per reset")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    print(f"robosuite {version('robosuite')} | MuJoCo {version('mujoco')}", flush=True)
    env = create_environment(render=args.render, steps=args.steps)
    try:
        if env.action_space.shape != (8,):
            raise RuntimeError("Expected seven Panda joint velocities plus one gripper action")
        rng = np.random.default_rng(42)
        # A second reset also exercises model rebuilding and controller setup.
        for episode in range(2):
            observation, _ = env.reset()
            check_observation(observation, env.observation_space.shape)
            for step in range(args.steps):
                action = rng.uniform(-0.1, 0.1, size=env.action_space.shape)
                observation, reward, terminated, truncated, _ = env.step(action)
                check_observation(observation, env.observation_space.shape)
                if not np.isfinite(reward):
                    raise RuntimeError("Non-finite simulation reward")
                if args.render:
                    env.render()
                    time.sleep(0.05)
                if terminated or truncated:
                    break
            print(f"Reset {episode + 1}: {step + 1} steps passed", flush=True)
        print(f"PASS: Panda Door | observations {env.observation_space.shape} | actions (8,)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
