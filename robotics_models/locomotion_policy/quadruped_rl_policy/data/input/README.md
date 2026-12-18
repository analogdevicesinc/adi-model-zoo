# Input

Two closed-loop MuJoCo Ant rollouts of the shipped actor, both `[64, 112]` float32. Each row is one proprioceptive observation the PPO actor maps to 8 joint torque commands: `qpos[2:]` (13), `qvel` (14), clipped external contact forces (84), and a TimeFeatureWrapper time-remaining feature (1).

Both were captured on the native-mujoco `Ant-v5` env with the observation rebuilt to match the RL-Zoo `Ant-v3` layout the policy was trained on, because `Ant-v3` needs the deprecated `mujoco_py`. The actor was fed that raw observation. The upstream PPO agent was trained behind a VecNormalize observation scaling that the shipped actor does not include, so these are the states this actor visits, not the upstream agent's gait.

| File | Window | Measured state range | Demo result |
|---|---|---|---|
| `observations.npy` (default) | steps 136-199 of `env.reset(seed=0)`, after a warm-up; time feature 0.864 to 0.801 | `qvel` -5.07 to +6.02, contact channels non-zero on 6.58% of entries | action norm mean 2.2269 / max 2.6204, 27.2% of joint commands at the actuator limit |
| `observations_startup.npy` | the reset transient, steps 0-63 straight out of `env.reset(seed=0)`; time feature 1.000 to 0.937 | `qvel` -11.73 to +11.27, contact channels non-zero on 3.91% of entries | action norm mean 1.9405 / max 2.6121, 17.6% of joint commands at the limit |

Demo numbers from `python/demo.py`.

The two windows are different regimes of the same episode. Out of reset the joint velocities swing about twice as wide as after the warm-up, and fewer bodies are in contact.

## Provenance

Both files are one closed-loop rollout of the int8 ONNX actor on `Ant-v5` from `env.reset(seed=0)`, recorded under mujoco 3.11.0, gymnasium 1.3.0 and onnxruntime 1.28.0: `observations_startup.npy` is steps 0 to 63 and `observations.npy` steps 136 to 199. Recreating them needs mujoco and gymnasium at those versions, which are not in `python/requirements.txt`.

Both files are recorded from the MuJoCo simulator rather than from a robot, and no external corpus is redistributed here, so they carry the catalog's own licence. The actor they were captured from is extracted from the RL-Zoo PPO `Ant-v3` agent published in DLR-RM/rl-trained-agents under the MIT terms in `LICENSE`.

Swap in observations from your own robot's state estimator to drive the policy on your hardware.
