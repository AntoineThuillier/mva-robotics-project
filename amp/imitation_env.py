"""Single-clip imitation environment (article, section 8.4): no task, the character only has to
move like one mocap clip. With w_G = 0 and w_S = 1 in the agent config, the reward is the style
reward of the discriminator alone.

    env = build_imitation_env(num_envs=4096, device="cuda:0", env_file="configs/imitation/dance_b_env.yaml")

Same character, physics, PD, fall detection, RSI, Φ and mocap handling as the Target Heading
environment (amp/heading_env.py), with two differences:

    observation   the character state only (no goal g)
    task reward   0 (the goal schedule of the parent class still runs, but nothing sees it)
"""

from pathlib import Path

import envs.env_builder as env_builder        # imported first: sets the simulators' import order
import envs.smp_env as smp_env

from amp.heading_env import TaskHeadingEnv, DEFAULT_ENGINE_FILE

PROJECT = Path(__file__).resolve().parents[1]


def build_imitation_env(num_envs, device, env_file, engine_file=DEFAULT_ENGINE_FILE,
                        visualize=False, record_video=False):
    env_config, engine_config = env_builder.load_configs(env_file, engine_file)
    return ImitationEnv(env_config=env_config, engine_config=engine_config, num_envs=num_envs,
                        device=device, visualize=visualize, record_video=record_video)


class ImitationEnv(TaskHeadingEnv):

    def _compute_obs(self, env_ids=None):
        return smp_env.SMPEnv._compute_obs(self, env_ids)     # character state only

    def _update_reward(self):
        self._reward_buf[:] = 0.0
        self._prev_com[:] = self.calc_com()
        return
