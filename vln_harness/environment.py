"""Native Habitat-Lab adapter: use logged primitives, never scoring GT for control."""
import json
import time
import numpy as np
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from gpt_vln.backend import LoggedR1Env, append_json, write_json
from .control import execute_route


class NativePrimitives:
    def __init__(self, env, vis_info=None):
        self.env, self.vis_info = env, vis_info
        self.budget = env.primitive_budget
        actions = env._env.sim.get_agent(0).agent_config.action_space
        self.turn_angle = actions[HabitatSimActions.TURN_LEFT].actuation.amount
        self.forward_step = actions[HabitatSimActions.MOVE_FORWARD].actuation.amount
        self.stop_observation = None
    @property
    def steps(self): return self.env.low_steps
    @property
    def distance(self): return self.env.traveled
    @property
    def done(self): return bool(self.env._env.episode_over) or self.steps >= self.budget
    def position(self): return self.env._env.sim.get_agent_state().position.copy()
    def orientation(self):
        q = self.env._env.sim.get_agent_state().rotation
        return np.array([q.imag[0], q.imag[1], q.imag[2], q.real])
    def primitive(self, action):
        if self.done: return False
        code = {'turn_left': HabitatSimActions.TURN_LEFT, 'turn_right': HabitatSimActions.TURN_RIGHT,
                'move_forward': HabitatSimActions.MOVE_FORWARD}[action]
        self.env.wrap_act(code, self.vis_info)
        return True
    def stop_stage(self):
        if self.done: return False
        self.stop_observation = self.env._env.step(HabitatSimActions.STOP)
        self.env.low_steps += 1
        append_json(self.env.episode_dir/'low_level.jsonl', {'step': self.steps, 'action': int(HabitatSimActions.STOP),
                    'before': self.position(), 'after': self.position(), 'collided': False})
        return True


@baseline_registry.register_env(name='ValidatedVLNEnv')
class ValidatedVLNEnv(LoggedR1Env):
    def __init__(self, config, dataset=None):
        super().__init__(config, dataset)
        self.harness_config = json.loads(config.HARNESS_OPTIONS)
        self.primitive_budget = int(config.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_STEPS)
        if config.VIDEO_OPTION:
            raise ValueError('ValidatedVLNEnv supports the headless evaluation protocol only')
    def step(self, action, vis_info=None, *args, **kwargs):
        started, old_collisions = time.monotonic(), self.collisions
        adapter = NativePrimitives(self, vis_info)
        receipt = execute_route(adapter, action, self.harness_config)
        state = self._env.sim.get_agent_state()
        observations = adapter.stop_observation
        if observations is None:
            observations = self.get_observation_at(state.position, state.rotation)
        done = adapter.done
        receipt.update(collision_count=self.collisions-old_collisions, execution_seconds=time.monotonic()-started,
                       episode_done=done)
        self.feedback = receipt
        append_json(self.episode_dir/'actions.jsonl', {'payload': action, 'feedback': receipt})
        append_json(self.episode_dir/'movement_receipts.jsonl', receipt)
        write_json(self.episode_dir/'trajectory.json', self.trajectory)
        return observations, self.get_reward(observations), done, self.get_info(observations)
