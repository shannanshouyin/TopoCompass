import json
import time
from pathlib import Path
import numpy as np
from habitat_baselines.common.baseline_registry import baseline_registry
from vlnce_baselines.common.environments import VLNCEDaggerEnv
from vlnce_baselines.models.graph_utils import GraphMap


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=serializable))
    temp.replace(path)


def append_json(path, value):
    with Path(path).open('a') as file:
        file.write(json.dumps(value, default=serializable) + '\n')


class BoundGraphMap(GraphMap):
    """Capture the actual matching branches without repeating nearest-neighbor queries."""
    def update_graph(self, *args, **kwargs):
        self.bindings = []
        return super().update_graph(*args, **kwargs)

    def _localize(self, qpos, kpos_dict, ignore_height=False):
        matched = super()._localize(qpos, kpos_dict, ignore_height)
        if kpos_dict is self.node_pos:
            if matched is not None:
                self.bindings.append(matched)
            elif not self.merge_ghost:
                self.bindings.append('g' + str(self.ghost_cnt))
        elif kpos_dict is self.ghost_mean_pos:
            self.bindings.append(matched if matched is not None else 'g' + str(self.ghost_cnt))
        return matched


@baseline_registry.register_env(name='LoggedR1Env')
class LoggedR1Env(VLNCEDaggerEnv):
    """Record real actions while retaining the original control and metric semantics."""
    def __init__(self, config, dataset=None):
        super().__init__(config, dataset)
        self.log_root = Path(config.RESULTS_DIR) / 'episodes'

    def reset(self):
        self.low_steps = 0
        self.traveled = 0.0
        self.collisions = 0
        self.feedback = None
        observations = super().reset()
        self.episode_dir = self.log_root / str(self._env.current_episode.episode_id)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.trajectory = [self._env.sim.get_agent_state().position.tolist()]
        return observations

    def wrap_act(self, act, vis_info):
        before = self._env.sim.get_agent_state().position.copy()
        observations = super().wrap_act(act, vis_info)
        after = self._env.sim.get_agent_state().position.copy()
        collided = bool(self._env.sim.previous_step_collided)
        self.low_steps += 1
        self.traveled += float(np.linalg.norm(after - before))
        self.collisions += int(collided)
        self.trajectory.append(after.tolist())
        append_json(self.episode_dir / 'low_level.jsonl', {
            'step': self.low_steps, 'action': int(act), 'before': before,
            'after': after, 'collided': collided,
        })
        return observations

    def step(self, action, vis_info=None, *args, **kwargs):
        before = self._env.sim.get_agent_state().position.copy()
        steps, distance, collisions = self.low_steps, self.traveled, self.collisions
        started = time.monotonic()
        result = super().step(action, vis_info, *args, **kwargs)
        after = self._env.sim.get_agent_state().position.copy()
        stopping = action['act'] == 0
        target = action['stop_pos'] if stopping else action['ghost_pos']
        self.feedback = {
            'action': 'stop' if stopping else 'move',
            'target_node_id': action['stop_vp'] if stopping else action['ghost_vp'],
            'target_position_snapshot': np.asarray(target).tolist(),
            'position_before': before.tolist(), 'position_after': after.tolist(),
            'target_residual_m': float(np.linalg.norm(after - target)),
            'low_level_steps': self.low_steps - steps + int(stopping),
            'traveled_distance_m': self.traveled - distance,
            'collision_count': self.collisions - collisions,
            'execution_seconds': time.monotonic() - started,
            'episode_done': bool(result[2]),
        }
        append_json(self.episode_dir / 'actions.jsonl', {'payload': action, 'feedback': self.feedback})
        write_json(self.episode_dir / 'trajectory.json', self.trajectory)
        return result

    def get_feedback(self):
        return self.feedback
