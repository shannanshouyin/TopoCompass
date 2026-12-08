"""Translate native ETP routes into the shared measured-movement contract."""
import numpy as np
from movement import execute_checked


class RouteGraph:
    def __init__(self, action, current_position):
        self.action = action
        self.current = action['cur_vp']
        self.node_pos = {self.current: np.asarray(current_position)}
        if action['back_path'] is None:
            raise ValueError('Validated execution requires a physical back_path; teleport is forbidden')
        self.node_pos.update({vp: np.asarray(pos) for vp, pos in action['back_path']})
        target = action['stop_vp'] if action['act'] == 0 else action['front_vp']
        point = action['stop_pos'] if action['act'] == 0 else action['front_pos']
        self.node_pos[target] = np.asarray(point)
        path = [self.current] + [vp for vp, _ in action['back_path']]
        if path[-1] != target:
            raise ValueError('Back-path does not terminate at the requested route node')
        self.shortest_path = {self.current: {target: path}}
        self.ghost_aug_pos = {} if action['act'] == 0 else {action['ghost_vp']: np.asarray(action['ghost_pos'])}
    def front_to_ghost_dist(self, target): return 0., self.action['front_vp']
    def delete_ghost(self, target): pass  # The parent graph is updated only after the returned receipt.


def execute_route(adapter, action, config):
    if action['act'] not in (0, 4):
        raise ValueError('Unsupported navigation action')
    graph = RouteGraph(action, adapter.position())
    decision = {'action': 'stop' if action['act'] == 0 else 'move',
                'node_id': action['stop_vp'] if action['act'] == 0 else action['ghost_vp']}
    return execute_checked(adapter, graph, action['cur_vp'], decision, config)
