"""Measured execution receipts; no scoring goals or task success are consulted."""
import numpy as np
from vendor.graph_utils import calculate_vp_rel_pos_fts, heading_from_quaternion


def point(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Invalid position telemetry')
    return value.copy()


def move_checked(sim, destination, config):
    destination = point(destination)
    before = point(sim.position())
    start_steps, start_distance = sim.steps, sim.distance
    tolerance = config['arrival_tolerance_m']
    status, reason, stalled = 'partial', 'command_finished_outside_tolerance', 0
    residual = float(np.linalg.norm(before - destination))
    if residual > tolerance:
        orientation = np.asarray(sim.orientation(), dtype=float)
        if orientation.shape != (4,) or not np.isfinite(orientation).all() or np.linalg.norm(orientation) < 1e-8:
            raise ValueError('Invalid orientation telemetry')
        angle, _, _ = calculate_vp_rel_pos_fts(before, destination, heading_from_quaternion(orientation))
        turn_angle = float(getattr(sim, 'turn_angle', 30.))
        forward_step = float(getattr(sim, 'forward_step', .25))
        if not np.isfinite([turn_angle, forward_step]).all() or turn_angle <= 0 or forward_step <= 0:
            raise ValueError('Invalid primitive actuation amounts')
        degrees = (round(np.degrees(angle) / turn_angle) * turn_angle) % 360
        if degrees > 180:
            degrees -= 360
        distance = float(np.linalg.norm((destination - before)[[0, 2]]))
        actions = (['turn_left' if degrees > 0 else 'turn_right'] * int(round(abs(degrees) / turn_angle))
                   + ['move_forward'] * int(distance // forward_step))
        for action in actions:
            old = point(sim.position())
            if not sim.primitive(action):
                reason = 'primitive_budget_or_environment_done'
                break
            after = point(sim.position())
            residual = float(np.linalg.norm(after - destination))
            if residual <= tolerance:
                break
            if action == 'move_forward':
                stalled = stalled + 1 if np.linalg.norm(after - old) < config['minimum_progress_m'] else 0
                if stalled >= config['stall_steps']:
                    status, reason = 'blocked', 'consecutive_forward_steps_without_progress'
                    break
    after = point(sim.position())
    residual = float(np.linalg.norm(after - destination))
    if residual <= tolerance:
        status, reason = 'reached', 'within_position_tolerance'
    elif sim.steps >= sim.budget:
        reason = 'primitive_budget_exhausted'
    return {'status': status, 'reason': reason, 'target_position': destination.tolist(),
            'position_before': before.tolist(), 'position_after': after.tolist(),
            'target_residual_m': residual, 'low_level_steps': sim.steps - start_steps,
            'traveled_distance_m': sim.distance - start_distance}


def execute_checked(sim, graph, node, decision, config):
    action, target = decision['action'], decision['node_id']
    before = point(sim.position()); old_steps, old_distance = sim.steps, sim.distance
    if action == 'move':
        _, front = graph.front_to_ghost_dist(target)
        destination = point(graph.ghost_aug_pos[target])
        route = [(vp, graph.node_pos[vp]) for vp in graph.shortest_path[node][front][1:]]
        route.append((None, destination))
    else:
        destination = point(graph.node_pos[target])
        route = [(vp, graph.node_pos[vp]) for vp in graph.shortest_path[node][target][1:]]
        # Also verify current-node STOP against its measured position.
        if not route:
            route = [(target, destination)]
    receipts, predecessor, status, reason = [], node, 'reached', 'route_completed'
    for vp, goal in route:
        receipt = move_checked(sim, goal, config)
        receipt['route_node_id'] = vp
        receipts.append(receipt)
        if receipt['status'] != 'reached':
            status, reason = receipt['status'], receipt['reason']
            break
        if vp is not None:
            predecessor = vp
    declared = False
    if status == 'reached':
        if action == 'move':
            graph.delete_ghost(target)
        else:
            declared = bool(sim.stop_stage())
            if not declared:
                status, reason = 'partial', 'stop_not_executed_budget_or_environment_done'
    return {'action': action, 'target_node_id': target, 'target_position_snapshot': destination.tolist(),
            'position_before': before.tolist(), 'position_after': point(sim.position()).tolist(),
            'target_residual_m': float(np.linalg.norm(point(sim.position()) - destination)),
            'low_level_steps': sim.steps - old_steps, 'traveled_distance_m': sim.distance - old_distance,
            'subtask_stop_declared': declared, 'graph_predecessor': predecessor,
            'execution_status': status, 'execution_reason': reason, 'legs': receipts,
            'interpretation': 'Physical execution only; reached does not imply task success.'}


class FailedMoves:
    """Suppress retries by destination AND approach, independent of regenerated IDs."""
    def __init__(self):
        self.records = []

    def record(self, receipt, step):
        if receipt['action'] != 'move' or receipt['execution_status'] == 'reached':
            return
        destination = np.array(receipt['target_position_snapshot'])
        # Position after failure is the location from which an immediate retry would start.
        origin = np.array(receipt['position_after'])
        found = next((r for r in self.records if np.linalg.norm(r['destination'] - destination) < .5
                      and np.linalg.norm(r['origin'] - origin) < .75), None)
        if found is None:
            found = {'destination': destination, 'origin': origin, 'attempts': 0}
            self.records.append(found)
        found.update(attempts=found['attempts'] + 1, last_step=step)

    def suppressed(self, graph, position, step):
        return [key for key, dest in graph.ghost_aug_pos.items() if any(
            np.linalg.norm(r['destination'] - dest) < .5 and np.linalg.norm(r['origin'] - position) < .75
            and (r['attempts'] >= 2 or step - r['last_step'] <= 3) for r in self.records)]
