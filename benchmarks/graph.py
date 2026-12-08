from vendor.graph_utils import GraphMap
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


class ValidatedGraphMap(BoundGraphMap):
    """Reuse measured revisits instead of adding duplicate nodes after failed moves."""
    def identify_node(self, cur_pos, cur_ori, cand_ang, cand_dis):
        import numpy as np
        node, candidates, positions = super().identify_node(cur_pos, cur_ori, cand_ang, cand_dis)
        matches = [(float(np.linalg.norm(pos - cur_pos)), key) for key, pos in self.node_pos.items()]
        if matches and min(matches)[0] <= .1:
            node = min(matches)[1]
        return node, candidates, positions

    def update_graph(self, prev_vp, step_id, cur_vp, *args, **kwargs):
        return super().update_graph(None if prev_vp == cur_vp else prev_vp, step_id, cur_vp, *args, **kwargs)
