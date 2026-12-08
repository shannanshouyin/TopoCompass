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
