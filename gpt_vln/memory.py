import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .backend import write_json
from vlnce_baselines.models.graph_utils import heading_from_quaternion, calculate_vp_rel_pos_fts


class Memory:
    def __init__(self, episode_dir):
        self.root = Path(episode_dir)
        self.records = {}
        self.history = []

    def observe(self, graph, node, step, observation, position, orientation, waypoints):
        directory = self.root / 'images' / ('step_%02d' % step)
        directory.mkdir(parents=True, exist_ok=True)
        views = []
        sheet = Image.new('RGB', (4*224,3*248),'white')
        draw = ImageDraw.Draw(sheet)
        for view in range(12):
            key = 'rgb' if view == 0 else 'rgb_' + str(view*30)
            image = Image.fromarray(np.asarray(observation[key],dtype=np.uint8)[:,:,:3])
            path = directory / ('v%d.jpg' % view)
            image.save(str(path), quality=90)
            bearing = (view*30+180)%360-180
            views.append({'view_id':'v%d'%view, 'path':str(path),
                          'relative_bearing_deg':bearing, 'capture_node':node,
                          'capture_step':step, 'capture_position':position,
                          'capture_heading_rad':heading_from_quaternion(orientation), 'horizontal_fov':90})
            x,y=(view%4)*224,(view//4)*248
            sheet.paste(image.resize((224,224)),(x,y+24))
            draw.text((x+4,y+5),'v%d: %+d deg CCW'%(view,bearing),fill='black')
        sheet_path = directory / 'panorama.jpg'
        sheet.save(str(sheet_path),quality=90)
        record = self.records.setdefault(node,{'node_id':node,'evidence':[]})
        record.update(kind='visited',position=np.asarray(position).tolist(),views=views,
                      panorama=str(sheet_path),active_for_move=False,created_step=step)
        assert len(graph.bindings) == len(waypoints['cand_angles'][0])
        for index,target in enumerate(graph.bindings):
            target_record=self.records.setdefault(target,{'node_id':target,'kind':'frontier',
                                                           'evidence':[],'created_step':step})
            view=int(waypoints['cand_img_idxes'][0][index])
            target_record['evidence'].append(dict(views[view],
                candidate_angle_rad=waypoints['cand_angles'][0][index],
                candidate_distance_m=waypoints['cand_distances'][0][index]))
        for key,value in self.records.items():
            value['active_for_move']=key in graph.ghost_pos
            if key in graph.ghost_mean_pos:
                value['position']=np.asarray(graph.ghost_mean_pos[key]).tolist()
        write_json(self.root/'memory.json',self.records)
        return str(sheet_path)

    def snapshot(self,graph,node,step,position,orientation,instruction,last_feedback):
        candidates=[]
        heading=heading_from_quaternion(orientation)
        for target,point in graph.ghost_aug_pos.items():
            angle,_,distance=calculate_vp_rel_pos_fts(position,point,heading)
            local_dist,front=graph.front_to_ghost_dist(target)
            candidates.append({'node_id':target,'source_node_ids':graph.ghost_fronts[target],
                'relative_bearing_deg':(math.degrees(angle)+180)%360-180,
                'euclidean_distance_m':distance,
                'execution_route_length_m':graph.shortest_dist[node][front]+local_dist,
                'evidence':[{'capture_node':e['capture_node'],'capture_step':e['capture_step'],
                             'view_id':e['view_id']} for e in self.records[target]['evidence']]})
        return {'instruction':instruction,'current_node_id':node,'decision_step':step,
            'graph_version':step+1,'current_position':position,'current_heading_rad':heading,
            'visited_nodes':[{'node_id':key,'position':value} for key,value in graph.node_pos.items()],
            'edges':[{'from':a,'to':b,'distance_m':v['weight']} for a,b,v in graph.graph_nx.edges(data=True)],
            'frontiers':candidates,'recent_execution':self.history[-4:], 'last_feedback':last_feedback,
            'legal_move_ids':list(graph.ghost_pos),'legal_stop_ids':list(graph.node_pos),
            'legal_inspect_ids':list(self.records)}

    def inspect(self,node):
        record=self.records[node]
        if record['kind']=='visited':
            paths=[record['panorama']]
        else:
            paths=list(dict.fromkeys(e['path'] for e in record['evidence']))[-4:]
        return record,paths
