import argparse,gzip,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--dataset',default='data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz');p.add_argument('--output',required=True);a=p.parse_args()
data=Path(a.dataset).read_bytes();eps=json.loads(gzip.decompress(data))['episodes']
manifest={'split':'val_unseen','selection':'all, numeric ID order','dataset_sha256':hashlib.sha256(data).hexdigest(),'episodes':[{'episode_id':str(e['episode_id']),'scene_id':e['scene_id']} for e in sorted(eps,key=lambda e:int(e['episode_id']))]}
Path(a.output).write_text(json.dumps(manifest,indent=2));print(len(eps),'episodes')
