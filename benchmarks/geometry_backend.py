"""Frozen ETP waypoint inference in an isolated legacy environment; JSON/NPZ IPC."""
import os,sys,json,contextlib,time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(os.environ.get('TOPOCOMPASS_PROJECT_ROOT',str(Path(__file__).resolve().parents[1]))).resolve();os.chdir(str(ROOT));sys.path.insert(0,str(ROOT))
with contextlib.redirect_stdout(sys.stderr):
 import gpt_vln.runner  # preserve the proven native-library import order
 import numpy as np,torch,clip
 from gym import spaces
 from vlnce_baselines.models.R1Policy import ETP
 from vlnce_baselines.models.encoders.resnet_encoders import VlnResnetDepthEncoder,CLIPEncoder
 from vlnce_baselines.waypoint_pred.TRM_net import BinaryDistPredictor_TRM
 from vlnce_baselines.models.utils import angle_feature_torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(100)
 device=torch.device('cuda:0');torch.cuda.set_device(device)
 net=ETP.__new__(ETP);torch.nn.Module.__init__(net);net.device=device
 space=spaces.Dict({'depth':spaces.Box(low=0,high=1,shape=(256,256,1),dtype=np.float32)})
 net.depth_encoder=VlnResnetDepthEncoder(space,output_size=256,checkpoint='NONE',backbone='resnet50',spatial_output=False)
 clip.load=lambda name,device:(clip.model.build_model(torch.load(str(ROOT/'work/gpt_vln/clip_checkpoint.pt'),map_location='cpu')).to(device).float(),None)
 net.rgb_encoder=CLIPEncoder(device)
 state=torch.load(str(ROOT/'data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth'),map_location='cpu')['state_dict']
 normalized={k.replace('net.module.','net.',1):v for k,v in state.items()}
 for field in ['depth_encoder','rgb_encoder']:
  prefix='net.'+field+'.';weights={k[len(prefix):]:v for k,v in normalized.items() if k.startswith(prefix)}
  getattr(net,field).load_state_dict(weights,strict=True)
 del state,normalized,weights
 net.space_pool_rgb=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1,1)),torch.nn.Flatten(start_dim=2))
 net.space_pool_depth=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d((1,1)),torch.nn.Flatten(start_dim=2))
 net.pano_img_idxes=np.arange(12,dtype=np.int64);net.pano_angle_fts=angle_feature_torch(torch.from_numpy((1-net.pano_img_idxes/12)*2*np.pi))
 pred=BinaryDistPredictor_TRM(device=device);pred.load_state_dict(torch.load(str(ROOT/'data/wp_pred/check_cwp_bestdist_hfov90'),map_location='cpu')['predictor']['state_dict']);pred.to(device).eval();net.to(device).eval()
print('READY',flush=True)
for line in sys.stdin:
 try:
  req=json.loads(line)
  if req.get('quit'):break
  data=np.load(req['input'],allow_pickle=False);obs={}
  for i in range(12):
   suffix='' if i==0 else '_'+str(30*i)
   obs['rgb'+suffix]=torch.from_numpy(data['rgb'][i].copy()).unsqueeze(0).to(device)
   obs['depth'+suffix]=torch.from_numpy(data['depth'][i].copy()).unsqueeze(0).to(device)
  started=time.monotonic()
  with torch.no_grad():out=net(mode='waypoint',waypoint_predictor=pred,observations=obs,in_train=False)
  result={'angles':out['cand_angles'][0],'distances':out['cand_distances'][0],'view_indices':out['cand_img_idxes'][0].tolist(),'elapsed_seconds':time.monotonic()-started}
  # Feature vectors are not consumed by GPT. Preserve geometry and matching exactly.
  print('RESULT '+json.dumps(result),flush=True)
 except Exception as ex:
  import traceback;traceback.print_exc(file=sys.stderr);print('ERROR '+type(ex).__name__+': '+str(ex),flush=True)
