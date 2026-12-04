from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
paths=['data/scene_datasets/mp3d','data/wp_pred/check_cwp_bestdist_hfov90','data/ddppo-models/gibson-2plus-resnet50.pth','data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen.json.gz','data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/val_unseen/val_unseen_gt.json.gz','data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth','pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt']
missing=[]
for p in paths:
 ok=(root/p).exists();print('OK' if ok else 'MISSING',p)
 if not ok:missing.append(p)
if missing:sys.exit(1)
print('Core assets present. Also retain the upstream extra-files waypoint/depth encoder assets.')
