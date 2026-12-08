"""Dataset selection, provenance and summaries; no simulator or API initialization."""
import gzip
import json
from pathlib import Path
from common import PROJECT, sha, write


def build_config(args, output):
    from vlnce_baselines.config.default import get_config
    config = get_config('run_%s/iter_train.yaml' % args.benchmark)
    config.defrost()
    config.SIMULATOR_GPU_IDS=[args.gpu]; config.TORCH_GPU_IDS=[args.gpu]; config.TORCH_GPU_ID=args.gpu
    config.GPU_NUMBERS=1; config.NUM_ENVIRONMENTS=1; config.local_rank=0
    config.EVAL.SPLIT='val_unseen'; config.TASK_CONFIG.DATASET.SPLIT='val_unseen'
    config.EVAL.EPISODE_ID=[]; config.EVAL.EPISODE_COUNT=-1
    config.EVAL.fast_eval=False
    if args.languages is not None:
        if args.benchmark!='rxr':raise ValueError('--languages applies to RxR only')
        config.EVAL.LANGUAGES=args.languages
    config.TASK_CONFIG.DATASET.ROLES=['guide']
    config.TASK_CONFIG.DATASET.LANGUAGES=config.EVAL.LANGUAGES
    config.ENV_NAME='ValidatedVLNEnv' if args.features['movement_validation'] else 'LoggedR1Env'
    config.HARNESS_OPTIONS=json.dumps(args.features,sort_keys=True)
    config.IL.back_algo='control'
    config.MODEL.pretrained_path='pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt'
    checkpoint='data/logs/checkpoints/release_%s_grpo/store/ckpt.iter%s.pth' % (args.benchmark, '270' if args.benchmark=='r2r' else '1320')
    config.EVAL.CKPT_PATH_DIR=checkpoint
    if args.benchmark=='rxr':
        config.IL.RECOLLECT_TRAINER.gt_file=config.TASK_CONFIG.TASK.NDTW.GT_PATH
    config.RESULTS_DIR=str(output);config.TENSORBOARD_DIR=str(output/'tensorboard')
    config.CHECKPOINT_FOLDER=str(output/'checkpoints')
    config.freeze()
    return config,checkpoint


def config_signature(config):
    """GPU placement can change on resume; task/controller settings cannot."""
    frozen=config.clone();frozen.defrost()
    frozen.SIMULATOR_GPU_IDS=[0];frozen.TORCH_GPU_IDS=[0];frozen.TORCH_GPU_ID=0
    frozen.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID=0
    frozen.freeze()
    return frozen.dump()


def select_episodes(config, benchmark, languages=None):
    dataset=config.TASK_CONFIG.DATASET
    path=Path(dataset.DATA_PATH.format(split='val_unseen',role='guide',suffix=getattr(dataset,'SUFFIX','')))
    with gzip.open(str(path),'rt') as handle:data=json.load(handle)
    allowed=set(config.EVAL.LANGUAGES if languages is None else languages)
    episodes={}
    for episode in data['episodes']:
        language=episode.get('instruction',{}).get('language')
        if benchmark=='rxr' and '*' not in allowed and language not in allowed:continue
        key=str(episode['episode_id'])
        if key in episodes:raise ValueError('Duplicate episode ID in source dataset')
        episodes[key]=episode
    if not episodes:raise ValueError('No episodes match the requested benchmark/languages')
    return episodes,{'dataset_path':str(path),'dataset_sha256':sha(path),'split':'val_unseen',
                     'role':'guide' if benchmark=='rxr' else None,
                     'languages':sorted(allowed) if benchmark=='rxr' else None,
                     'available_episodes':len(episodes),'start_poses':'native dataset unchanged'}


def validate_subset(path, episodes):
    if path is None:return sorted(episodes,key=lambda key:int(key) if key.isdigit() else key)
    data=json.loads(Path(path).read_text())
    if isinstance(data,dict):data=data['episodes']
    if not isinstance(data,list):raise ValueError('Subset must be a list or an episodes object')
    ids=[str(value['episode_id']) if isinstance(value,dict) else str(value) for value in data]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Subset must be nonempty with unique IDs')
    if set(ids)-set(episodes):raise ValueError('Episode IDs absent from selected dataset/language: '+repr(sorted(set(ids)-set(episodes))[:10]))
    return ids


def artifact_hashes(config, checkpoint):
    task=config.TASK_CONFIG
    gt=Path(task.TASK.NDTW.GT_PATH.format(split='val_unseen',role='guide'))
    paths=[Path('vlnce_baselines/common/environments.py'),Path('vlnce_baselines/common/base_il_trainer.py'),
           Path('vlnce_baselines/ss_trainer_ETP_R1.py'),Path('habitat_extensions/measures.py'),
           Path(checkpoint),Path(config.MODEL.pretrained_path),gt,
           Path('data/wp_pred/check_cwp_bestdist_hfov63' if config.MODEL.task_type=='rxr' else 'data/wp_pred/check_cwp_bestdist_hfov90')]
    for name in ('run_'+config.MODEL.task_type+'/iter_train.yaml',config.BASE_TASK_CONFIG_PATH):paths.append(Path(name))
    return {str(path):sha(path) for path in paths}


def validate_task_assets(config, episodes, ids):
    gt_path=Path(config.TASK_CONFIG.TASK.NDTW.GT_PATH.format(split='val_unseen',role='guide'))
    with gzip.open(str(gt_path),'rt') as handle:gt=json.load(handle)
    if any(key not in gt or not gt[key].get('locations') for key in ids):
        raise ValueError('Missing scoring reference paths for selected episodes')
    scene_root=Path(config.TASK_CONFIG.DATASET.SCENES_DIR)
    scenes={episodes[key]['scene_id'] for key in ids}
    for scene in scenes:
        path=Path(scene)
        if not path.is_file():path=scene_root/scene
        if not path.is_file():raise ValueError('Missing scene asset: '+str(path))
    return {'episodes':len(ids),'scenes':len(scenes),'GT_reference_paths':'present','scene_assets':'present'}


def aggregate_results(output, ids):
    records=[json.loads(path.read_text()) for path in sorted(output.glob('episodes/*/result.json'))]
    if any(str(record['episode_id']) not in ids for record in records):raise ValueError('Unexpected result ID')
    metrics={key:sum(record['metrics'][key] for record in records)/len(records)
             for key in records[0]['metrics']} if records else {}
    usage={}; experience={}
    # Also include archived partial attempts; do not double-count result.json usage.
    paths=list(output.glob('episodes/*/usage.json'))+list(output.glob('incomplete_attempts/**/usage.json'))
    for path in paths:
        for key,value in json.loads(path.read_text()).items():usage[key]=usage.get(key,0)+value
    for record in records:
        for key,value in record.get('experience_usage',{}).items():experience[key]=experience.get(key,0)+value
    result={'completed':len(records),'expected':len(ids),'complete':len(records)==len(ids),'metrics':metrics,
            'actual_usage':usage,'experience_usage':experience,
            'accepted_episode_wall_seconds':sum(record['episode_wall_seconds'] for record in records),
            'movement_validation_counts':{state:sum(record.get('movement_validation_counts',{}).get(state,0) for record in records) for state in ['reached','blocked','partial']}}
    write(output/'summary.json',result)
    return result
