"""Opt-in feature configuration; prevent mixed-protocol resume before GPU/API work."""
import json
import math
from pathlib import Path
from common import PROJECT, sha, write
from evaluation import CONFIG as EVALUATION_CONFIG

DEFAULTS = {'movement_validation': False, 'experience_mode': 'off', 'library_root': None,
            'arrival_tolerance_m': .35, 'minimum_progress_m': .03, 'stall_steps': 3}


def load_config(path=None, movement_validation=None, experience_mode=None):
    supplied = json.loads(Path(path).read_text()) if path else {}
    if not isinstance(supplied, dict) or set(supplied) - set(DEFAULTS):
        raise ValueError('Unknown harness configuration keys')
    config = dict(DEFAULTS, **supplied)
    if movement_validation is not None:config['movement_validation']=movement_validation
    if experience_mode is not None:config['experience_mode']=experience_mode
    if type(config['movement_validation']) is not bool or config['experience_mode'] not in ('off', 'legacy', 'on_demand'):
        raise ValueError('Invalid feature mode')
    for key in ('arrival_tolerance_m', 'minimum_progress_m'):
        if type(config[key]) not in (float, int) or not math.isfinite(config[key]) or not 0 < config[key] <= 1:
            raise ValueError('Invalid movement threshold: ' + key)
    if type(config['stall_steps']) is not int or not 1 <= config['stall_steps'] <= 20:
        raise ValueError('Invalid stall_steps')
    if config['experience_mode'] != 'off':
        config['library_root'] = str(Path(config['library_root'] or PROJECT / 'data/logs/gt_english_v1_20261206/library').resolve())
    return config


def freeze_protocol(root, benchmark, config, subset_path, extra=None):
    source = Path(__file__).resolve().parent
    sources = {str(path.relative_to(source)): sha(path) for path in sorted(source.rglob('*.py'))}
    sources['project/gpt_vln/planner.py'] = sha(PROJECT / 'gpt_vln/planner.py')
    library = None
    if config['experience_mode'] != 'off':
        folder = Path(config['library_root'])
        manifest = json.loads((folder / 'manifest.json').read_text())
        digest = sha(folder / 'experience.sqlite')
        if (manifest.get('status'), manifest.get('source_split'), manifest.get('language'), manifest.get('episodes')) != ('frozen', 'train', 'English', 30815):
            raise ValueError('Experience requires the frozen English training corpus')
        if digest != manifest['sqlite_sha256']:
            raise ValueError('Experience database hash mismatch')
        library = {'manifest_sha256': sha(folder / 'manifest.json'), 'sqlite_sha256': digest}
        for name in ('common.py', 'retrieval.py'):
            sources['project/gt_experience/' + name] = sha(PROJECT / 'gt_experience' / name)
    protocol = {'revision': 'measured-motion-scoped-memory-v1', 'benchmark': benchmark,
                'config': config, 'subset_sha256': sha(subset_path), 'sources': sources,
                'evaluation': EVALUATION_CONFIG, 'library': library}
    if extra is not None:
        protocol['task_protocol'] = extra
    path = Path(root) / 'harness_protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError('Harness protocol changed; choose a fresh BENCHMARK_RUN_ROOT')
    else:
        if any(Path(root).glob('episodes/*/*')) or (Path(root) / 'summary.json').exists():
            raise ValueError('Historical run has no matching harness manifest; use a fresh BENCHMARK_RUN_ROOT')
        write(path, protocol)
    return protocol
