"""Rebuild the published fixed subset from local official data; no network/API/GPU."""
import argparse, copy, gzip, hashlib, json
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['ovon', 'hm3d_v2'], required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((PROJECT / 'configs/subsets' / (args.benchmark + '_unseen20_ids.json')).read_text())
    output = args.run_root.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit('Use an empty run directory; existing results/configuration must not be overwritten.')
    cases = []
    for item in manifest['cases']:
        source = args.data_root.resolve() / item['source']
        if hashlib.sha256(source.read_bytes()).hexdigest() != item['source_sha256']:
            raise ValueError('Official source hash mismatch: ' + str(source))
        with gzip.open(str(source), 'rt') as handle:
            data = json.load(handle)
        episode = copy.deepcopy(data['episodes'][item['source_episode_index']])
        episode['episode_id'] = item['episode_id']
        episode['scene_id'] = item['scene_id']
        goals = [goal for key in item['goal_keys'] for goal in data['goals_by_category'][key]]
        if digest(episode) != item['episode_sha256'] or digest(goals) != item['goals_sha256']:
            raise ValueError('Reconstructed episode/goals differ: ' + item['case_id'])
        cases.append(dict(case_id=item['case_id'], episode=episode, goals=goals,
                          source=str(source), source_sha256=item['source_sha256'],
                          identity=item))
    assert len(cases) == 20 and len({c['case_id'] for c in cases}) == 20
    output.mkdir(parents=True, exist_ok=True)
    subset = {key: value for key, value in manifest.items() if key != 'cases'}
    subset['cases'] = cases
    (output / (args.benchmark + '_subset.json')).write_text(json.dumps(subset, indent=2))
    (output / 'evaluation_config.json').write_bytes((PROJECT / 'benchmarks/evaluation_config.json').read_bytes())
    if args.benchmark == 'hm3d_v2':
        protocol = json.loads((PROJECT / 'configs/hm3d_v2_historical_protocol.json').read_text())
        protocol['historical_source_hashes'] = protocol['source_hashes']
        protocol['source_hashes'] = {str(p.relative_to(PROJECT/'benchmarks')): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in (PROJECT/'benchmarks').rglob('*.py')}
        protocol['shared_gpu_lock'] = str(args.data_root.resolve()/'runs/navigation.lock')
        protocol['release_note'] = 'Portable release; task poses/goals verified against historical subset hashes.'
        (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print('Verified and rebuilt', len(cases), args.benchmark, 'cases at', output)

if __name__ == '__main__':
    main()
