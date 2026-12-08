"""Frozen process-level evaluation settings and resume compatibility checks."""
import os,json
from pathlib import Path
CONFIG_PATH=Path(os.environ.get('BENCHMARK_EVALUATION_CONFIG',str(Path(__file__).with_name('evaluation_config.json'))))
CONFIG=json.loads(CONFIG_PATH.read_text());CONFIG_REVISION=CONFIG['revision']
def success_distance(benchmark):
 spec=CONFIG['benchmarks'][benchmark]
 if spec.get('read_only_reference'):raise ValueError('R2R is evaluated by its original runner')
 if spec['comparison']!='<':raise ValueError('Object navigation requires strict threshold comparison')
 value=float(spec['success_distance_m'])
 if value<=0:raise ValueError('Success distance must be positive')
 return value
def validate_existing_results(root,benchmark):
 expected=success_distance(benchmark)
 for p in sorted(list(Path(root).glob('episodes/*/result.json'))+list(Path(root).glob('episodes/*/simulator_config.json'))):
  r=json.loads(p.read_text());record=r['metrics'] if p.name=='result.json' else r;actual=float(record.get('success_distance_m',.25 if benchmark=='ovon' else 1.))
  if actual!=expected:
   raise RuntimeError('Existing %s results use %g m, requested %g m. Use a fresh BENCHMARK_RUN_ROOT or the frozen historical BENCHMARK_EVALUATION_CONFIG.'%(benchmark,actual,expected))
