# HM3D-v2 and HM3D-OVON

`benchmarks/` is the latest shared ObjectNav harness, copied from the frozen
HM3D-v2 20-case run on 2026-12-08. It includes the graph predecessor correction,
ETP waypoint subprocess, physical GPU selection, request retries, token accounting,
completed-case skipping and separate scoring adapters. The copied shared code also
retains LHPR branches for provenance; LHPR is not launched by these commands.

HM3D-v2 and OVON now support opt-in measured movement and scoped experience
retrieval; see [HARNESS_FEATURES.md](HARNESS_FEATURES.md). Defaults remain no
movement guard and no experience. Select `legacy` or `on_demand` explicitly and
record the configuration when labeling new GT-augmented experiments. R2R/RxR
use the same optional tools via [their separate entrypoint](VLN_HARNESS_FEATURES.md).

| Setting | HM3D-v2 | HM3D-OVON |
|---|---|---|
| Task split | official val, unseen scenes | official val_unseen |
| Frozen pilot | 20 episodes, 15 scenes; seed 20261207 | 20 scenes, one episode per scene; seed 20261205 |
| Goal | requested object category | requested open-vocabulary object category, including child-category goals |
| Success | explicit STOP and goal-viewpoint geodesic distance < 1 m | same |
| Agent height / radius | 0.88 m / 0.10 m | 1.41 m / 0.17 m |
| Camera height | 0.88 m | 1.31 m |
| Primitive budget | 500 including STOP | 500 including STOP |

R2R-CE remains endpoint geodesic distance <= 3 m under its existing evaluator.
ObjectNav thresholds match the pinned HarnessVLN configs linked in
`benchmarks/evaluation_config.json`; this is not full protocol equivalence. Our
observations retain 12 RGB-D views, RGB224/depth256, 90-degree HFOV, 0.25 m movement
and 30-degree turns. Navigation uses at most 200 high-level decisions. Native goals,
semantic annotations and distances are scoring-only; they do not enter GPT prompts.
The default controller retains open-loop limitations; the optional movement guard
checks actual displacement and waypoint arrival. Historical OVON pilot results used
<0.25 m; never merge or relabel those as results from the current <1 m protocol.

## Independent environments

Start from the working `rsi` environment described in the main README. Linux x86_64
package locks for the tested native environments are under `configs/environments/`.

```bash
conda create -n ovon --file configs/environments/ovon_conda_explicit.txt
conda run -n ovon python -m pip install -r configs/environments/ovon-pip-extra.txt
conda create -n etp_backend --clone rsi
export ETP_BACKEND_PYTHON="$(conda run -n etp_backend python -c 'import sys; print(sys.executable)')"
```

HM3D-v2 and OVON use Python 3.7 / Habitat-Sim 0.2.3 headless. ETP inference stays in
its isolated legacy Python 3.7 / Habitat-Sim 0.1.7 backend. The full pip freeze files
are provenance records, not directly installable requirements: they contain conda
build-time file URLs. Use the conda lock plus the small pip-extra file above.
A clean-machine environment installation has not been re-run for this export.

Prepare the checkpoint's CLIP cache once before starting workers (no API/GPU needed):

```bash
conda run -n etp_backend python -c "from gpt_vln.runner import prepare_clip; prepare_clip('data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth')"
```

Set up local `api.txt` as described in the README. Proxies are inherited from the
shell; there is no embedded private gateway or forced localhost proxy.

## Data layout and exact pilot membership

Choose a directory containing your authorized HM3D scenes and official task files:

```bash
export BENCHMARK_DATA_ROOT=/absolute/path/to/benchmarks
```

```text
$BENCHMARK_DATA_ROOT/
  scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json
  scene_datasets/hm3d/val/<scene>/<hash>.basis.glb
  scene_datasets/hm3d/val/<scene>/<hash>.basis.navmesh
  scene_datasets/hm3d/val/<scene>/<hash>.semantic.glb
  scene_datasets/hm3d/val/<scene>/<hash>.semantic.txt
  hm3d_objectnav_v2/val/content/<hash>.json.gz
  hm3d_ovon/hm3d/val_unseen/content/<hash>.json.gz
```

HM3D-v2 tasks originate from the official Habitat ObjectNav-v2 archive:
https://dl.fbaipublicfiles.com/habitat/data/datasets/objectnav/hm3d/v2/objectnav_hm3d_v2.zip
OVON task preparation follows https://github.com/naokiyokoyama/ovon.
Scene download requires the provider's authorization. No scene files, task goal
payloads or credentials are bundled in this code release.

`configs/subsets/*_unseen20_ids.json` publishes exact source-file identities, episode
indices, episode IDs and SHA256 values. Rebuild from your original official files:

```bash
export BENCHMARK_RUN_ROOT="$BENCHMARK_DATA_ROOT/runs/hm3d_v2_unseen20"
python scripts/prepare_benchmark_subset.py --benchmark hm3d_v2 \
  --data-root "$BENCHMARK_DATA_ROOT" --run-root "$BENCHMARK_RUN_ROOT"
```

The helper requires an empty output directory, verifies all source hashes, then
checks the complete reconstructed episode and goal payload against the historical
pilot. It does not resample tasks or call the API. For HM3D-v2 it writes a new release
source-hash protocol, retaining the historical source hashes separately. Do not
resume an old source-frozen campaign using the modified portable release.

## Run HM3D-v2

```bash
# Render one case without GPT or the waypoint backend:
BENCHMARK_GPU=0 conda run -n ovon python benchmarks/run_benchmark.py --benchmark hm3d_v2 --smoke
# Full 20-case campaign; rendered preflight of all cases then GPT evaluation:
conda run -n ovon python benchmarks/campaign_hm3d.py
```

The campaign prefers physical GPU4 if >=10,000 MiB is available, otherwise chooses
the eligible GPU with the most free VRAM. It records the selected physical GPU.
For explicit GPU selection, use the direct worker instead of the campaign:

```bash
BENCHMARK_GPU=0 conda run -n ovon python benchmarks/run_benchmark.py --benchmark hm3d_v2
```

The direct worker renders each episode during evaluation but does not run the
campaign's separate all-20 preflight. It waits for >=8,000 MiB free before each case.

## Run OVON

Use a separate fresh run root, preserving the historical pilot's original scores:

```bash
export BENCHMARK_RUN_ROOT="$BENCHMARK_DATA_ROOT/runs/ovon_unseen20_1m"
python scripts/prepare_benchmark_subset.py --benchmark ovon \
  --data-root "$BENCHMARK_DATA_ROOT" --run-root "$BENCHMARK_RUN_ROOT"
BENCHMARK_GPU=0 conda run -n ovon python benchmarks/run_benchmark.py --benchmark ovon --smoke
# Calls the API:
BENCHMARK_GPU=0 conda run -n ovon python benchmarks/run_benchmark.py --benchmark ovon
```

The two ObjectNav workers share `$BENCHMARK_DATA_ROOT/runs/navigation.lock` and run
serially. GT R2R uses separate per-GPU locks and checks the live HM3D status under
HM3D_RUN_ROOT; set that variable to the HM3D run directory in the GT launch shell.
Resource checks do not provide an exclusive GPU reservation against other jobs.

## Output and resume

Each benchmark subdirectory contains `summary.json`, per-case `result.json`,
`usage.json`, raw API records without credentials, actions, real trajectories,
observations and scoring. Metrics include SR, OSR, SPL, navigation error, path length,
primitive steps and collision heuristic; input/output/cache/reasoning tokens, API
time, episode wall time and session wall time are retained separately. The pilot
aggregator intentionally expects 20 cases; this is not a general full-split runner.

Transient errors retry with the current simulator preserved. A worker restart skips
completed cases, including SR=0 cases. Operational errors pause rather than being
scored as navigation failures. Inspect an interrupted case and preserve its API
usage before explicitly resuming; do not erase prior attempts. Threshold mismatch
checks reject mixing historical and current results in the same run directory.

Offline graph regression (no API/GPU):

```bash
conda run -n ovon python benchmarks/tests/test_graph_predecessor.py
```
