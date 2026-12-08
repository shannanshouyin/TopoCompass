# Measured movement and scoped on-demand experience

Implemented for HM3D-v2 / OVON and the independent R2R / RxR entrypoint;
see [VLN_HARNESS_FEATURES.md](VLN_HARNESS_FEATURES.md) for native task details. This is an opt-in extension;
`gpt_vln/` (original R2R V0), existing results and their frozen source snapshots
are unchanged. Original R2R V0 does not change; `vln_harness` opts into the same tools. No experiment is launched
by installing this code. No new package dependency or training is required.

## Independent switches

`--movement-validation on|off` and `--experience-mode off|legacy|on_demand`
independently override the JSON settings in both task runners.
`--harness-config FILE` (or `BENCHMARK_HARNESS_CONFIG`) accepts:

```json
{
  "movement_validation": true,
  "experience_mode": "on_demand",
  "arrival_tolerance_m": 0.35,
  "minimum_progress_m": 0.03,
  "stall_steps": 3
}
```

Omitting the configuration uses movement validation **off**, experience **off**.
The supplied `configs/harness_features.json` enables both. `experience_mode` is
`off`, `legacy` or `on_demand`; movement validation can be enabled independently.
`legacy` retrieves top-3 rules once from the episode instruction and appends them
to each request, preserving the previous injection strategy. It is a compatibility
mode, not a claim of byte-identical reproduction of historical gateway requests.
Use the frozen source snapshots to reproduce those exact runs.

## Movement checks

The controller retains 30-degree turns and 0.25-m forward commands. It now checks
measured 3D positions after each primitive. It stops a leg when within **0.35 m of
the commanded waypoint**, or after **3 consecutive forward steps with <0.03 m
actual displacement**. Receipts distinguish `reached`, `blocked`, and `partial`
(including exhausted budget or a command ending outside tolerance). Nonfinite or
invalid pose telemetry raises an operational error instead of reporting arrival.
This is bounded checking, not a new route planner or semantic target detector.

A failed intermediate leg aborts the rest of that route. A frontier is removed
only after arrival. Returning to a historical STOP node must finish before STOP
is declared, with a primitive remaining for STOP. The next graph predecessor is
the last confirmed visited node. Measured revisits within 0.10 m reuse the existing
node, avoiding a chain of duplicate nodes during stationary collisions.

Failed move destinations are suppressed within 0.50 m of the failed destination
and 0.75 m of the failure pose for the next 3 decisions. After two failures from
that vicinity they remain suppressed while the robot stays there. Moving away
allows another approach. Matching uses geometry, so regenerated frontier IDs do
not evade the cooldown. This can reduce exploration options; it does not prove a
location globally unreachable. STOP at the current node remains available.

**Waypoint arrival is not task success.** Evaluation remains explicit STOP plus
geodesic distance **<1 m** to an official goal viewpoint for both ObjectNav tasks.
R2R's original **<=3 m** threshold is unchanged. The 0.35-m controller tolerance
is unrelated to the scoring threshold. We do not feed scoring goals/distances
into movement verification or memory.

## Two separate memory scopes

- `training_prior`: existing frozen English R2R/RxR TRAIN rules, read-only SQLite
  FTS/BM25 retrieval. Only id, condition, action, caveat and theme are returned.
  No training coordinates, source trajectories or evaluation GT are returned.
- `episode_memory`: actual measured execution receipts for this episode only.
  Keyword matching ranks receipts, with recency breaking ties. No cross-episode
  test memory is shared or written into the training library. A STOP declaration
  records execution, not success; task success is marked unknown. This is not a
  semantic scene-description memory or a learned experience summarizer.

In `on_demand`, GPT may emit:

```json
{"action":"recall","node_id":"","memory_request":{"scope":"episode_memory","query":"blocked g7","limit":3}}
```

A physical/inspection decision must use `memory_request: null`. Maximum 2 recall
calls per navigation decision, 1–3 records per call, query length 1–500 characters,
and up to 4,200 serialized record characters per response, plus a small wrapper.
The existing at-most-2 image inspections are separate. Repeated illegal actions
fail explicitly rather than looping indefinitely.

There is **no automatic training-rule injection** in this mode. Results are
appended to the current decision's conversation, then discarded when the next
navigation decision builds a new context. GPT can recall again if needed.
Repeated identical training queries use an episode-local cache; execution queries
invalidate their cache as new receipts arrive. Caching avoids repeated database
work, **not API tokens**. The original recent execution feedback and visual map
remain in the normal observation.

Retrieval still uses lexical relevance: it does not verify that a route-specific
rule applies to ObjectNav. The prompt requires condition checks against current
observations, but this is not a semantic correctness guarantee. No performance
improvement or token reduction is claimed without a controlled experiment.

## Run in a new directory

Prepare one benchmark per new run root with the existing subset script. Example
from the repository root, after installing the data/environments/library:

```bash
export BENCHMARK_DATA_ROOT=/data/pjk/benchmarks
export TOPOCOMPASS_PROJECT_ROOT=/home/pjk/ETP-R1
export ETP_BACKEND_PYTHON=/data/pjk/benchmarks/envs/etp_backend/bin/python
export OBJECTNAV_PYTHON=/data/pjk/benchmarks/envs/ovon/bin/python
python scripts/prepare_benchmark_subset.py --benchmark hm3d_v2 \
  --data-root "$BENCHMARK_DATA_ROOT" --run-root /data/pjk/benchmarks/runs/hm3d_features_NEW
bash scripts/run_objectnav_features.sh hm3d_v2 /data/pjk/benchmarks/runs/hm3d_features_NEW 4
```

Replace `hm3d_v2` with `ovon` and use another run root for OVON. Configure your
existing proxy environment as needed. Credentials are read only from the project
`api.txt`, never bundled. `TOPOCOMPASS_PROJECT_ROOT` also controls backend weight
and CLIP-cache paths. On another machine omit that override to use this checkout.
By default the library is at
`$TOPOCOMPASS_PROJECT_ROOT/data/logs/gt_english_v1_20261206/library`; an absolute
`library_root` in the JSON overrides it.

The runner retains the shared navigation lock, GPU-memory wait, API retries,
completed-case skipping, and manual inspection of operational failures. It freezes
feature settings, evaluation config, subset/source hashes and library identity in
`harness_protocol.json` before GPU/API work. Changed protocols or old result trees
without a matching manifest require a fresh root. It resumes completed episodes,
not mid-episode simulator state. A crashed partial episode must be inspected and
archived before retrying; its earlier token usage must remain accounted for.

## Evidence and verification

Each episode adds `movement_receipts.jsonl`, `episode_execution_memory.jsonl`,
`experience_queries.jsonl`, and `experience_usage.json` where applicable. Existing
API records retain all request tokens and latency, including recall-related calls.
`result.json` and `summary.json` add query/cache counts and movement-status counts.
Summary feature counters cover accepted episodes; `actual_usage` retains the
existing inclusion of archived incomplete attempts. Request context files include
recall counters so multiple lookups cannot overwrite each other's snapshots.

CPU tests (no API/GPU) cover arrival/stall/budget handling, invalid telemetry,
aborting historical-node routes and STOP, frontier preservation, measured-node
reuse, geometric retry suppression, scope isolation, GT exclusion, bounded
lookup loops, no automatic rule re-injection, manifest isolation, and the shared
runner executing a blocked move followed by STOP. Six existing experience tests
and the original graph-predecessor regression are retained. Actual gateway
acceptance of the extended schema and navigation performance require a pilot run.

Server installation for this session: `/data/pjk/benchmarks/harness_features_20261208`.
Its `run_server.sh BENCHMARK RUN_ROOT GPU` wrapper sets the existing local project,
data and Python paths. It still requires a prepared fresh subset directory and an
explicit invocation. Installation did not start any evaluation. Validation record:
[`harness_features_validation.json`](harness_features_validation.json).
