# R2R / RxR: shared movement validation and on-demand experience

The new `vln_harness` entrypoint shares ObjectNav's `benchmarks/movement.py`,
`experience.py`, `decision.py`, `graph.py`, and `harness_config.py` implementations.
The original nine-file `gpt_vln/` V0 package, previous GT workers and frozen results
are unchanged. This installation does not launch an experiment or resume the
paused R2R failure-set evaluation.

## Independent switches

Both ObjectNav and VLN accept `--movement-validation on|off` and
`--experience-mode off|legacy|on_demand`. CLI choices override the JSON config.
Without config/CLI overrides both features default off. The supplied feature
launchers use `configs/harness_features.json`, which enables both. Four explicit
ablation configs are under `configs/harness_ablation/`:

| Configuration | Movement validation | Training experience |
|---|---|---|
| `off.json` | off | off |
| `movement_only.json` | on | off |
| `experience_only.json` | off | on demand |
| `both.json` | on | on demand |

The shared on-demand tool has separate `training_prior` and `episode_memory`
scopes, up to two recall calls per decision, up to three records per query, and a
4,200-character record budget. It does not inject rules when no recall is made,
or carry returned rules into the next decision automatically. The existing
recent execution feedback remains in normal snapshots. `off` disables the recall
tool; `legacy` retains instruction-based top-3 injection each request. The full
training library is never inserted into a prompt. Extra recall API calls count
in usage and elapsed time; cache hits do not imply free API tokens.

## Native task differences are retained

| Setting | R2R | RxR |
|---|---|---|
| Config | `run_r2r/iter_train.yaml` | `run_rxr/iter_train.yaml` |
| Checkpoint | `release_r2r_grpo/store/ckpt.iter270.pth` | `release_rxr_grpo/store/ckpt.iter1320.pth` |
| Native turn | 15 degrees | 30 degrees |
| RGB/depth horizontal FOV | 90 degrees | 63 degrees |
| Instruction encoding type | R2R (1) | RxR (2) |
| Role / languages | native R2R | guide; native `*` unless explicitly filtered |
| Endpoint success and nDTW scale | existing <=3 m / 3 m | same retained scorer |

The native panorama, waypoint predictor, graph embeddings, high-level budget,
agent geometry and sliding settings remain task-specific. The movement adapter
reads actual simulator actuation amounts; it does not substitute ObjectNav's
30-degree turns for R2R's 15-degree turns. RxR uses its 63-degree waypoint model.
The existing ETP configs set 5,000 maximum environment steps; checked execution
also enforces that value against its recorded primitives. We do not replace this
with ObjectNav's 500-step budget. Original high-level caps (15 / 25) still apply.
These settings are NOT a reproduction of HarnessVLN's full evaluation protocol.

When enabled, the same measured-movement algorithm checks 3D waypoint arrival
(default 0.35 m, configurable) and three consecutive forward steps with <0.03 m
actual displacement. It aborts a failed route, preserves its unvisited frontier,
uses the last confirmed graph node as predecessor, reuses stationary nodes and
suppresses immediate retries from the same approach. STOP at a historical node is
issued only after reaching it. The arrival tolerance is an initial shared setting,
not a calibrated improvement claim or a change to the 3-m task scoring threshold.

Checked execution replaces native blind continuation/tryout recovery with the
shared bounded primitive executor and returns control to GPT after failure. In
particular, RxR's old random tryout maneuver is not executed in checked mode.
Turning the movement switch off uses the original `LoggedR1Env` controller and
its tryout setting. Transport/schema failures in this new runner pause execution;
they are not converted into scored STOPs. Exact historical reproduction continues
to use the original V0 entrypoint and frozen sources.

## Commands

From the code checkout, using the installed server assets:

```bash
export TOPOCOMPASS_PROJECT_ROOT=/home/pjk/ETP-R1
export VLN_PYTHON=/home/pjk/miniforge3/envs/rsi/bin/python

# Read-only resource/config preflight, no GPU rollout or API request.
bash scripts/run_vln_features.sh --benchmark r2r \
  --output /tmp/r2r_features_check --check-only

# New experiment: enable both; --subset is optional.
bash scripts/run_vln_features.sh --benchmark r2r --gpu 4 \
  --output /data/pjk/benchmarks/runs/r2r_features_NEW \
  --movement-validation on --experience-mode on_demand

# Same mechanisms on RxR; en-US aligns the language selection with HarnessVLN.
bash scripts/run_vln_features.sh --benchmark rxr --languages en-US --gpu 4 \
  --output /data/pjk/benchmarks/runs/rxr_features_NEW \
  --movement-validation on --experience-mode on_demand
```

A subset file may be a JSON list of episode-ID strings or
`{"episodes":[{"episode_id":"7"}]}`. Every ID is checked against the selected
benchmark and language; duplicates/missing IDs fail before GPU/API work. Omitting
`--subset` selects all matching tasks. Current native val-unseen counts are R2R
1,839; RxR guide all languages 11,006, en-US 1,223, en-IN 2,446. Use
`--languages en-US en-IN` for 3,669 English-guide instructions. English training
priors are available in all modes; the prompt asks for English retrieval queries
when following non-English instructions. Cross-language retrieval effectiveness
has not been evaluated.

Completed episode results are skipped on restart with the same protocol. Changed
settings, source, subset, language, scoring references or checkpoint hashes are
rejected. Partial episodes require manual inspection/archive before retry; no
simulator-state mid-episode resume is claimed. Keep archived usage under
`incomplete_attempts/` for aggregate token accounting. A `PAUSE` file in the new
run root prevents starting the next episode. The new runner does not launch a
scheduler or reuse an old result root. Select an available GPU before an actual
run; the VLN launcher does not automatically search/wait for a free GPU.

Results include existing navigation metrics, per-episode tokens and elapsed time,
query counts, movement status counts, action receipts and isolated execution
memory. `summary.json` counts accepted episodes and includes usage from unfinished
and archived attempts. Resource preflight validates all selected scene assets and
scoring reference paths without feeding scoring data to the planner.

## HarnessVLN Rand100 reference

HarnessVLN publishes the exact 100-ID list at
[`vlnce_r2r_rand100.json`](https://github.com/AgibotGeneral/harnessvln/blob/499404551d54688d8187385566a5a55a75471248/data/datasets/stratified_samples/vlnce_r2r_rand100.json).
Its [paper, Appendix 1.1](https://arxiv.org/html/2609.15195v3#A1.SS1)
identifies Rand100 as the R2R component-ablation subset. The repository's
[builder](https://github.com/AgibotGeneral/harnessvln/blob/499404551d54688d8187385566a5a55a75471248/tools/build_r2r_rand100.py)
requires Open-Nav's episode file to preserve its different start headings.

Our downloaded ID list exactly matches Open-Nav's published 100 episodes. All
100 IDs occur in our native R2R split, and all 100 start rotations differ from our
native file (quaternion sign equivalence accounted for). **Filtering existing V0
results by these IDs does not reproduce Rand100.** This integration leaves native
start poses unchanged. The exported IDs and provenance are a reference, not a
claim that the existing runner now evaluates the Open-Nav start-pose protocol.
The raw checked file contains 10 distinct scene paths, while the paper reports
11; retain exact released IDs rather than modifying them to match that description.

## Verification

No paid API evaluation or GPU rollout was started for this change. CPU regressions
cover native primitive amounts, STOP/budget behavior, route abortion, graph updates
through the actual VLN rollout method, all four switch combinations, language/ID
selection, prompt task identity, and accounting for archived attempts. Existing
ObjectNav movement/memory and GT-library regressions remain applicable. Gateway
acceptance of the expanded schema and navigation efficacy still need a pilot.

Deployed server version: `/data/pjk/benchmarks/harness_features_vln_20261208`.
`run_vln_server.sh` supplies the existing project/rsi environment paths and accepts
all VLN CLI flags; `run_objectnav_server.sh` launches the shared ObjectNav code.
Both require an explicit invocation. The preceding ObjectNav-only deployment
remains intact. See [vln_harness_validation.json](vln_harness_validation.json) for
30 passing checks and complete R2R/RxR asset preflight counts. GPU allocation may
change between resumes; the task/controller configuration must remain identical.
