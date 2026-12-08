# English training-GT experience

This release contains the latest direct-GT extraction and retrieval implementation.
It does not use offline policy rollouts to manufacture experience. GPT reads 10,819
R2R train instructions and 19,996 English RxR guide train instructions, together with
recorded reference geometry and compressed GT actions. No validation/test GT is
used for extraction. Action runs and motion positions are not aligned one-to-one.

The frozen library has **54,271 rules from 30,815 instructions**. It contains expert
priors, not observed execution failures or verified recovery strategies. Deduplication
is exact text deduplication; semantic redundancy can remain. Original data licenses
still apply to derived artifacts and provenance quotes.

## Environments and credentials

Run commands from the repository root. Keep navigation in `rsi` (Python 3.7.12),
and extraction/coordinating in Python 3.9. The builder uses Python 3.8+ Path APIs.
SQLite must support FTS5. No simulator or GPU is needed for extraction.

```bash
conda env create -f configs/environment-gt-build.yml
cp api.example.txt api.txt
# Edit api.txt locally with your own API key and /v1 base_url.
export GT_BUILD_PYTHON="$(conda run -n gt_build python -c 'import sys; print(sys.executable)')"
export RSI_PYTHON="$(conda run -n rsi python -c 'import sys; print(sys.executable)')"
export GT_EXPERIENCE_ROOT="$PWD/data/logs/gt_english_v1_20261206"
```

HTTP_PROXY/HTTPS_PROXY/NO_PROXY are inherited; no gateway or proxy is hard-coded.
The requested and returned model must be `gpt-6.2-sol`, the configured gateway's
model identifier. Extraction requests and navigation requests are logged separately.

## Use the existing library (no re-extraction)

Unzip the separately supplied full library archive into
`$GT_EXPERIENCE_ROOT/library/`. This directory must directly contain:

```text
manifest.json
experiences.jsonl      # 32.45 MiB
experience.sqlite      # 107.30 MiB, read-only FTS5 retrieval index
```

The library is deliberately not included in this code repository. The JSONL-only
archive is sufficient for reading rules, but navigation needs the SQLite file too.
`configs/gt_english_library_manifest.json` records the expected content hashes and
source coverage. `Library()` verifies the frozen/train/English metadata and SQLite
hash; it rejects an incomplete or modified library.

```bash
conda run -n gt_build python -c "from gt_experience.retrieval import Library; print(Library().search('Walk past the sofa and turn left at the stairs.'))"
```

Retrieval is local FTS5/BM25 using the current instruction, once per episode. Up to
three rules from distinct training routes are selected, with a 4,200-character rule
budget plus guidance text. The selected rules are included again in each API request;
they still consume input tokens, but the entire library is never sent. Source quotes,
training coordinates and provenance routes are excluded from the online rule payload.
The current instruction and actual observation/movement evidence take precedence.

## Build a new library (calls the API)

Only use this command when intentionally re-extracting. Required local data:

```text
data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/train/{train.json.gz,train_gt.json.gz}
data/datasets/RxR_VLNCE_v0_enc_xlmr/train/{train_guide.json.gz,train_guide_gt.json.gz}
```

```bash
"$GT_BUILD_PYTHON" -m gt_experience.build --concurrency 4
```

Eight instructions per extraction job, exact quote/source validation, resumable job
records, full-coverage gating and immutable library hashes are retained. Successful
jobs are reused. Quota/model/schema failures pause; transient transport errors retry.

## Frozen R2R failure-set evaluation (calls the API)

`configs/subsets/r2r_v0_failures_577.json` contains the same 577 failures from the
completed 1,839-episode V0 evaluation. Its companion baseline file contains numeric
metrics for paired reporting. These are recovery scores on selected V0 failures,
not whole-Val-unseen success rates. V0 is not rerun.

```bash
# Run only when intentionally starting/resuming evaluation.
"$GT_BUILD_PYTHON" -m gt_experience.launch
```

The launcher builds the library first ONLY if it is missing, then evaluates the fixed
577 episodes in batches of 20. Set RSI_PYTHON correctly before launching. At least
10,000 MiB free GPU memory is required. Selection uses maximum free VRAM, per-GPU
locks, and excludes the configured live HM3D run. Set BENCHMARK_DATA_ROOT and
HM3D_RUN_ROOT when using a different benchmark directory. These cooperative locks
do not reserve memory from other applications; coordinate concurrent launches.

Set GT_FAILURE_SUBSET / GT_FAILURE_BASELINE to alternate paths only for equivalent
frozen 577-case inputs; the campaign deliberately checks the 577-case protocol.
A new source/library/configuration needs a fresh GT_EXPERIENCE_ROOT evaluation
folder. Do not copy an old evaluation manifest into the portable release and resume
it: release path changes alter source hashes. Use the original deployment for exact
continuation of its already-started run.

Create `$GT_EXPERIENCE_ROOT/PAUSE` or `evaluation/PAUSE` to pause at a safe boundary.
Resume is explicit: inspect the run, remove the applicable marker, then relaunch.
Completed results, including unsuccessful episodes, are retained. Interrupted cases
are not formal results. Missing provider usage is counted as unknown, not zero.

At export on 2026-12-08 the server's R2R re-evaluation was **paused by the user after
3 completed episodes**. Exporting this repository does not launch or resume it.

## Offline checks

```bash
conda run -n gt_build python -m unittest discover -s gt_experience/tests -v
```

Checks cover source provenance, quote validation, retry feedback, incomplete/changed
libraries, retrieval diversity, retained failures, duplicates and unknown usage.
`v0_full/` supplies the durable worker used by GT evaluation. Its historical full-run
prepare/coordinator commands expect private historical run artifacts and are retained
for provenance; they are not a fresh-install quickstart. Use the main README's V0
runner commands for new standalone V0 evaluations.
