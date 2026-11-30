# Use mem-ros as an offline test harness

The original study did not use mem-ros. This package replays the same evaluation through [mem-ros at commit `5eb7a69`](https://github.com/DevilReaper09/mem-ros/tree/5eb7a69f53fd23eec78c3736755e5578be8617e8) as a new verification run. No ROS installation, GPU, Gazebo, robot, or training is needed for the frozen replay.

```text
Frozen / freshly generated clip
        |
        +--> pre-query RGB --> selector --> exactly K retained RGB samples
        |                                       |
        +--> separate query image and goal ------+--> mem-ros capture + flush
                                                        |
                                                    SDK recall
                                                        |
                                   NBT plugin reads sealed evidence IDs
                                                        |
                                       chosen cup or explicit abstention
                                                        |
                          scorer compares against held-out simulator label
```

The tested integration uses the public SDK's `Memory.capture`, `flush`, `Registry`, `client().recall` and `Snapshot.resolve` interfaces. It stores the actual retained 64×64 RGB bytes as bounded JSONL sensor payloads with per-frame checksums. The SDK scopes reads to the current episode and cutoff, and validates cited samples. The plugin sees only retained images plus the separately recorded query and given goal. It reconstructs the archived study's detector inputs and feeds the same eight original checkpoint fits, averaged in probability space before argmax. The simulator's answer never enters the frame store or model. It is used only by the scorer; abstentions are wrong, and SDK errors interrupt the run rather than masquerading as abstentions.

The selector sees the complete **pre-query** clip. It runs before SDK ingress; the K-frame budget counts retained history images and excludes the shared query, not metadata, bytes, tokens or a device's working RAM. To try another selector, return K distinct, sorted pre-query indices in the adapter, register a separate protocol and keep cases, reader and label gate fixed. To try another reader, implement the mem-ros retriever interface and keep the frame selections fixed. Historical parity gates intentionally reject changes to the original indexed rules. Stop and establish a new output protocol rather than weakening them.

Edited timing repeats some source images while leaving the query fixed. The replay runs two NBT clock views for the same retained pixels: edited positions and original source positions (including repeated source indices). SDK sequence numbers describe ingress order; the NBT clock supplied to the plugin is the exact historical index convention and is not a wall-clock reading. JSONL and optional MCAP in this Python path are research encodings, not live ROS 2 sensor ingestion. SDK timeouts are caller wait budgets, not hard real-time guarantees. No runtime speedup, streaming write policy, or closed-loop robot success is implied.

## A. Fresh checkout: check the archived tables or exercise the SDK

```sh
python3 -B scripts/verify.py --tables --rebootstrap 5000 --seed 42
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'mem-ros @ git+https://github.com/DevilReaper09/mem-ros.git@5eb7a69f53fd23eec78c3736755e5578be8617e8'
python -B scripts/smoke_sdk.py --seed 42
```

Change `--seed` in the first command to get a new bootstrap draw from the included anonymous data. It does not generate new observations. The second command's seeded SDK fixture generates tiny test sequences with no study data; it checks cutoff isolation and evidence citations, not robot performance. To exercise the SDK's MCAP encoding, install `mcap==1.3.0` and pass `--format mcap` to the fixture.

## B. Frozen clips: choose your evaluation seed, then rerun predictions

Requires the separate review inputs described in [DATA.md](DATA.md). Score on CPU with Python 3.12 and the pinned requirements:

```sh
python -m pip install -r requirements.txt
python -B scripts/harness.py plan --inputs ../local-inputs --seed 42 --per-task 12 --out /tmp/s20-plan-42.json
python -B scripts/harness.py replay --inputs ../local-inputs --plan /tmp/s20-plan-42.json --out /tmp/s20-run-42
python -B scripts/compare_replay.py --run /tmp/s20-run-42 --reference ../local-inputs/reference --partial
```

Any integer evaluation seed is accepted. The sampler intersects eligible matched scene IDs across the two tasks and sorts by SHA-256 of the seed and scene ID. The same seed and roster select the same scenes, irrespective of Python RNG version. A different seed usually selects a different subset. If a subset has no eligible Video timing scenes, only the unedited arms run. Both tasks and all arms use the same scene IDs. Save the manifest; the run emits the realized IDs, source-index mappings, method, counts, and predictions. This is a **new draw of existing data**, not a new independent test dataset. It does not replace the main full-cohort report.

Omit `--plan` to replay all 921 matched task episodes. Add `--timing aligned` for all 299 eligible timing scenes at E00/E20 in both clock views, or `--timing all` for the larger archived timing grid. Use a new output directory each time. Omit `--partial` when comparing a full run; the verifier then requires every row for the run's declared conditions. The summary records selectors, evidence format, SDK revision, Python version, plan and input gate fingerprint. Row files are local review output, not intended for the public commit.

By default, the replay uses local selector equivalents gated against archived indices **on every row**. For author routines instead, append:

```sh
--framesamp-dir ../local-inputs/upstream/framesamp \
--tsn-dataset ../local-inputs/upstream/tsn_dataset.py \
--aks-source ../local-inputs/upstream/aks_frame_select.py
```

This runs the hash-pinned FrameSamp and TSN index routines and AKS selection core, not their original full policies. AKS consumes frozen CLIP relevance. It does not recompute CLIP embeddings. `scripts/verify_selectors.py` takes the same three source flags and compares exact-author index sets against the frozen archive without running NBT.

## C. Render new simulator seeds

`scripts/render_fresh.py` runs the provided generator kit with explicitly chosen new numeric simulator seeds, separate from the archived S20 range. Use a logged-in graphics-capable terminal on Apple Silicon with the pinned environment in the kit's README. Import preflight alone does not ensure rendering works. The CLI records each attempted seed, output hash or failure, and never silently swaps a failed seed for another. Example:

```sh
python -B scripts/render_fresh.py --task VideoUnmaskSwap --seed 2000001 2000002 \
  --kit ../local-inputs/generation --out /tmp/new-video \
  --sim-python /path/to/sim/bin/python --robomme-checkout /path/to/robomme_benchmark \
  --vulkan-icd /opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json --dyld-lib /opt/homebrew/lib
python -B scripts/harness.py score-new --inputs ../local-inputs --clips /tmp/new-video --out /tmp/new-video-scores
```

Repeat with `--task ButtonUnmaskSwap` and a different output path to test the other task. `score-new` runs the two core selectors (FrameSamp-equivalent and Anchored Motion) with the same reader and eligibility gate. It excludes AKS because fresh CLIP relevance is not supplied, and it does not mix the new results into the historical aggregate tables. A new seed alone does not guarantee independence from other prior development datasets; audit overlap before making that claim. Fresh rendering across platforms or bitwise recreation of the historical S20 clips is not established.
