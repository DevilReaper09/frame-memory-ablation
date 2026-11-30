# What you can verify

Use Python 3.9+ from the checkout root; the aggregate verifier is offline and uses only the standard library.

```sh
python3 -B scripts/verify.py --tables
python3 -B scripts/verify.py --rebootstrap 5000 --seed 42
```

The first command checks file digests, roster totals, exact table coverage, point estimates computed from integer successes, paired signs, and the Markdown tables. “First-choice accuracy” is `correct / total`; abstentions are included in the denominator. The second command independently reboots grouped aggregate outcomes. It should yield similar percentile limits, not bit-identical limits to a run over the original ordered records.

| File | Aggregate contents |
|:--|:--|
| `data/cohort_flow.csv` | Attempted, recorded, rejected and matched counts by task |
| `data/main_counts.csv` | Four selectors × two budgets × two task cohorts × two tasks |
| `data/timing_counts.csv` | Four selectors × both budgets × 12 Video conditions, with original-clock outcomes and total distinct source frames |
| `data/effects.csv` | Main Anchored Motion vs FrameSamp and paired timing changes, with archived 95% intervals |
| `data/main_pair_profiles.csv` | Counts of numeric scene groups per joint Video/Button signed correctness profile (NA = task not represented) |
| `data/timing_effect_histogram.csv` | Per-contrast counts by signed integer numerator of the scene effect; divide by `n_offsets` before averaging |
| `data/reader_checks.csv` | Separate alternate-reader counts, episode-specific uniform chance averaged per cell, and applicable control counts |
| `data/source_receipt.json` | SHA-256 identifiers and aggregate counts from source checks; the private input files are not bundled |

In `effects.csv` the main `base_pp` and `comparison_pp` are the task-balanced FrameSamp and Anchored Motion accuracy levels. Main signs count task-episode wins/losses/ties; numeric scene groups carry both tasks where present. For timing, the corresponding columns are the E00 and treated **selector gaps**. Timing signs count scenes, and offsets are averaged within scene. Aggregate profiles preserve the necessary grouping for independent resampling without including case identifiers, outcomes by case or episode order.

The packaged aggregates were verified against all 32 records (64 reader/count cells) in the supplied original table and the sealed private result bundle. The ten archived pointwise limits were also recomputed from private paired records before export. The public verifier does **not** authenticate those private inputs or regenerate the exact archive random stream from anonymous counts. SHA-256 allows a holder of an already authorized source file to compare bytes, not to recover it.

## Optional selector-only check

If NumPy 1.26.4 is already installed, run `python3 -B scripts/anchored_motion.py` for the synthetic checks. The file contains only the project-authored selector. It needs an array of 64×64 RGB history frames if you try it on your own data. It does not assign cup labels or run a reader.

## Not in this artifact

No raw simulator/robot footage, per-episode rows, scene identifiers, labels by clip, original training data, reader checkpoints, CLIP weights/scores, or third-party source code are included in the aggregate-only GitHub candidate. The [mem-ros harness](HARNESS.md) takes separately authorized [inputs](DATA.md) to rerun model inference or render fresh simulator data. Table verification and the synthetic selector test therefore do **not** amount to end-to-end reproduction or a policy rollout. No code license is selected in this review snapshot.
