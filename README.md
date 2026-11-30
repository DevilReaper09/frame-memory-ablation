# Which frames should a robot remember?

**A fixed-budget memory ablation on two simulated RoboMME manipulation tasks**

Anant Rastogi · Research artifact

A robot sees an object disappear under a cup, watches the cups swap, and has to choose the right cup later. If it can keep only a few frames, does it help to save frames around motion instead of sampling at regular intervals?

**With the original reader, Anchored Motion improved first-choice accuracy by 21.59 percentage points at 8 frames. At 16 frames, it did not show an advantage.** A second reader reversed the 8-frame ranking. The result shows why frame selection and the reader should be evaluated together.

[Task walkthrough](#what-the-robomme-tasks-test) · [Main results](#main-results) · [Reproduce](#reproduce-what-you-can-verify) · [Documentation](#documentation)

## What the RoboMME tasks test

Both tasks come from the [RoboMME Permanence suite](https://robomme.github.io/index.html). The cups look alike once they cover the cubes. The question is whether saved frames let a reader connect the cube it saw earlier to the cup’s final position.

**VideoUnmaskSwap:** Watch a scripted observation phase in which the cubes are covered and the cups exchange positions. For example, a target initially visible at left ends up under the middle cup after a left–middle swap.

![VideoUnmaskSwap example: see the target at left, watch the left and middle cups trade places, then identify cup 2.](figures/video-unmask-swap.png)

**ButtonUnmaskSwap:** The robot first presses both buttons. In our recordings, the benchmark’s expert drove this phase while the simulator handled covering and movement. This puts robot-arm activity in the history alongside the cup events. We record through the end of the button sequence, not through container pickup.

![ButtonUnmaskSwap example: the arm presses the two buttons, the episode includes hiding and scripted cup motion, and the offline reader chooses a cup.](figures/button-unmask-swap.png)

**[Watch the two-swap animation (7-second GIF)](figures/two-swap-schematic.gif).** The illustrated target starts at left, moves to center, then to right. The animation and stills are original schematics, not simulator footage or model inputs. For actual example rollouts, see the [benchmark authors’ demos](https://robomme.github.io/index.html).

**What was ablated:** We used study-generated simulator episodes rather than RoboMME’s official evaluation split. The benchmark asks the robot to uncover target cups; we score only its offline first-choice prediction. Each selector gets the recorded camera history and keeps 8 or 16 frames; the same reader gets those frames plus the same separate query image. In the [timing control](docs/TIMING.md), we changed the placement of duplicate-frame holds around the same two swaps, not cup trajectories or simulator physics.

## Main results

![First-choice accuracy at 8 and 16 frames: Anchored Motion leads at 8 with the original reader, and all four selectors are close at 16.](figures/s20-original-nbt.svg)

We held the reader, query image, and evaluation episodes fixed, changing only which **8 or 16 pre-query frames** were retained. The 921 matched episodes comprise 362 VideoUnmaskSwap and 559 ButtonUnmaskSwap episodes generated in the RoboMME simulator. These are not scores on the official held-out benchmark.

**First-choice accuracy (%) with the original frozen neural belief tracker**

| Selector | 8 frames: Video | 8: Button | 8: Mean | 16 frames: Video | 16: Button | 16: Mean |
|:--|--:|--:|--:|--:|--:|--:|
| FrameSamp | 45.30 | 57.78 | 51.54 | 79.56 | 85.15 | 82.36 |
| TSN | 54.14 | 57.78 | 55.96 | 82.04 | 84.44 | 83.24 |
| Anchored Motion | 79.01 | 67.26 | 73.13 | 81.49 | 80.86 | 81.18 |
| AKS-CLIP adapter | 45.30 | 52.06 | 48.68 | 81.49 | 76.74 | 79.12 |

“Mean” weights the two tasks equally. Anchored Motion minus FrameSamp: **+21.59 pp** at 8 frames (95% paired interval **+18.07 to +25.07**) and **−1.18 pp** at 16 (−3.51 to +1.13). The latter interval does not establish equivalence. The reader was trained on earlier data, not S20.

### What the controls showed

- **Timing matters.** Moving a pause in 299 two-swap Video clips widened the 8-frame gap by **8.70 pp**. Giving the reader the original timestamps for those same selected images reduced the estimated widening to **+2.34 pp** (−2.34 to +7.02). The timing effect cannot be attributed to image selection alone. [Timing design and results](docs/TIMING.md)
- **The result depends on the reader.** Adapted OC-SORT reversed the 8-frame ranking on both tasks. In a separate 60-clip SmolVLM2 pilot, no sparse-history arm outscored query-only. [Reader checks and limits](docs/METHODS.md#uncertainty-and-negative-transfer)
- **The recorded decisions replay.** A new [mem-ros SDK run](docs/REPLAY_RESULTS.md) recomputed **16,936 decisions** from retained pixels with no mismatches across the main and aligned timing comparisons. This is an offline replay, not a robot rollout.

## Reproduce what you can verify

From the repository root, Python 3.9+ is enough to verify and resample the included aggregate data. No GPU, simulator, or model downloads are needed for this check.

```sh
python3 -B scripts/verify.py --tables
python3 -B scripts/verify.py --rebootstrap 5000 --seed 42
```

The [harness guide](docs/HARNESS.md) also includes a synthetic SDK smoke test, how to select a repeatable evaluation subset with your own seed, and how to render genuinely new scenes. Replaying the S20 predictions requires the separately held clips, frozen reader checkpoints, and selection inputs. Those are not bundled here. See [what is included](docs/DATA.md) before planning a full rerun.

This study measures offline hidden-cup choice. It does not claim live robot success, real-time guarantees, or a universally better frame selector.


## Documentation

| Document | What you'll find |
|:--|:--|
| [Methods](docs/METHODS.md) | How the episodes, four selectors, frozen reader, and accuracy metric were defined. |
| [Timing experiment](docs/TIMING.md) | How swap timing was changed and what happened when the reader got the original timestamps. |
| [mem-ros harness](docs/HARNESS.md) | How to run the SDK, choose evaluation seeds, replay archived clips, and render new scenes. |
| [Replay results](docs/REPLAY_RESULTS.md) | What was rerun and how the 16,936 decisions matched the archive. |
| [Verification guide](docs/REPRODUCE.md) | How to verify the tables and bootstrap intervals using only the included files. |
| [Data and access](docs/DATA.md) | Which inputs are public, which are held separately, and what a full replay requires. |

Python entry points and shared modules are in [`scripts/`](scripts/). Aggregate tables and checksums are in [`data/`](data/), replay receipts in [`evidence/`](evidence/), and plots in [`figures/`](figures/).
