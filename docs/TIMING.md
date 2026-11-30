# Paired two-swap timing sensitivity

299 of 300 planned S20 two-swap VideoUnmaskSwap clips passed the original label gate. These are a subset of the main matched Video clips and not independent validation. Every edited view preserves the same ordered 168 original pre-query RGB observations and the same separate query, but moves duplicate holds. It does **not** preserve the entire edited RGB sequence, timestamps, or necessarily the selected pixels between views.

After the original zero-based indices 62, 113 and 167, insert `E`, `20-E` and 10 copies respectively. All edited histories have 198 slots. The principal comparison is `e20` versus `e00`, moving 20 slots from the inter-swap hold to the pre-swap hold. `e01` to `e09` move smaller amounts; their changes are averaged within each scene before inference. `orig` has 168 history slots and is an identity reference, not the equal-length control. These are offline duplicate-pixel perturbations, not changes to the physical motion of the robot or cups.

## Original frozen reader, edited clock (%)

| Frames | Selector | E00 | E20 |
|--:|:--|--:|--:|
| 8 | FrameSamp | 44.15 | 45.48 |
| 8 | TSN | 52.84 | 49.83 |
| 8 | Anchored Motion | 64.88 | 74.92 |
| 8 | AKS-CLIP adapter | 49.16 | 44.48 |
| 16 | FrameSamp | 83.61 | 87.63 |
| 16 | TSN | 85.62 | 88.63 |
| 16 | Anchored Motion | 83.61 | 84.28 |
| 16 | AKS-CLIP adapter | 85.28 | 84.28 |

## How the Anchored Motion minus FrameSamp gap changed

All entries are percentage points. “Change” is the treated selector gap minus the E00 selector gap. Parentheses in the prose and brackets in the table give pointwise paired 95% intervals.

| Frames | Comparison | E00 gap | Treated gap | Change, edited clock [95%] | Change, original clock [95%] |
|--:|:--|--:|--:|--:|--:|
| 8 | aligned | +20.74 | +29.43 | +8.70 [+3.34, +14.05] | +2.34 [-2.34, +7.02] |
| 8 | detuned_mean | +20.74 | +24.19 | +3.46 [-0.11, +6.95] | +2.16 [-1.23, +5.57] |
| 16 | aligned | +0.00 | -3.34 | -3.34 [-6.35, -0.67] | -4.01 [-6.69, -1.34] |
| 16 | detuned_mean | +0.00 | -2.01 | -2.01 [-4.24, +0.04] | -2.56 [-4.72, -0.67] |

For the original-clock sensitivity we keep each arm's selected source images, order and multiplicity fixed, then restore the source timestamps and original query horizon. No re-selection occurs. This is a sensitivity to time inputs, not proof that the clock mediates the selector effect. Uncertainty includes no change for several contrasts; the directions depend on budget and reader. For example, at 16 slots FrameSamp and TSN selected 15 distinct original source frames in both E00 and E20 while Anchored Motion selected 16. An exact slot budget after editing is not an exact distinct-source budget.

[All timing count cells and original-clock rates](../data/timing_counts.csv) · [Paired effects](../data/effects.csv) · [Verification](REPRODUCE.md)
