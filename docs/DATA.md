# Data and release boundary

| Path | Use | GitHub review |
|---|---|---|
| `repo/data/` | Anonymous aggregate tables, paired profiles and effect histograms. Used by the standard-library verifier. | Candidate to commit. |
| `local-inputs/test/test_s20/` | Frozen VideoUnmaskSwap and ButtonUnmaskSwap thumbnail clips (1,184 NPZ files plus generator failure ledger). | Keep local until asset redistribution is verified. |
| `local-inputs/inputs/` | Episode roster, selection index gates, timing definitions and cached CLIP relevance. Immutable manifest: `CHECKSUMS.json`. | Keep local until cleared. |
| `local-inputs/weights/` | Eight original NBT checkpoint fits. Pinned by `repo/data/CHECKPOINTS.sha256`. | Keep local until rights and provenance are approved. |
| `local-inputs/reference/` | Original per-case predictions, used only for comparison after replay. Not necessary for inference. | Keep local. |
| `local-inputs/upstream/` | Exact supplied FrameSamp, TSN and AKS sources, each verified by SHA-256. | Do not copy to the repo. Prefer pinned upstream links. |
| `local-inputs/generation/` | Fresh-scene generator kit and legacy runtime notes, with MPlib notice. | Review any third-party code and asset obligations separately. |

The provided local review bundle is enough for replay on this Mac. On another machine, obtain the same authorized assets and extract both data ZIPs into `local-inputs/test/` if that tree isn't already present. From that directory check `shasum -a 256 -c ../data-zips/SHA256SUMS`. The replay additionally checks each used clip against the eligibility roster, hashes the eight model files before loading, and checks the selector indices on each evaluated view. The supplied frozen clips were generated in the RoboMME simulator; the public RoboMME dataset is not a drop-in replacement. See the [pinned environment source](https://github.com/RoboMME/robomme_benchmark/tree/6503b26e00ff338611fceb039417fbc64826ccc8) and [methods](METHODS.md).

Before publishing: choose a license for the study's own code (the SDK's MIT license does not pick one for this project); verify the distribution terms for rendered scene assets, weights and cached scores; release only approved inputs through a separate versioned download with checksums. Until then the public package can independently check the aggregates and run a synthetic SDK demonstration; only someone with the separate inputs can rerun the reported predictions. Do not use a blanket public license on material you have not cleared.
