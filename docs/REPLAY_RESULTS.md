# Verified mem-ros replay

**16,936/16,936 exact matches** to archived indices, labels and first-cup choices on Apple Silicon CPU (CPython 3.12.15). The harness recomputed choices from retained RGB; it never fetched cached predictions. Archived rows were opened by a separate comparison command after inference.

| Scope | Verified |
|:--|--:|
| Main: 921 matched task episodes × 4 selectors × 2 frame budgets | 7,368 choices |
| Aligned timing: 299 Video clips × E00/E20 × 4 selectors × 2 budgets × 2 clocks | 9,568 choices |
| Exact-author index audit, all main arms and all 12 timing views | 7,368 main and 28,704 timing index sets |
| Fresh venv using pip-installed pinned mem-ros and author selectors | Two evaluation seeds tested; repeating one reproduced the same rows |
| Same frozen subset with JSONL and MCAP SDK encodings | 32 identical choices and evidence counts |
| New simulator seed 2000001 | Rendered one episode per task and scored each with two selectors × two budgets |

The main Anchored Motion minus FrameSamp contrast was **+21.59 pp at 8 frames** and **−1.18 pp at 16** with the original NBT reader. The E20 minus E00 change in that gap was **+8.70 / −3.34 pp** on the edited clock (K8/K16), and **+2.34 / −4.01 pp** on the original-clock control. The machine-readable [receipt](../evidence/replay.json) contains counts and source identifiers.

Only the aligned timing endpoints were rerun through mem-ros. Detuned intermediate timing points were checked for selected indices, not rerun through the scoring harness here. The older OC-SORT and SmolVLM2 checks remain archived sensitivity results, not SDK reruns. The two fresh clips validate the generation and scoring path, not generalization.
