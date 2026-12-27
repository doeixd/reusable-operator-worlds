# Can a shared last step be detected without isolated examples?

Exploratory diagnostic on G1V development world 71, stream 0. Use
screen.py at clean fc6fb99 to generate rows.json once. Run verify.py
and edges.py from the repository root on the archived data. Python
3.14. The companion reports/composite71_20261225 supplies the order
check, residual anchors and evaluation labels. No new task panel.

The experimenter supplies task boundaries and length groups. Each of
64 pair tasks and 64 distinct triples contributes 128 training pairs.
No isolated task, test input or intermediate teacher state enters the
fit. Predict each pair function by linear least squares or the Dec 25
512-feature tanh ridge fit. Apply all 64 to each triple's inputs.
Fit an unrestricted linear last step for every triple and candidate
prefix. For two different triples, run each readout on the other
candidate's predicted states. Minimize mean bidirectional NMSE over
both prefixes and the other triple. Both directions use the same states
as the corresponding local fit. Peer choice uses the outputs, so this
is a training-set structure diagnostic. The hidden labels score it only
after ranking. Rotate outputs by one row within each triple for controls.

| Predictions | Correct prefix / 64 | Correct in best 24 | Same last step as peer / 64 |
|---|---:|---:|---:|
| Random features, own residual | 23 | 8 | n/a |
| Random features, mutual | 42 | 16 | 64 |
| Linear, mutual | 40 | 22 | 64 |
| Random features, mutual, shifted | 2 | 0 | 10 |
| Linear, mutual, shifted | 0 | 0 | 13 |

Only 53 triples have an available prefix. All 42 and 40 correct
selections also picked a correct peer prefix. Linear own residuals
are numerical ties (AGENTS B25). A readout that undoes an arbitrary
invertible change of coordinates locally need not work elsewhere.
The mutual and local rules have different search costs. The top 24
are descriptive, using yesterday's subset size.

Post-hoc, treating directed selections as undirected links gives 13
linear components. Adding random-feature links gives seven pure groups
of sizes 4, 7, 8, 9, 10, 12 and 14 covering six final operations.
Shifted links together give one mixed component. Links share tasks.
No independent replication, causal attribution or functional recovery
claim. Output statistics alone might identify the same groups.

Each arm fits 4,096 readouts and ranks 64 x 64 x 63 x 64 directed
combinations. Its float64 candidate states occupy 64 MiB and readouts
8 MiB, excluding temporaries. The feature bank and maps add 532,480
scalars versus 16,384 for linear maps. Gram products avoid explicit
prediction for the grid. Direct least squares checks every winner.
A synthetic full grid checks minimization and a shifted negative.
Both archived feature residual choices reproduced on every task.
PowerShell independently recounted peer and prefix hits.

Wall time was excessive. Screen timestamps span 18:35:08–20:27:15 ET,
including controls. Torch used one thread. NumPy BLAS was uncapped.
At 19:02:03 the Python process had used 10,404 CPU seconds since
18:33:59. The host also had severe shell delays. Before scaling,
benchmark one block with BLAS limited to one thread and verify choices
against this archive. No lifetime training or cost savings measured.
