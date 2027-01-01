# Do weak suffixes fail only when their context changes?

Tier 0 exploratory, 2026-12-31 Eastern. Frozen linear arm in
../pair71_20261228/balanced{71,72}.json at e115021. The working bet
before inspection was that one-block suffixes would pass .05 on fresh
states from the prefix used to fit them and fail elsewhere. Failure
even there would weaken the context-transfer explanation.

From the repository root with Python 3.14, one OpenBLAS, MKL and OMP
thread, run each script in this directory with Python. All three
read-only checks exited 0. Their stdout is archived alongside them.

* audit.py (30bf798, results.txt) compares each suffix and its teacher
  function at identical teacher states after each of 36 two-step
  prefixes. Two draws of 512 fresh Gaussian inputs per world shared
  across prefixes and slots. Seen means used to fit this suffix.
  Other prefixes can appear elsewhere in training. Count strict NMSE
  below .05 using centered target energy. The medians round to six
  decimals. Independent transposed execution, direct three-step
  targets, exact and row-shifted controls checked all 864 comparisons.
* replay.py (2ac283e, replay.txt) checks for compensation on the same
  draws with the actual frozen prefix fits for the four singletons.
  NumPy and Torch agree. Prefix state NMSE below 4.1e-10. Feeding
  estimated states changes output NMSE by less than 2.2e-7 in every
  case and flips no decisions.
* feasible.py (8200309, feasible.txt) reconstructs the original training
  objective on estimated states from all accepted blocks. Compares the
  saved float32 parameters with an evaluation-only feasible setting of
  the same shapes and precision. Fold tanh gain into the input weights
  and scale into output weights (form_world.FormPrimitive). Check
  outputs against the teacher and saved losses against anchor71.fit.
  Training MSE measures optimization only. No training rows enter the
  fresh scores. The witness is an upper bound on the minimum loss.

| World, slot | Familiar NMSE by draw | Other passes /35 by draw | Training MSE | Feasible MSE |
|---|---|---|---:|---:|
| 71, 1 | .00911, .00934 | 35, 35 | .00461 | 3.08e-11 |
| 71, 5 | .05053, .04947 | 1, 2 | .02648 | 6.74e-10 |
| 72, 2 | .12603, .13269 | 0, 0 | .07010 | 3.29e-10 |
| 72, 4 | .05441, .05903 | 0, 0 | .02842 | 4.27e-10 |

The bet failed. One strong singleton, one borderline and two weak in
familiar contexts. All eight multi-block maps pass every prefix on
both draws and have training MSE below 1e-9. Blocks contain 128 rows.
Data amount, diversity and suffix identity vary together. Draws reuse
maps. World 72 has two slots for label 4 and no label 1. These are
function checks conditional on accepted groups, not independent trials
or proof that any basis must match the teacher.

The singleton fits missed attainable training losses. This weakens a
pure context-shift or capacity account. It cannot establish that 128
examples identify the function, that more iterations would work, or
that better fitting would cure the missing coverage. No learner saw
teacher information. No fit, search, repair, new task-solving score,
online update or cost claim. The original learner received boundaries,
counts, family, decomposition, grouping rule and exhaustive grammar.
The question of writing programs and growing a library cheaply remains open.

# Local geometry of the saved suffixes, 2027-01-01

Tier 0 exploratory. Run curvature.py as above at a4ca725. Output in
curvature.txt. The working bet was negative curvature for weak
singletons. Tiny gradients and locally nonnegative curvature would
weaken the unfinished optimization explanation.

Reconstruct the 12 training MSEs on the actual estimated states as in
feasible.py. Differentiate in float64 at the stored float32 weights,
with the prefix fixed. Use the 528 coordinates of A, b and Q, including
the bias. Check the analytic gradient against transposed Torch execution.
Compute the Hessian by complex steps of 1e-20 on that gradient, check
symmetry and compare its products in the two extreme eigenvectors and
a dense random direction with Torch autodiff. At zero parameters test
zero targets and signed identity targets with known opposite extrema.

The three maps that failed at least one familiar draw in the earlier
audit have minimum eigenvalues from -.004324 to -.001419. The fourth
singleton (71 slot 1) passes both draws and has minimum +7.56e-7.
All four have gradient norms .0116 to .0238. All eight multi-block
fits have positive minima and gradient norms below 1e-7. This split by
prior failures is descriptive. The same worlds and fits recur throughout.

These saved points admit local descent even without more examples.
Nonzero gradients preclude calling the indefinite points stationary
saddles. Norms and eigenvalue magnitudes depend on coordinates.
The archived weights do not preserve the optimizer state or exact
pre-rounding parameters. Function evaluations in feasible.txt are
not iteration counts. No inference about why L-BFGS stopped or how
much extra compute would help. No updates, search or new query scores.
