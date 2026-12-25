# Composite-only opportunity screen, exploratory, December 25

At 0829174 run python -m row.experiments.composite71 on a clean checkout.
Exit 0, 18:14:15–18:15:10 ET including imports. World 71, stream 0, G1V
tanh2, Python 3.14. No model training run. The script assumes the pair
and triple task groups are supplied. The 60 isolated tasks are excluded.

On the Dec 23 panel, exact whole-task execution with oracle selection
cleared .20 query NMSE on 0/12 triples and 8/12 quadruples. Every passing
program was an exact tiling. Search covers one or two complete composites
(91 distinct words, 7,988 distinct expansions including lengths five and
six). On each of 24 targets the first 32 query errors divided by the full
256-query centered energy ruled out all but 15 candidates in total.
All survivors were scored in full. No support selection or cost comparison.
This rules out this exact forward dictionary on 16 tasks, not approximate
fits, inverses, longer programs or a different basis. Before drawing the
panel, 0/148 eligible triples and 715/1,272 quadruples could be tiled.

For each training triple, rank the 64 pair tasks by least-squares residual
when mapping predicted intermediate states to triple outputs on all 128
training inputs. There are 27 distinct pairs. The right prefix exists on
53/64 triples, covering all six terminal operators with 7–12 each. Exact
states and states perturbed by one shared noise draw scaled to .05 or .20
NMSE each pick 53/53. At .20 the worst correct residual was .28215 or
less and the best absent-prefix residual exceeded .41187. Oracle states
and normalized Gaussian perturbations do not model structured fit errors.

Linear fits pick 3/53 by numerical tie breaking. Every fitted matrix M
has rank 16, so X M spans exactly the columns of X. Post-hoc invariance.py
found a maximum QR residual spread of 1.11e-16 including X. The main
script checks each score by QR. Run recount.py for a separate check of
saved hits and identities. Neither check regenerates all query outputs.

The post-hoc features.py control uses a shared frozen random tanh bank
and ridge regression on each pair separately. A shifted-label control
rolls the triple outputs by one example. Pair identities are for later
evaluation only. This diagnostic measures prefix selection, not execution.
At a7c0098 run python reports/composite71_20261225/features.py and save
stdout as features.json. Recount with the final recount.py. The predictor
reads 64 groups of 128 examples per length. It stores 512 shared random
features (8,192 weights) and 64 maps (524,288 coefficients), float64.
For each triple it ranks all 64 predictions by a linear readout fitted
and evaluated on the same training rows. Only the hidden prefix match
is scored externally. Correct picks covered all terminal operators
(4, 5, 3, 4, 3, 4). Post-hoc sorting all 64 triples by winning residual
gave 5/12 and 8/24 correct, versus 23/64 overall and 3/64 shifted.
No rejection rule was tested. This is a signal for investigating
cross-task agreement, not a reliable source of isolated examples.
