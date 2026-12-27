# Turing benchmark: plan and outcome

The plan was written half an hour before the first of these chains finished. It is kept here word for word, and the
outcome follows it. Two Stan posteriors had been analysed by then, as a test of the scripts. The git history cannot
confirm the order, because this repository was put together after both benchmarks.

## Plan

Written on 2026-12-24, before any Turing result was seen.

**Question.** Do the gains also show up in Turing.jl, a second, independent
implementation of NUTS?

**Sampler.** Turing 0.49.1, `sample(model, NUTS(), 1000)`: 500 warmup and 1,000 kept
iterations, target acceptance 0.65, diagonal metric, tree depth 10, default initial
values. One thing differs from the defaults: models with more than 20 parameters use
Mooncake instead of ForwardDiff for gradients. That changes speed, not the target.

**Gradients.** Taken from the sampler's own state in a callback, so nothing is
recomputed. They are compared with BridgeStan at stored draws from every posterior.

**Posteriors.** The 69 of the 75 that we ported (`models.jl`). Each port agrees with the
Stan program in log density (up to a constant) and gradient at random points
(`verify.jl`). Not ported: `lotka_volterra`, `one_comp_mm_elim_abs`, `hmm_example`,
`hmm_drive_0`, `hmm_drive_1` and `accel_gp`.

**Estimator, coordinates, levels, replicates, gain.** As in the Stan benchmark: same
code, up to 10 coordinates per posterior in Stan's order, levels 5%, 50% and 95%, and
40 independent chains, each with its own warmup.

**Result.** Judged by the same rule as Stan. In posteriors with worst-coordinate ESS of
at least 100 per 1,000 draws, it *holds* if the median gain is at least 100 and at most
5% of quantiles are made worse. Posteriors with R-hat above 1.05 are reported
separately. Failures and divergences are counted.

## Outcome

These numbers are from the first run, whose files are not in this repository. `data/` has the final run, described at the end.

**The result holds.** With an ESS of at least 100, the median gain is far above 100 and 0.1% of the quantiles
are made worse.

| Group | Posteriors | Median gain, by posterior | by quantile | Smallest, by posterior | Quantiles made worse |
|---|---|---|---|---|---|
| ESS ≥ 100 | 61 | 34,907 | 8,160 | 7.4 | 1 of 1,071 |
| ESS < 100 | 4 | 1.8 | 1.9 | 0.95 | 20 of 120 |
| R-hat > 1.05 | 4 | 1.2 | 1.3 | 0.71 | 30 of 102 |

The bad quantile in the first group belongs to `gp_pois_regr` and has 1.2 times the variance of the plain estimate.

The medians are higher than Stan's because the models that we did not port have smaller gains. On the 61 posteriors
with ESS ≥ 100 in both benchmarks the medians are 31,940 for Stan and 34,910 for Turing, and the ratio of the two gains
lies between 0.67 and 2.4 for every posterior.

The secondary results of the Stan benchmark, repeated here:

1. The rule for single chains, on the 65 posteriors with R-hat of at most 1.05, corrects 96% of the chains and makes 2 of
   1,191 quantiles worse, by at most a factor of 1.1 in variance. The other four add 102 quantiles, 2 of them worse, by
   at most 0.1%.
2. The estimated variance over the actual one has median 0.99 with ESS ≥ 100, 0.83 below that, and 0.16 when the
   chains disagree.
3. With ESS ≥ 100, 4.3% of the corrected estimates are more than two standard errors from the plain ones. One is more
   than four away: the median of log σ in `logearn_interaction`. The exact answer is known there. The plain estimate
   is off by 4.6 standard errors and the corrected one by 1.5 (`estimator/compare.jl`). Against the reference draws of 49
   posteriors, 31 of 753 corrected and 30 of 753 plain estimates are more than two standard errors off, and none more
   than four.
4. The median posterior takes 1.1 s for warmup, 1.4 s for sampling and 7.4 ms for each corrected coordinate. The first chain of
   every process includes compilation, so these times are a little too long. All 2,760 chains took 5.7 CPU hours.

There was no test with rounded digits, because the draws never pass through a text file.

In the final runs no chain stopped with an error. There were 15,233 divergent transitions in 59 posteriors, 9,983 of
them in `pilots`. The posteriors with R-hat above 1.05 are `pilots`, `GLMM_Poisson`, `eight_schools_centered` and `arma11`.
In `arma11` four of the 40 chains froze at starting values where the gradient is enormous. NUTS reached its largest tree depth, 10, in 19% of the
transitions of `diamonds`, 15% of `kilpisjarvi`, 7% of `arma11`, 6% of `pilots` and 1% of `GLMM1`, and almost never elsewhere.

By type of model, for the group with ESS ≥ 100: the median gain is 210,000 for the 36 linear regressions, 37 for the 9
hierarchical models and 3,000 for the 16 others.

The gradients taken from the sampler agree with BridgeStan at 100 draws from each of the 69 posteriors, with a largest
relative difference of 2e-8 (`data/turing_gradient_check.txt`). This is also the stronger check of the ports: the comparison before
sampling used only six random points per model.

## Differences from the plan

All of these changes were made after sampling had started. When we made the first four we had seen error messages, running
times and counts of divergences, but no Turing gain. The last one was made during the analysis, when the gains of other
posteriors had been computed.

- **`diamonds`.** It needs about a million gradients per chain, and the first version of the port would have taken over 40
  CPU hours. The likelihood is now computed from the QR factors of the design matrix, which gives the same density.
- **Mooncake above 30 parameters, not 20.** Compiling it took longer than sampling the small models. This affects
  `diamonds` and the three `seeds` models.
- **Eight ports that lost chains.** Stan rejects a proposal at which the density cannot be computed and goes on. Turing
  stops with an error, and the chain is lost. This happened when a parameter rounded to exactly 1 during warmup, or when
  a Cholesky factorization failed:

  | Model | Chains lost, of 40 |
  |---|---|
  | `Rate_1`, `Rate_2`, `Rate_3` | 40 each |
  | `Rate_5` | 39 |
  | `dogs_hierarchical` | 31 |
  | `gp_regr` | 28 |
  | `garch11` | 15 |
  | `gp_pois_regr` | 3 |

  These ports now reject such proposals too, and all their chains were run again. The chains that had finished the first
  time came out identical.
- **Failed chains.** We added the rule that a posterior is kept if at least 30 of its 40 chains finish. After the fixes
  no chain failed, so it was never used.
- **Control variates on frozen chains.** The regression for the quadratic control variates is singular on the frozen
  chains of `arma11`. There they now fall back on the plain average. This affects only the control variates and none of our own estimates.

After the changes to the ports, all 69 were compared with Stan again. `data/turing_port_check.txt` has the comparison for the final ports.

We also solved for the quantiles themselves, as in the Stan benchmark and with the same later change to the solver. With
ESS ≥ 100 the median gain is 3,310, and 1 of 357 quantiles is worse. For the 30 posteriors with known answers the mean
square error falls by a median factor of 619,000, and none of the 522 probabilities gets worse.

## Final run, 2026-12-26

All chains were drawn again with the settings of Stan: `NUTS(1000, 0.8)`, that is 1,000 warmup iterations and a target acceptance rate of 0.8, and
1,000 kept iterations. (Turing counts the starting point as the first discarded sample, so 999 transitions are discarded and not 1,000.) The 69 posteriors, the ports, the rules, the estimator and the number of chains are unchanged. No chain failed.

**The result holds.**

| Group | Posteriors | Median gain, by posterior | by quantile | Smallest, by posterior | Quantiles made worse |
|---|---|---|---|---|---|
| ESS ≥ 100 | 61 | 31,860 | 7,462 | 6.6 | 0 of 1,071 |
| ESS < 100 | 6 | 1.3 | 1.5 | 0.89 | 56 of 180 |
| R-hat > 1.05 | 2 | 3.1 | 1.8 | 1.1 | 2 of 42 |

With equal settings the two samplers agree more closely than before. On the 61 posteriors with ESS ≥ 100 in both, the medians are 30,580 for Stan and 31,860 for
Turing, and the ratio of the two gains lies between 0.59 and 1.4 for every posterior. For the 30 posteriors with known answers the mean square
error falls by a median factor of 607,000, and none of the 522 probabilities gets worse.

The gradients agree with BridgeStan for all 69, with a largest relative difference of 4e-8. There were 9,430 divergent transitions in 38 posteriors. One of the
40 chains of `arma11` froze. All chains took 7.7 CPU hours.

Six of the held-out posteriors (`heldout/PROTOCOL.md`) use radon models whose names are close to those of ported ones, and `models.jl` first gave them the wrong port. `verify.jl` caught it
before we looked at any estimate from them. They now count as not ported, and their chains were deleted.

## Second analysis, 2026-12-26

The same chains, analysed again with the changes listed in `stan/PROTOCOL.md`. Eleven of 1,236 probabilities are worse with the rule, instead of 56.

| Group | Posteriors | Median gain, by posterior | by quantile | Smallest, by posterior | Quantiles made worse |
|---|---|---|---|---|---|
| ESS ≥ 100 | 61 | 31,856 | 6,767 | 6.6 | 0 of 1,056 |
| ESS < 100 | 6 | 1.3 | 1.5 | 0.89 | 56 of 180 |
| R-hat > 1.05 | 2 | 3.1 | 1.8 | 1.1 | 2 of 42 |

There are now 31 posteriors with known answers. The mean square error falls by a median factor of 499,000, and none of the 552 probabilities gets worse.
