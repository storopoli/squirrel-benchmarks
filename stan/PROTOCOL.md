# Stan benchmark: plan and outcome

The plan was written ten minutes before the first of these chains finished. It is kept here word for word,
apart from the path of the estimator, and the outcome follows it. The git history cannot confirm the order,
because this repository was put together after both benchmarks.

## Plan

Written on 2026-12-24, before any Stan result was seen.

**Question.** Do the gains found with our own Julia NUTS hold for Stan's sampler at
its default settings?

**Sampler.** CmdStan 2.40.0, defaults everywhere: 1,000 warmup and 1,000 sampling
iterations, diagonal metric, adapt_delta 0.8, max_treedepth 10, random inits. The only
changes are the seed and the number of printed digits.

**Gradients.** Read from CmdStan's own `diagnostic_file`, so nothing is recomputed.
They are checked against BridgeStan on a few draws.

**Estimator.** `estimator/est.jl`, unchanged since the first benchmark.

**Posteriors.** The same 75: 57 main, 10 hard, 8 hold-out. The same coordinates (up to
10 per posterior, unconstrained scale) and the same quantile levels (5%, 50%, 95%).

**Replicates.** 40 independent Stan chains per posterior, each with its own warmup.
Each chain is one replicate. Gain = variance of the plain estimate over variance of the
corrected one, across the 40 chains. Quantile locations come from the 40 chains pooled.

**Primary result.** Posteriors with worst-coordinate ESS ≥ 100 per 1,000 draws, measured
the same way as before: number, median gain, smallest gain, quantiles made worse.

The result *holds* if, in that group, the median gain is at least 100 and at most 5% of
quantiles are made worse. Otherwise it does not.

**Secondary results.**

1. The rule a user could apply: correct a run only if that run's own worst ESS is at
   least 100, else keep the plain estimate.
2. Error bars: estimated over actual variance.
3. Bias: corrected minus plain, as z-scores; and corrected against the posteriordb
   reference draws for the 57 main posteriors.
4. Time: warmup, sampling and correction, in seconds.
5. Precision: the same estimates from gradients printed at CmdStan's default digits.

**Failures.** Nothing is dropped silently. A posterior whose 40 chains disagree
(R-hat > 1.05) is reported separately, since neither estimate means much there. Failed
chains and divergences are counted.

## Outcome

These numbers are from the first run, whose files are not in this repository. `data/` has the final run, described at the end.

**The result holds.** With an ESS of at least 100, the median gain is far above 100 and 0.3% of the quantiles
are made worse.

| Group | Posteriors | Median gain, by posterior | by quantile | Smallest, by posterior | Quantiles made worse |
|---|---|---|---|---|---|
| ESS ≥ 100 | 65 | 12,265 | 3,980 | 6.5 | 3 of 1,155 |
| ESS < 100 | 6 | 1.9 | 1.7 | 0.56 | 36 of 162 |
| R-hat > 1.05 | 4 | 2.7 | 1.7 | 1.0 | 15 of 90 |

The three bad quantiles in the first group all belong to `accel_gp`, and the worst has 1.4 times the variance of
the plain estimate. In the second group the worst has 47 times the variance.

Secondary results, numbered as in the plan:

1. Applied chain by chain to the 71 posteriors with R-hat of at most 1.05, the rule corrects 95% of the chains.
   It makes 25 of 1,317 quantiles worse, the worst by a factor of 1.4 in variance. The other four posteriors add 90
   quantiles and none that is worse.
2. The estimated variance over the actual one has median 0.99 with ESS ≥ 100, 0.73 below that, and 0.27 when
   the chains disagree. The error bars are too small in the last two groups.
3. With ESS ≥ 100, 4.1% of the corrected estimates are more than two standard errors from the plain ones, and
   none more than four. Against the reference draws, 34 of 867 corrected and 30 of 867 plain estimates are more
   than two standard errors off, and none more than four. This covers 55 posteriors, not 57 (see below). The paper
   gives the figures for the 52 of them with ESS ≥ 100: 3.9% and 3.4%.
4. The median posterior takes 2.0 s for warmup, 2.0 s for sampling and 6.7 ms for each corrected coordinate. All
   3,000 chains took 14.5 CPU hours.
5. Rounding to 8 digits, CmdStan's default, lowers no gain by more than 1% in the first group.

No chain stopped with an error. There were 9,049 divergent transitions in 13 posteriors, 5,964 of them in `pilots`.
NUTS reached its largest tree depth, 10, in 81% of the transitions of `diamonds`, 54% of `accel_gp`, 32% of
`kilpisjarvi`, 14% of `pilots` and 5% of `arma11`, and almost never elsewhere. None of these draws were left out.
The posteriors with R-hat above 1.05 are `pilots`, `GLMM_Poisson`, `hmm_drive_0` and `arma11`. In `arma11` five of the
40 chains froze at starting values where the gradient is enormous.

By type of model, for the group with ESS ≥ 100: the median gain is 194,000 for the 36 linear regressions, 46 for the 9
hierarchical models and 1,100 for the 20 others. The plan did not ask for this split, and the overall median hides it.

## What the plan leaves out

- **The thresholds were easy to meet.** When we wrote them we had already seen a median gain of 19,000 in the first
  benchmark, on the same posteriors.
- **The first benchmark had no independent chains.** It cut four long chains of 10,000 draws into 40 blocks of 1,000.
- **ESS and R-hat.** ESS of a posterior is that of its worst coordinate, from batch means with batches of 250 draws over all
  chains. R-hat is the classical one, not split and not rank-normalised, over the 40 chains.

## Differences from the plan

- **Reference draws for 55 posteriors, not 57.** For `eight_schools_noncentered` and `gp_pois_regr`, posteriordb stores
  the transformed parameters (`theta` and `f`) and not the ones that Stan samples, so our script could not compare them.
- **Median gain.** The plan did not say whether the median is over posteriors or over quantiles. We report both, and the
  result holds with either.
- **ESS of a single run.** The plan did not say how to measure it. We used the rank-normalised bulk ESS of that chain
  alone. The groups in the table use batch means over all 40 chains, as in the first benchmark.
- **Gradient check.** The plan said a few draws. We compared 100 draws from every posterior with BridgeStan: all 75
  agree, with a largest relative difference of 3e-8 (`data/stan_gradient_check.txt`).
- **Quantiles.** We also solved for the quantiles themselves (`estimator/invert.jl`) in the first and last coordinate of each
  posterior. With ESS ≥ 100 the median gain is 2,618, and 3 of 381 quantiles are worse, all in `accel_gp`. The first
  version of the solver recomputed the safeguard's weights at every point, which can give the equation several
  solutions. In one chain of `accel_gp` it found a wrong one, and the variance of that quantile was five times the plain one.
  We then fixed the weights at the plain quantile and always start there. The medians did not change.
- **More checks, all added after the results.** Known answers for 30 posteriors (`exact.jl`): the mean square error falls by a median
  factor of 575,000 over 522 probabilities, and none gets worse. There is a small bias from the numerical integration
  (`grid.jl`). Fits from another chain show no bias from fitting within the chain (`bias.jl`). `ablation.jl` switches off
  parts of the method.
- **Estimator.** The runs used `estimator/est.jl` as it was in the first benchmark. After the results we made it reject draws and
  gradients that are not finite, and return the plain estimate when the safeguard's weight is zero and the correction is not a
  number. The solver now stops with an error if it finds no solution. With these
  changes both analyses give the same results as before, apart from run times.
- **Early looks.** We analysed two posteriors to test the scripts, and looked at the first ten while the others were
  still running. The rules, the estimator and the number of chains did not change after that.

## Final run, 2026-12-26

Every Stan model was compiled again with all optimizations (`stan/build.sh`: `--O1` for the Stan compiler, `STAN_CPP_OPTIMS`,
`STAN_NO_RANGE_CHECKS`, and `-O3 -march=native -mtune=native`, which uses AVX-512 on the machine we had), and all chains were
drawn again with the same seeds. Because the order of the floating-point operations changes, the chains differ from the first ones.
The 75 development posteriors and the 31 held-out ones (`heldout/PROTOCOL.md`) are now one benchmark of 106, in `posteriors.tsv`, where the
column `group` marks the held-out ones as `new`. The rules, the estimator and the number of chains are unchanged, and no chain was left out.

**The result holds.**

| Group | Posteriors | Median gain, by posterior | by quantile | Smallest, by posterior | Quantiles made worse |
|---|---|---|---|---|---|
| ESS ≥ 100 | 87 | 5,503 | 1,974 | 2.9 | 8 of 1,536 |
| ESS < 100 | 9 | 2.1 | 1.6 | 0.63 | 43 of 252 |
| R-hat > 1.05 | 10 | 1.1 | 1.1 | 0.76 | 55 of 207 |

The eight bad quantiles in the first group belong to `accel_gp` (5), `accel_splines` (2) and `gp_pois_regr` (1). The worst has 1.4
times the variance of the plain estimate. The median gain of the 64 development posteriors in this group is 22,474, and that of the
23 held-out ones 682.

The gradient check agrees for 105 of the 106 posteriors. The exception is `arma11`, with a relative difference of 1e-5 in chain 31, against the
limit of 1e-6. That chain is frozen where the log density is -5e78, and there a change of one unit in the last place of a parameter
changes the gradient by a relative 1e-3. At the points checked in the other three chains the difference is below 1e-14. Five of the 40 chains of `arma11` froze (9, 19, 30, 31 and 35), and two of `soil_incubation` (31 and 39).

## When to correct a chain

Added on 2026-12-26, after the results of the final run. The plan had one rule for single chains, an ESS of at least 100. We looked for a better one and tried the shape
k-hat of a generalised Pareto distribution fitted to the corrected values, with the thresholds 0.5, 0.7 and 1, the z-score of the difference between the two
estimates, combinations with the ESS rule, and the gain that a chain estimates for itself, with thresholds from 0.5 to 10. The paper uses the last one with the threshold 1. It was chosen
after seeing all 106 posteriors, so these results do not test it. We then applied it to the Turing chains, which cover 69 of the same posteriors. There it makes 11 of 1,251 probabilities worse,
as many as the ESS rule, against 9 and 33 of 1,788 with Stan (`estimator/diagnostic.jl`, `data/*_rules_numbers.toml`).

The ESS rule is no longer in the code or in `data/`.

A first version left the safeguard's weight out of the estimated gain. It makes 7 of 1,788 probabilities worse. The version in the paper uses the error bar that the method reports anyway.

## Second analysis, 2026-12-26

After a review of the paper and the code we ran the whole analysis again on the same chains. These are the changes:

- **The rule for when to correct a chain** has two additions: a lower limit for the variance of the plain estimate, for points in the tails with few draws on one side, and a second condition, that the two
  estimates are less than five plain standard errors apart. The second is for posteriors with very heavy tails, such as a Cauchy distribution (`estimator/limits.jl`); in the benchmark it alone rejects 5 of 71 thousand estimates.
- **Coordinates without information.** The gain of raw effects whose posterior is their normal prior is without meaning, because the exact answer is known beforehand. Five such coordinates are left out (`informed` in `est_worker.jl`).
  They were behind the gains of 10^13 in the earlier tables.
- **Numerical protection.** A column of zeros no longer makes the ridge regression fail, and the solver for quantiles returns the plain quantile if all weights are zero.
- **Counts.** A probability counts as worse if its variance is larger at all. Before, some counts allowed 0.1%.
- **New files.** `stan_targets.tsv` (standard deviations between groups, other levels), `limits.tsv` (independent draws from posteriors with heavy tails), short runs with the rule in `stan_draws.tsv`, bias from fitting at a low ESS in
  `stan_bias.tsv`, coverage of the error bars in `stan_rules_numbers.toml`, two more posteriors with known answers, and the rank-normalised R-hat.
- **Tests that a second review asked for.** The effects of the groups in six non-centred models (`effects.jl`), where the benchmark's own coordinates are the standardised effects; a normal approximation with corrected mean and
  variance as a competitor (`normal.jl`); and the error bars of the end points, also for averages of four chains (`quantile_error.jl`). The paper reports all three.
- **The gradient check** now takes five draws from every chain instead of 100 from some of them. It finds disagreements above 1e-6 only in the five frozen chains of `arma11`.

**The result holds.**

| Group | Posteriors | Median gain, by posterior | by quantile | Smallest, by posterior | Quantiles made worse |
|---|---|---|---|---|---|
| ESS ≥ 100 | 87 | 3,103 | 1,871 | 2.9 | 8 of 1,521 |
| ESS < 100 | 9 | 2.1 | 1.6 | 0.63 | 43 of 252 |
| R-hat > 1.05 | 10 | 1.1 | 1.1 | 0.76 | 57 of 207 |

The median by posterior fell from 5,503 to 3,103, although only two posteriors changed. One of them, `radon_variable_slope_noncentered`, had a gain of 9,717 because of the coordinates without information and now has 30. That
moves the median by one place in the list, and its neighbours there differ by almost a factor of two. A bootstrap over the 34 groups of related data in `families.tsv` puts it between 320 and 110,000 (95%).

The rule makes 10 of 1,773 probabilities worse on the 96 posteriors with R-hat of at most 1.05, instead of 51. The rule of the plan, an ESS of at least 100 in the chain itself, makes 35 of them worse (a count that is not in `data/`).
