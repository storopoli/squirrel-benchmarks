# SQUIRREL: posterior quantiles and credible intervals from the gradients that Hamiltonian Monte Carlo already computes

Benchmarks, data and Lean proofs for the paper of the same name.

Hamiltonian Monte Carlo (HMC) and NUTS compute the gradient of the log density at every draw and then throw it away. SQUIRREL
(score-corrected quantiles and intervals by reusing recorded log-density gradients) keeps those
gradients and uses them after the run to correct posterior quantiles. You don't change the sampler, and
you don't compute any new gradients.

## Results

The benchmark has 106 posteriors from posteriordb. We used 75 of them while we developed the method, and the other 31 played no part in the development of the correction. The rule for when to use it was chosen after seeing all 106.
On each we ran 40 independent chains of 1,000 draws with Stan at its default settings. The gain is the variance of the plain estimate over
those chains divided by the variance of the corrected one. At a gain of 100, the plain estimate would need 100 times as many draws for the same precision.

NUTS mixes well on 87 of the 106, with an effective sample size (ESS) of at least 100 per 1,000 draws in the worst coordinate. The gains
depend on the type of model, so look at the row for yours:

| | Posteriors | Gain, probabilities | Made worse | Gain, end points | Standard error, plain | corrected |
|---|---|---|---|---|---|---|
| **Mixes well, used in development** | | | | | | |
| linear regressions | 36 | 180,000 | 0 of 645 | 3,900 | 0.087 | 0.0014 |
| hierarchical | 9 | 29 | 0 of 255 | 27 | 0.076 | 0.0134 |
| other | 19 | 1,200 | 6 of 216 | 640 | 0.093 | 0.0039 |
| **Mixes well, not used in development** | | | | | | |
| linear regressions | 1 | 250 | 0 of 30 | 150 | 0.074 | 0.0101 |
| hierarchical | 6 | 40 | 2 of 180 | 19 | 0.080 | 0.0175 |
| other | 16 | 2,200 | 0 of 195 | 4,200 | 0.086 | 0.0011 |
| **All that mix well** | 87 | 3,100 | 8 of 1,521 | 1,500 | 0.086 | 0.0022 |
| **Mixes poorly** | | | | | | |
| ESS below 100 | 9 | 2.1 | 43 of 252 | 2.0 | 0.101 | 0.0697 |
| chains disagree (R-hat > 1.05) | 10 | 1.1 | 57 of 207 | 1.0 | 0.603 | 0.4933 |

*Probabilities* are P(x ≤ q) at the 5%, 50% and 95% levels, for up to 10 coordinates of each posterior. The table has the median over posteriors, where the gain
of a posterior is the geometric mean over its probabilities. *End points* are those of 90% credible intervals, for the first and the last coordinate. The table has medians
over end points, with standard errors in posterior standard deviations.

One of the posteriors that mix well, `dogs_log`, has a density with a jump, and its corrected estimates are biased. A small variance does not show that.

The repository also has 69 of the posteriors written in Turing, with the same settings as Stan (1,000 warmup iterations, target acceptance rate 0.8). On the
61 that mix well with both, the median gain is 31,000 with Stan and 32,000 with Turing. The paper uses the Turing chains only to compare the rules for when to correct a chain.

Stein reweighting and thinning use the same draws and gradients. We compared eight versions on all 106 posteriors. On the 87 that mix well the best
version has a median gain in mean square error of 3.4, and SQUIRREL is better than all eight in all but one of the posteriors.

Apart from parts of our own method, the strongest competitor that we tried corrects the mean and the variance with quadratic control variates and reads the probability off a normal distribution. On the 72 posteriors with few enough
parameters for it, its median gain in mean square error is 360, against 17,000 for SQUIRREL. For the 37 of them that are not linear regressions it is 17, against 1,500.

Some things to know before you use it:

- On a chain that mixes poorly the correction can do harm. In the worst case it made the variance 16 times larger. `squirrel` and `squirrel_probability` below therefore
  use it only if the variance that the chain estimates for it is smaller than that of the plain estimate and the two estimates are less than five plain standard errors apart. On the 96 posteriors with an R-hat of
  at most 1.05, this makes 10 of 1,773 probabilities worse, by at most a factor of 1.2, instead of 51.
  It doesn't help if the chains disagree, so check R-hat first.
- The log density has to be continuous on the unconstrained scale. If it has a jump, the corrected
  answer is wrong, and neither its error bar nor the rule will tell you.
- In a hierarchical model with few groups, use the non-centred form. In the centred one the gradients can have such heavy tails that the correction fails even with
  independent draws, and only the rule limits the damage (`data/limits.tsv`). The standard deviations between groups gain little in either form (`data/stan_targets.tsv`).
- In a non-centred model Stan samples standardised effects η, and the gains in the table are for these. The effects θ = μ + τη can be corrected as well, after a change of
  coordinates (`estimator/effects.jl`), but gain less: a median of 2.8 with the rule, against 39 for η.
- For posterior means, quadratic control variates have a larger median gain (34,000 against 3,900), although
  ours is better for 197 of 362 coordinates.

## Use it on your own draws

```julia
include("estimator/est.jl")

# X, G: d × n matrices with the draws and the gradients of the log density,
# both on the unconstrained scale. j: the coordinate. qs: where to evaluate the CDF.
plain, _, corrected, variance = Est.estimate(X, G, j, (), qs)
```

`corrected[k]` estimates P(xⱼ ≤ qs[k]) and `variance[k]` is its Monte Carlo variance. To let the chain decide whether to use the correction, and to get quantiles:

```julia
include("estimator/invert.jl"); using Statistics
x = X[j, :]
H = halves(X, G, j)                                     # fits the correction, a few milliseconds
lower = squirrel(H, 0.05, x)                            # end points of a 90% interval
upper = squirrel(H, 0.95, x)
P = squirrel_probability(H, q)                          # P(xⱼ ≤ q)
```

`compare(H, q)` returns both estimates of P(xⱼ ≤ q), their standard errors and the two numbers that the rule looks at.

With n draws of d parameters this takes O(nd²) operations for each coordinate, about 3 ms for the median posterior on our computer. Correct each chain by itself and
average the results.

CmdStan writes the gradients when you run it with `diagnostic_file=...`; they are the `g_` columns. In
Turing you can read them from `state.z.ℓπ.gradient` in a callback, as `turing/worker.jl` does. Watch the
sign: both store *minus* the gradient, and `G` has to be the gradient itself. Check it once: `mean((X .- mean(X; dims = 2)) .* G)` is close to −1 with the
right sign and to +1 with the wrong one. With the wrong sign the safeguard switches the correction off on most posteriors, but not on all.

## Reproduce the benchmarks

You need Julia 1.13 (we used 1.13.5), Python 3 and Bash, and CmdStan 2.40.0 for the Stan part. BridgeStan 2.9.0 is optional. It
is used to check gradients and the Turing ports, to convert the reference draws, and for the first benchmark. Without it the
gradient checks and the comparison with the reference draws are missing from the results, and `diff` below reports that.

```sh
python3 fetch.py work                                    # Stan programs, data, reference draws (posteriordb, pinned commit)
CMDSTAN=... BRIDGESTAN=... stan/build.sh work 4          # each compile takes up to 2 GB of memory
julia --project=turing -e 'using Pkg; Pkg.instantiate()'
./run.sh stan work 4                                     # 4 parallel workers
./paper.sh work 4                                        # known answers, bias, parts of the method switched off, rules for when to correct, short runs, growing data, timing
./stein.sh work 4                                        # Stein reweighting and thinning; after paper.sh, which empties work/paper
CMDSTAN=... ./slow.sh work 4                             # two slower posteriors, about 70 minutes
./run.sh turing work 2                                   # optional; each worker takes about 1.5 GB of memory
julia --project=turing turing/verify.jl posteriors.tsv work/data 0 1 work/bridgestan   # ports against Stan
./turing.sh work                                         # Stan against Turing; writes to work/paper too
diff -r data work/paper                                  # only timings should differ
```

`stan/build.sh` compiles CmdStan and the Stan programs with all documented optimisations, for the processor it runs on (`STAN_CPP_OPTIMS`, `STAN_NO_RANGE_CHECKS`, `--O1`,
`-march=native`). We ran everything on a virtual machine with four cores of an Intel Xeon with AVX-512, and g++ 13.3.0. Another processor or compiler rounds differently, and Stan's chains
then differ from ours, so expect small differences in all results.

`julia estimator/latex_numbers.jl <paper folder>` writes the numbers in the paper from `data/`.

Sampling takes about 4 CPU hours with Stan and 8 with Turing, and the analysis about two, mostly for the Stein methods. The scripts write to `work/` and
never to `data/`. If you stop a run, start it again with the same command and it continues. If a posterior could not be
analysed, the script names it and exits with an error.

Some files are copied from `data/` instead of computed, so for these `diff` proves nothing: `families.tsv`, `heldout_families.tsv`, `heldout_pilot.tsv`, the five tables of the
first benchmark, which `first/run.sh` makes, and `turing_port_check.txt`, which is what `turing/verify.jl` prints.

To try a few posteriors first, pass a number of chains and a shorter list, for example `./run.sh stan work 2 4 small.tsv`. The list
has the format of `posteriors.tsv` (posterior, Stan program, group, separated by tabs), so `head -n 3 posteriors.tsv >small.tsv` will do.
`python3 fetch.py work small.tsv` downloads only the posteriors on the list, and `stan/build.sh` compiles the programs that it finds in `work/models`.
Runs with another number of chains than 40 go to a folder of their own, such as `work/stan-4`.

`first/run.sh work 6` repeats the first benchmark, which we used to develop the method. It has its own NUTS and
no independent chains: it cuts four long chains of 10,000 draws into 40 blocks. With Julia 1.13.5 it gives other chains than the published tables for most posteriors, and gains of the same order
of magnitude. We don't know why. The paper uses nothing from it.

## Layout

| Path | What it is |
|---|---|
| `posteriors.tsv` | The 106 posteriors, their Stan programs and their group (explained below) |
| `fetch.py` | Downloads the Stan programs, data and reference draws |
| `run.sh` | Sampling and analysis for one sampler |
| `paper.sh`, `stein.sh` | The rest of the numbers in the paper |
| `slow.sh` | Two posteriors that were too slow for the benchmark |
| `turing.sh` | Known answers with Turing, and Stan against Turing |
| `estimator/est.jl` | The method |
| `estimator/invert.jl`, `interval_time.jl` | Solves for the quantiles themselves, and times it |
| `estimator/est_worker.jl` | Plain, corrected and zero-variance estimates for every chain |
| `estimator/refdraws.jl` | Converts the reference draws of posteriordb to the unconstrained scale |
| `estimator/check.jl` | ESS, R-hat, comparison with reference draws, timing |
| `estimator/summary.jl` | Writes the tables and numbers for one sampler |
| `estimator/exact.jl`, `grid.jl` | 32 posteriors with known answers, and the same with a finer grid |
| `estimator/bias.jl` | Fits from another chain, to look for bias from fitting within the chain |
| `estimator/ablation.jl` | Parts of the method switched off |
| `estimator/diagnostic.jl`, `diagnostic_summary.jl` | Rules for when to correct a chain: the one in the paper, others, and Pareto k-hat |
| `estimator/targets.jl` | Standard deviations between groups, and levels from 0.5% to 99.5% |
| `estimator/effects.jl` | Effects of the groups in non-centred models, by a change of coordinates after the run |
| `estimator/normal.jl` | A competitor: a normal approximation with corrected mean and variance |
| `estimator/quantile_error.jl` | Error bars of the end points of intervals |
| `estimator/limits.jl` | Independent draws from posteriors with heavy tails |
| `estimator/compare.jl` | Stan against Turing, and checks of two outliers |
| `estimator/scaling.jl`, `draws.jl` | Growing data, and short runs |
| `estimator/illustration.jl` | Plain and corrected values of single draws, for a figure |
| `estimator/equivalence.jl` | The link to Purohit et al. (2019) |
| `estimator/stein.jl`, `test_stein.jl` | Weights and thinning by the kernel Stein discrepancy, and checks of them |
| `estimator/stein_worker.jl`, `stein_summary.jl` | Apply them to the chains of a finished run, and write the tables |
| `estimator/heldout_exact.jl` | Exact answers for `dogs_log` and `Survey_model` |
| `estimator/latex_numbers.jl` | Writes the numbers and figure data that the paper reads |
| `estimator/extra.jl`, `figdata.jl` | Numbers and figure data for the paper |
| `estimator/nuts.jl` | The NUTS used in the first benchmark |
| `stan/`, `turing/` | Workers and gradient checks. Each `PROTOCOL.md` has the plan, written before we saw any result, the outcome, and what was done differently. The repository starts with a single commit, so its history does not show the order |
| `heldout/PROTOCOL.md` | The same for the posteriors that were not used in development and for the Stein methods |
| `turing/models.jl` | 60 of the 97 Stan programs, written in Turing |
| `first/` | The first benchmark |
| `data/` | Results |
| `lean/` | Lean 4 proofs of the numbered statements in the paper, with a list of what is not proved |
| `LICENSE`, `THIRD_PARTY.md` | Licences |

## Results files

`<sampler>` is `stan` or `turing`.

| File in `data/` | What it has |
|---|---|
| `<sampler>_all.tsv` | One row per posterior, coordinate and functional |
| `<sampler>_by_posterior.tsv` | One row per posterior |
| `<sampler>_quantiles.tsv` | Spread of the quantiles themselves, plain and corrected |
| `<sampler>_check.tsv` | ESS, R-hat, tree depth, timing and the comparison with reference draws |
| `<sampler>_rules.tsv` | Variance of each probability if a chain is corrected always or by the rule of the paper, and the medians over chains of k-hat and of the estimated gain |
| `<sampler>_exact.tsv` | Both estimates against exact answers |
| `<sampler>_gradient_check.txt` | Stored gradients against BridgeStan |
| `stan_bias.tsv`, `stan_ablation.tsv`, `stan_grid.tsv` | Output of the scripts of the same names |
| `*_numbers.toml`, `interval_time.toml` | The numbers that the paper reads |
| `families.tsv` | Our sorting of the posteriors into linear regressions, hierarchical and other models, and into groups of the same or related data |
| `turing_port_check.txt` | Each Turing model against its Stan program |
| `main.tsv`, `hard.tsv`, `holdout.tsv`, `by_posterior.tsv` | The first benchmark |
| `main_200draws.tsv` | The same as `main.tsv`, with 60 blocks of 200 draws |
| `heldout_exact.tsv` | Both estimates against exact answers, for `dogs_log` and `Survey_model` |
| `heldout_families.tsv`, `heldout_pilot.tsv` | The 40 candidates outside the development set, with their type of model and the run time of one trial chain |
| `stein_{quantiles,ends,exact}.tsv` | SQUIRREL and the Stein methods for each probability, for the end points of intervals, and against known answers |
| `stein_by_posterior.tsv` | One row per posterior |
| `stan_targets.tsv` | Gains for standard deviations between groups (`scale`), and for other levels in the first and the last coordinate (`level`) |
| `stan_effects.tsv` | Gains for the standardised effects of groups and for the effects themselves, in six non-centred models |
| `stan_normal.tsv` | Gains in mean square error of the normal approximation, around the mean of the corrected estimates, next to those of SQUIRREL |
| `stan_end_errors.tsv` | End points of 90% intervals: estimated over actual variance, and how often nominal 95% intervals miss the mean of the other chains, in percent. `missed_four` is for averages of four chains |
| `limits.tsv` | Heavy tails: gains in mean square error with independent draws, corrected in every run and by the rule, and the share of runs that only the second condition of the rule rejects |
| `slow_*.tsv` | Two posteriors that were too slow for the benchmark, in the format of the `stan_*` files |
| `scaling.tsv`, `stan_draws.tsv` | Growing data, and the precision of end points after 100, 200, 500 and 1,000 draws: plain, corrected in every chain (`corrected_sd`) and by the rule (`rule_sd`) |
| `illustration_{typical,hard}.tsv` | Plain and corrected values of single draws |
| `machine.toml` | Processor, compiler and Julia version |
| `fig_typical.tsv`, `fig_hard.tsv` | The two examples in the figure of credible intervals. No header: posterior, coordinate, level, chain, plain and corrected quantile |

Columns that need an explanation:

| Column | Meaning |
|---|---|
| `coordinate` | Index of the parameter in Stan's order, on the unconstrained scale |
| `functional`, `level` | `q05`, `q50` and `q95` are P(x ≤ q) with q at that quantile of all chains together. `mean` and `var` are the posterior mean and variance. `stan_grid.tsv` writes the three levels as 1, 2 and 3 |
| `var_plain` | Variance of the plain estimate over the chains |
| `vr_guarded` | The gain. `vr_corrected` is the gain without the safeguard, `vr_zv1` and `vr_zv2` are those of linear and quadratic zero-variance control variates (`NaN` where there are too many parameters for the quadratic ones) |
| `z_corrected`, `z_guarded` | Mean difference from the plain estimate, divided by its standard error |
| `est_over_actual_var` | Variance that the method reports, divided by the actual one over the chains |
| `group` | `good`: ESS of at least 100. `low`: ESS below 100. `mixed`: the chains disagree, with an R-hat above 1.05 |
| `ess_pooled` | ESS of the worst coordinate per 1,000 draws, from all chains together. It defines the groups |
| `maxtree` | Number of transitions that reached tree depth 10 |
| `khat`, `estimated_gain`, `used_gain` | In `<sampler>_rules.tsv`: Pareto k-hat of the corrected values, the gain that a chain estimates for itself (medians over the chains), and the share of chains that the rule corrects |
| `rhat`, `rhat_rank` | The classical R-hat, and the rank-normalised split R-hat of Vehtari et al. (2021), each the largest over the coordinates |
| `plain_sd`, `corrected_sd` | In `<sampler>_quantiles.tsv`, spread of the quantile over the chains, in posterior standard deviations |

R-hat in the groups is the classical one, without the factor (n − 1)/n, which changes it by 0.0005 here.

The groups in `posteriors.tsv` come from the first benchmark: `main` has the 57 posteriors with reference draws in posteriordb,
`hard` has 10 that are difficult to sample, which we used to improve the safeguard, and `holdout` has 8 that we ran once the
method was fixed. Together these are the 75 used in development. `new` has the 31 that were not.

The raw draws are not here because they take about 3 GB. The seeds are fixed, so you can regenerate them.

## Licence

Our code, results and proofs are under the [MIT licence](LICENSE). The posteriors come from
[posteriordb](https://github.com/stan-dev/posteriordb). Its BSD 3-Clause licence also applies to `turing/models.jl`,
`estimator/exact.jl` and `estimator/heldout_exact.jl`, which are derived from its Stan programs; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
