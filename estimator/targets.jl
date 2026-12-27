# Gains for targets that the main benchmark leaves out, on its chains: the standard deviations between groups in the hierarchical models, and
# the 0.5%, 2.5%, 97.5% and 99.5% levels in the first and the last coordinate. Only for the posteriors where NUTS mixes well.
# Columns: "scale" or "level", posterior, coordinate, level, variance of the plain and of the corrected estimate of P(x_j ≤ q), gain. The point q is
# the quantile of all chains together, as in est_worker.jl.
# usage: julia targets.jl <draws dir> <dump dir> <by_posterior.tsv> <out.tsv> <chains> <part> <parts>
include("est.jl"); using .Est, Serialization, Statistics, Printf, LinearAlgebra; BLAS.set_num_threads(1)
const DR, DU, BYP, OUT = ARGS[1:4]; const NCH, PART, PARTS = parse.(Int, ARGS[5:7])
# The logarithms (for sd_alpha and sigma in GLMM1 and Mtbh the logits) of the standard deviations of group effects, by their place in the
# Stan program. sigmasq of surgical_model is a variance.
const SCALES = Dict("GLMM_data-GLMM1_model" => [237], "eight_schools-eight_schools_noncentered" => [10], "rats_data-rats_model" => [64, 65],
    "radon_mn-radon_variable_intercept_noncentered" => [88], "loss_curves-losscurve_sislob" => [14], "radon_mn-radon_partially_pooled_noncentered" => [87],
    "radon_mn-radon_variable_intercept_centered" => [88], "radon_mn-radon_partially_pooled_centered" => [87],
    "radon_mn-radon_hierarchical_intercept_noncentered" => [89], "dogs-dogs_nonhierarchical" => [3, 4], "Mtbh_data-Mtbh_model" => [8],
    "surgical_data-surgical_model" => [2], "radon_mn-radon_variable_intercept_slope_noncentered" => [2, 3], "radon_mn-radon_variable_slope_noncentered" => [88],
    "mcycle_splines-accel_splines" => [41, 82])
const TAILS = (0.005, 0.025, 0.05, 0.95, 0.975, 0.995)
rows = split.(eachline(BYP), '\t'); good = [String(r[1]) for r in rows if r[end] == "good"]
@assert Set(keys(SCALES)) == Set(r[1] for r in rows if r[end] == "good" && r[2] == "hierarchical")
open(OUT, "w") do io
    for (i, n) in enumerate(good)
        i % PARTS == PART || continue; ch = [deserialize(joinpath(DR, "$n.$c.jls")) for c in 1:NCH if isfile(joinpath(DR, "$n.$c.jls"))]; d = size(ch[1].Q, 1)
        for (kind, js, levels) in (("scale", get(SCALES, n, Int[]), (0.05, 0.5, 0.95)), ("level", unique([1, d]), TAILS)), j in js
            x = reduce(vcat, c.Q[j, :] for c in ch); qs = [quantile(x, p) for p in levels]; E = [Est.estimate(c.Q, c.G, j, (), qs)[[1, 3]] for c in ch]
            for (k, p) in enumerate(levels); a, b = (var(e[m][k] for e in E) for m in 1:2); @printf(io, "%s\t%s\t%d\t%.3f\t%.6g\t%.6g\t%.6g\n", kind, n, j, p, a, b, a / b); end
        end
        flush(io)
    end
end
