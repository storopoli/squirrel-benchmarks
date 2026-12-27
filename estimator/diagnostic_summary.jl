# Compares rules for when to correct a chain, from the output of diagnostic.jl. The plain estimate is kept in chains where a rule says no.
# always: correct every chain. gain: the rule of the paper, which corrects if the estimated gain (with the floor for the plain variance)
# is above 1 and the two estimates are within 5 standard errors; gain_half and gain_2 put the limit at 0.5 and 2, and gain_only leaves out
# the distance and the floor. khat_05, khat_07: k̂ below that value.
# usage: julia diagnostic_summary.jl <prefix of the parts> <by_posterior.tsv> <out.tsv> <out_numbers.toml>
# <out.tsv> has one row per posterior, coordinate and level, with medians over the chains of k̂ and of the estimated gain.
using Statistics, Printf
const PRE, BY, OUT, TOML = ARGS
function table(f); L = split.(eachline(f), '\t'); [Dict(zip(L[1], r)) for r in L[2:end]]; end
num(x) = parse(Float64, x); part(p) = [split(l, '\t') for f in readdir(dirname(PRE); join = true) if occursin(p, f) for l in eachline(f)]
group = Dict(r["posterior"] => r["group"] for r in table(BY))
rows = part(basename(PRE) * "."); P = Dict{NTuple{3,String},Vector{Vector{Float64}}}(); Q = empty(P)
for r in rows
    push!(get!(r[1] == "p" ? P : Q, (r[2], r[3], r[4]), []), num.(r[6:end]))
end
# In P: plain, corrected, k̂, gain, floored gain, distance, standard errors of the plain and of the corrected estimate. In Q: plain, corrected, by the rule, gain. A comparison with NaN is false, so frozen chains keep the plain estimate.
const RULES = ["always" => r -> true, "gain" => r -> r[5] > 1 && r[6] < 5, "gain_half" => r -> r[5] > 0.5 && r[6] < 5, "gain_2" => r -> r[5] > 2 && r[6] < 5, "gain_only" => r -> r[4] > 1,
    "khat_05" => r -> r[3] < 0.5, "khat_07" => r -> r[3] < 0.7]
kept(R, rule) = [rule(r) ? r[2] : r[1] for r in R]
function mse(R, rule); d = kept(R, rule) .- first.(R); var(kept(R, rule)) + max(0, mean(d)^2 - var(d) / length(d)); end       # bias against the plain estimates
# How often a nominal 95% interval of one chain misses the average over the other chains, in percent, for the plain estimate, the corrected one and the rule.
others(v) = (sum(v) .- v) ./ (length(v) - 1); misses(e, se) = 100mean(abs.(e .- others(e)) .> 1.96 .* se)
function shift(R, rule); d = kept(R, rule) .- first.(R); s = std(d); (; z = s > 0 ? mean(d) / (s / sqrt(length(d))) : 0.0, sd = abs(mean(d)) / std(first.(R))); end    # mean difference from the plain estimate
D = map(sort(collect(P))) do (id, R)
    v = Dict(n => var(kept(R, f)) for (n, f) in RULES); u = Dict(n => mean(f.(R)) for (n, f) in RULES)
    f = last(RULES[2]); miss = (; plain = misses(first.(R), getindex.(R, 7)), always = misses(getindex.(R, 2), getindex.(R, 8)), gain = misses(kept(R, f), [f(r) ? r[8] : r[7] for r in R]))
    (; id, miss, shift = Dict(n => shift(R, f) for (n, f) in RULES), est = Dict(n => mean((f(r) ? r[8] : r[7])^2 for r in R) / v[n] for (n, f) in RULES), g = group[id[1]], plain = var(first.(R)), v, u, mse = Dict(n => mse(R, f) for (n, f) in RULES), k = median(r[3] for r in R), e = median(isnan(r[5]) ? 1.0 : r[5] for r in R))
end
open(OUT, "w") do io
    println(io, "posterior\tcoordinate\tlevel\tgroup\tkhat\testimated_gain\tgain\tvar_plain\tvar_always\tvar_gain\tused_gain")
    for d in D; @printf(io, "%s\t%s\t%s\t%s\t%.3f\t%.4g\t%.4g\t%.8g\t%.8g\t%.8g\t%.3f\n", d.id..., d.g, d.k, d.e, d.plain / d.v["always"], d.plain, d.v["always"], d.v["gain"], d.u["gain"]); end
end
open(TOML, "w") do io
    put(k, x) = println(io, k, " = ", x isa Integer ? x : @sprintf("%.5g", x)); worse(v, p) = v > p
    for (set, gs) in ("agree" => ("good", "low"), "good" => ("good",), "low" => ("low",), "mixed" => ("mixed",))
        S = [d for d in D if d.g in gs]; isempty(S) && continue; put("$(set)_probabilities", length(S)); put("$(set)_posteriors", length(unique(d.id[1] for d in S)))
        for n in first.(RULES)
            G = [d.plain / d.v[n] for d in S]; put("$(set)_$(n)_used", 100mean(d.u[n] for d in S)); put("$(set)_$(n)_worse", count(d -> worse(d.v[n], d.plain), S))
            put("$(set)_$(n)_worst", 1 / minimum(filter(!isnan, G))); put("$(set)_$(n)_median", median(filter(!isnan, G))); put("$(set)_$(n)_geomean", exp(mean(log.(filter(x -> 0 < x < Inf, G)))))
            put("$(set)_$(n)_mse_worse", count(d -> worse(d.mse[n], d.plain), S))
        end
        for n in ("always", "gain"); put("$(set)_$(n)_shift_over2", 100mean(abs(d.shift[n].z) > 2 for d in S)); put("$(set)_$(n)_shift_sd", median(d.shift[n].sd for d in S)); put("$(set)_$(n)_shift_largest", maximum(d.shift[n].sd for d in S)); put("$(set)_$(n)_est_over_actual", median(filter(isfinite, [d.est[n] for d in S]))); end
        for n in (:plain, :always, :gain); put("$(set)_$(n)_misses", mean(getfield(d.miss, n) for d in S)); end
        # end points of 90% intervals
        V = [(var(getindex.(R, 1)), var(getindex.(R, 2)), var(getindex.(R, 3))) for (id, R) in Q if group[id[1]] in gs && id[3] != "0.50"]; put("$(set)_ends", length(V))
        put("$(set)_ends_always_worse", count(v -> worse(v[2], v[1]), V)); put("$(set)_ends_always_worst", maximum(v[2] / v[1] for v in V)); put("$(set)_ends_always_median", median(v[1] / v[2] for v in V))
        put("$(set)_far", count(r -> r[5] > 1 && !(r[6] < 5), r for (id, R) in P if group[id[1]] in gs for r in R)); put("$(set)_chains", sum(length(R) for (id, R) in P if group[id[1]] in gs))
        put("$(set)_ends_gain_worse", count(v -> worse(v[3], v[1]), V)); put("$(set)_ends_gain_worst", maximum(v[3] / v[1] for v in V)); put("$(set)_ends_gain_median", median(v[1] / v[3] for v in V))
    end
end
