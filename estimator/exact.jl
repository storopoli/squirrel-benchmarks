# Known answers. Two families of posteriors in the benchmark have marginal distributions in closed form: coins with
# uniform priors (Beta) and normal linear regressions with flat priors on (β, σ), where β has Student's t marginals
# and SSE/σ² has a χ² distribution, both with n - k - 1 degrees of freedom. For a hierarchical model, the non-centred eight schools,
# they take a one-dimensional quadrature. Compares the estimates of the benchmark with them, at the benchmark's own points q, and the
# corrected quantiles of invert.jl with the exact ones.
# Columns: ..., exact probability, bias and sd over the chains of both estimates, ratios of variances and of mean squares.
# The design matrices follow Stan programs from posteriordb, Copyright (c) 2011-2024, Stan Developers and their Assignees,
# BSD 3-Clause licence (THIRD_PARTY.md in the benchmark repository).
# usage: julia --project=../turing exact.jl <dump dir> <inversion dir> <data dir> <index.tsv> <out.tsv> <out.toml>
using Serialization, Statistics, Printf, LinearAlgebra, JSON, Turing.Distributions
centre(v) = v .- mean(v); one1(v) = ones(length(v))
"Response and design matrix, as in the Stan program; nothing if the posterior has no closed form."
function design(model, D)
    v(k) = Float64.(D[k]); y(k, f = identity) = f.(v(k)); L(k) = log.(v(k))
    model == "earn_height" && return y("earn"), [one1(v("earn")) v("height")]
    model == "log10earn_height" && return y("earn", log10), [one1(v("earn")) v("height")]
    model == "logearn_height" && return L("earn"), [one1(v("earn")) v("height")]
    model == "logearn_height_male" && return L("earn"), [one1(v("earn")) v("height") v("male")]
    model == "logearn_logheight_male" && return L("earn"), [one1(v("earn")) L("height") v("male")]
    model == "logearn_interaction" && return L("earn"), [one1(v("earn")) v("height") v("male") v("height") .* v("male")]
    if model == "logearn_interaction_z"; h = centre(v("height")) ./ std(v("height")); return L("earn"), [one1(h) h v("male") h .* v("male")]; end
    if model in ("kidscore_interaction_c", "kidscore_interaction_c2", "kidscore_interaction_z")
        a, b = v("mom_hs"), v("mom_iq")
        a, b = endswith(model, "c2") ? (a .- 0.5, b .- 100) : endswith(model, "z") ? (centre(a) ./ 2std(a), centre(b) ./ 2std(b)) : (centre(a), centre(b))
        return y("kid_score"), [one1(a) a b a .* b]
    end
    if model == "kidscore_mom_work"; w = v("mom_work"); return y("kid_score"), [one1(w) w .== 2 w .== 3 w .== 4]; end
    if model == "nes"; a = v("age_discrete"); return y("partyid7"), [one1(a) v("real_ideo") v("race_adj") a .== 2 a .== 3 a .== 4 v("educ1") v("gender") v("income")]; end
    model == "sesame_one_pred_a" && return y("watched"), [one1(v("watched")) v("encouraged")]
    model == "mesquite" && return y("weight"), [one1(v("weight")) v("diam1") v("diam2") v("canopy_height") v("total_height") v("density") v("group")]
    startswith(model, "logmesquite") || return nothing
    model == "logmesquite" && return L("weight"), [one1(v("weight")) L("diam1") L("diam2") L("canopy_height") L("total_height") L("density") v("group")]
    vol, area, shape = L("diam1") .+ L("diam2") .+ L("canopy_height"), L("diam1") .+ L("diam2"), L("diam1") .- L("diam2"); o = one1(vol)
    model == "logmesquite_logvolume" && return L("weight"), [o vol]
    model == "logmesquite_logva" && return L("weight"), [o vol area v("group")]
    model == "logmesquite_logvas" && return L("weight"), [o vol area shape L("total_height") L("density") v("group")]
    model == "logmesquite_logvash" && return L("weight"), [o vol area shape L("total_height") v("group")]
end
"""Marginal distributions of the eight schools model θ_i = μ + τη_i, y_i ~ N(θ_i, σ_i²), η_i ~ N(0, 1), μ ~ N(0, 5²), τ ~ Cauchy⁺(0, 5), for the
coordinates η_1, ..., η_8, μ and log τ. Given τ, all but τ are normal; the average over log τ is the trapezoid rule on a fine grid."""
function eight_schools(D)
    y, v = Float64.(D["y"]), Float64.(D["sigma"]) .^ 2; U = range(-25, 12; length = 20001); L = zeros(length(U)); M = zeros(9, length(U)); V = zeros(9, length(U))
    for (i, u) in enumerate(U)
        τ = exp(u); w = v .+ τ^2; Vμ = 1 / (1 / 25 + sum(1 ./ w)); m = Vμ * sum(y ./ w); L[i] = u - log1p((τ / 5)^2) - sum(log, w) / 2 + log(Vμ) / 2 + m^2 / 2Vμ - sum(y .^ 2 ./ w) / 2
        M[:, i] = [τ .* (y .- m) ./ w; m]; V[:, i] = [v ./ w .+ (τ ./ w) .^ 2 .* Vμ; Vμ]
    end
    W = exp.(L .- maximum(L)); W ./= sum(W); C = cumsum(W) .- W ./ 2
    function (j, q)
        j <= 9 && return sum(W[i] * cdf(Normal(M[j, i], sqrt(V[j, i])), q) for i in eachindex(W))
        t = (q - first(U)) / step(U); i = floor(Int, t) + 1; C[i] + (t - i + 1) * (C[i+1] - C[i])
    end
end
"P(x_j ≤ q) on the unconstrained scale, as a function of (j, q); nothing if unknown."
function exactcdf(model, D)
    logistic(q) = 1 / (1 + exp(-q)); coin(k, n) = Beta(1 + k, 1 + n - k)
    model == "Rate_1_model" && return (j, q) -> cdf(coin(D["k"], D["n"]), logistic(q))
    model == "Rate_2_model" && return (j, q) -> cdf(coin(D["k$j"], D["n$j"]), logistic(q))
    model in ("Rate_3_model", "Rate_5_model") && return (j, q) -> cdf(coin(D["k1"] + D["k2"], D["n1"] + D["n2"]), logistic(q))
    model == "Rate_4_model" && return (j, q) -> cdf(j == 1 ? coin(D["k"], D["n"]) : Uniform(), logistic(q))
    model == "eight_schools_noncentered" && return eight_schools(D)
    r = design(model, D); r === nothing && return nothing
    y, X = r; k = size(X, 2); ν = length(y) - k - 1; Q = qr(Matrix{Float64}(X)); b = Q \ y; sse = sum(abs2, y - X * b); Ri = inv(UpperTriangular(Q.R)); s = [sqrt(sse / ν * sum(abs2, Ri[i, :])) for i in 1:k]
    (j, q) -> j <= k ? cdf(TDist(ν), (q - b[j]) / s[j]) : ccdf(Chisq(ν), sse / exp(2q))
end
"The q with F(q) = p, by bisection from an interval that contains it."
function invert(F, p, a, b); while F(a) > p; a -= b - a; end; while F(b) < p; b += b - a; end; for _ in 1:60; m = (a + b) / 2; F(m) < p ? (a = m) : (b = m); end; (a + b) / 2; end
if abspath(PROGRAM_FILE) == @__FILE__            # so that other scripts can include the functions
const DU, INV, DATA, IDX, OUT, NUM = ARGS; rows = []; ends = []; I = Dict{Tuple{String,Int},Vector{Vector{SubString{String}}}}()
for f in readdir(INV; join = true); endswith(f, ".chains") && foreach(r -> push!(get!(I, (String(r[1]), parse(Int, r[2])), []), r), split.(eachline(f), '\t')); end
open(OUT, "w") do io
    println(io, "posterior\tcoordinate\tlevel\tkind\texact\tbias_plain\tsd_plain\tbias_corrected\tsd_corrected\tgain_variance\tgain_mse\tz_plain\tz_corrected")
    for l in eachline(IDX)
        n, model = String.(split(l, '\t')[1:2]); f = joinpath(DU, "$n.jls"); isfile(f) || continue
        F = exactcdf(model, JSON.parsefile(joinpath(DATA, "$n.data.json"))); F === nothing && continue; D = deserialize(f); d = maximum(o.j for o in D)
        for o in D, (k, lev) in ((3, "0.05"), (4, "0.50"), (5, "0.95"))
            t = F(o.j, o.qs[k-2]); p, g = o.E[1, k, :] .- t, o.E[3, k, :] .- t; R = length(p); kind = startswith(model, "Rate") ? "coin" : startswith(model, "eight") ? "hierarchical" : o.j == d ? "log sigma" : "coefficient"
            push!(rows, (; n, kind, lev, t, p, g, gv = var(p) / var(g), gm = mean(abs2, p) / mean(abs2, g), zp = mean(p) / (std(p) / sqrt(R)), zg = mean(g) / (std(g) / sqrt(R))))
            @printf(io, "%s\t%d\t%s\t%s\t%.8f\t%.8g\t%.8g\t%.8g\t%.8g\t%.8g\t%.8g\t%.4f\t%.4f\n", n, o.j, lev, kind, t, mean(p), std(p), mean(g), std(g), rows[end].gv, rows[end].gm, rows[end].zp, rows[end].zg)
        end
        for o in D[unique([1, length(D)])], lev in ("0.05", "0.95")
            R = [r for r in I[(n, o.j)] if r[3] == lev]; p, g = [parse.(Float64, getindex.(R, k)) for k in (5, 6)]; t = invert(q -> F(o.j, q), parse(Float64, lev), extrema(p)...)
            push!(ends, (; n, gv = var(p) / var(g), gm = mean(abs2, p .- t) / mean(abs2, g .- t), b = abs(mean(g) - t) / std(g), z = (mean(g) - t) / (std(g) / sqrt(length(g)))))
        end
    end
end
rmse(v) = sqrt(mean(abs2, v)); r = rows
open(NUM, "w") do io
    p(k, v) = println(io, k, " = ", v isa Integer ? v : @sprintf("%.8g", v)); p("posteriors", length(unique(x.n for x in r))); p("regressions", length(unique(x.n for x in r if x.kind in ("coefficient", "log sigma")))); p("quantiles", length(r))
    p("gain_variance_median", median(x.gv for x in r)); p("gain_mse_median", median(x.gm for x in r)); p("ratio_median", median(x.gv / x.gm for x in r)); p("ratio_max", maximum(x.gv / x.gm for x in r)); p("mse_worse", count(x -> x.gm < 1, r))
    p("corrected_over2", count(x -> abs(x.zg) > 2, r)); p("plain_over2", count(x -> abs(x.zp) > 2, r)); p("bias_max", maximum(abs(mean(x.g)) for x in r)); p("bias_over_sd_max", maximum(abs(mean(x.g)) / std(x.g) for x in r))
    p("ends", length(ends)); p("ends_gain_variance_median", median(x.gv for x in ends)); p("ends_gain_mse_median", median(x.gm for x in ends)); p("ends_mse_worse", count(x -> x.gm < 1, ends))
    p("ends_over2", count(x -> abs(x.z) > 2, ends)); p("ends_bias_over_sd_max", maximum(x.b for x in ends))
    # The centred version of eight schools has the same posterior, but NUTS does not explore small τ in it: the exact probability at its 5% quantile of log τ.
    c = joinpath(DU, "eight_schools-eight_schools_centered.jls")
    isfile(c) && (o = last(deserialize(c)); p("centered_level", mean(o.E[1, 3, :])); p("centered_exact", eight_schools(JSON.parsefile(joinpath(DATA, "eight_schools-eight_schools_centered.data.json")))(o.j, o.qs[1])))
    for k in ("coin", "coefficient", "log sigma", "hierarchical"); q = [x for x in r if x.kind == k]; s = replace(k, ' ' => '_')
        p("$(s)_quantiles", length(q)); p("$(s)_over2", count(x -> abs(x.zg) > 2, q)); p("$(s)_rmse_plain", median(rmse(x.p) for x in q)); p("$(s)_rmse_corrected", median(rmse(x.g) for x in q)); p("$(s)_rmse_corrected_max", maximum(rmse(x.g) for x in q)); p("$(s)_bias_max", maximum(abs(mean(x.g)) for x in q)); p("$(s)_gain_mse", median(x.gm for x in q)); p("$(s)_gain_variance", median(x.gv for x in q)); end
end
end
