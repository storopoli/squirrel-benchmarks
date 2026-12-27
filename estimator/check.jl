# Secondary checks for the benchmarks: ESS and R-hat, bias against the
# posteriordb reference draws, and timing. Reads the dumps written by est_worker.jl.
# rhat is sqrt(1 + B/W), without the factor (n-1)/n in front of W, which changes it by 0.0005 at n = 1000.
# rhat_rank is the rank-normalised split R-hat of Vehtari et al. (2021), the larger of the bulk and the tail version, for the worst coordinate.
# usage: julia check.jl <draws dir> <dump dir> <reference dir> <index.tsv> <out.tsv> <chains>
using Serialization, Statistics, Printf
const DR, DU, RE, IDX, OUT, NCH = ARGS[1], ARGS[2], ARGS[3], ARGS[4], ARGS[5], parse(Int, ARGS[6])
# worst-coordinate ESS per 1,000 draws from all chains pooled, same batch-means formula as first/ess.jl
bm(x) = (b = 250; v = var([mean(@view x[(i-1)*b+1:i*b]) for i in 1:length(x)÷b]) * b; var(x) / v * 1000)
"The point below which a standard normal variable falls with probability p, by the rational approximation of Acklam (relative error 1e-9)."
function qnorm(p)
    a = (-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239)
    b = (-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1, 1.0)
    c = (-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416, 1.0)
    p > 0.5 && return -qnorm(1 - p); p < 0.02425 && return (q = sqrt(-2log(p)); evalpoly(q, reverse(c)) / evalpoly(q, reverse(d)))
    q = p - 0.5; q * evalpoly(q^2, reverse(a)) / evalpoly(q^2, reverse(b))
end
function normalscores(X)      # ranks over all chains, ties get their average rank
    v = vec(X); o = sortperm(v); r = similar(v); i = 1; n = length(v)
    while i <= n; k = i; while k < n && v[o[k+1]] == v[o[i]]; k += 1; end; r[o[i:k]] .= (i + k) / 2; i = k + 1; end
    reshape(qnorm.((r .- 3 / 8) ./ (n + 1 / 4)), size(X))
end
function rhat_rank(X)         # X has one column per chain
    n = size(X, 1) ÷ 2; Y = [X[1:n, :] X[n+1:2n, :]]; Z = (Y, abs.(Y .- median(Y)))
    maximum(z -> (W = mean(var(z; dims = 1)); sqrt((n - 1) / n + var(mean(z; dims = 1)) / W)), normalscores.(Z))
end
open(OUT, "w") do io
    println(io, "posterior\td\tess_pooled\trhat\trhat_rank\tdivergences\tmaxtree\twarmup_s\tsampling_s\tcorrection_s_per_coord\tgrads_per_draw\tcoordinate\tlevel\tp_actual\tvar_plain\tvar_corrected\tz_corr_vs_plain\tp_reference\tz_corr_vs_reference\tz_plain_vs_reference")
    for l in eachline(IDX)
        n = split(l, '\t')[1]; isfile("$DU/$n.jls") || (println("missing $n"); continue)
        ch = [deserialize("$DR/$n.$c.jls") for c in 1:NCH if isfile("$DR/$n.$c.jls")]; X = reduce(hcat, c.Q for c in ch); d = size(X, 1); D = deserialize("$DU/$n.jls")
        ess = minimum(bm(X[j, :]) for j in 1:d); rh = maximum(j -> sqrt(1 + var([mean(c.Q[j, :]) for c in ch]) / mean(var(c.Q[j, :]) for c in ch)), 1:d); rk = maximum(j -> rhat_rank(reduce(hcat, c.Q[j, :] for c in ch)), 1:d)
        ref = isfile("$RE/$n.jls") ? deserialize("$RE/$n.jls") : nothing
        for D1 in D, (k, lev) in ((3, "q05"), (4, "q50"), (5, "q95"))
            p, g = D1.E[1, k, :], D1.E[3, k, :]; Δ = g .- p; R = length(p); pa = mean(X[D1.j, :] .<= D1.qs[k-2])
            zp = mean(Δ) / (std(Δ) / sqrt(R)); pr = zr = zq = NaN
            if ref !== nothing
                y = Float64.(ref[D1.j, :] .<= D1.qs[k-2]); pr = mean(y); sr = max(var([mean(@view y[(i-1)*100+1:i*100]) for i in 1:length(y)÷100]) / (length(y) ÷ 100), 1e-12)
                zr = (mean(g) - pr) / sqrt(sr + var(g) / R); zq = (mean(p) - pr) / sqrt(sr + var(p) / R)
            end
            @printf(io, "%s\t%d\t%.0f\t%.4f\t%.4f\t%d\t%d\t%.4g\t%.4g\t%.4g\t%.1f\t%d\t%s\t%.4f\t%.8g\t%.8g\t%.4f\t%.4f\t%.4f\t%.4f\n", n, d, ess, rh, rk, sum(c.div for c in ch), sum(c.maxtree for c in ch),
                median(c.warm for c in ch), median(c.samp for c in ch), median(D1.tc), sum(c.gs for c in ch) / size(X, 2), D1.j, lev, pa, var(p), var(g), zp, pr, zr, zq)
        end
    end
end
