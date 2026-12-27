# When should a chain be corrected? For every chain, coordinate and level: the plain and the corrected estimate of P(x_j ≤ q), the
# generalised Pareto shape k̂ of the corrected values (without the safeguard's weight), and what `compare` in invert.jl says about the two
# estimates. Also for the quantiles of the first and the last coordinate. diagnostic_summary.jl compares rules based on them.
# usage: julia diagnostic.jl <draws dir> <dump dir> <index.tsv> <out.tsv> <chains> <part> <parts>
# rows: "p", posterior, coordinate, level, chain, plain, corrected, k̂, gain, floored gain, distance, both standard errors, or
#       "q", posterior, coordinate, level, chain, plain quantile, corrected quantile, quantile by the rule of the paper, gain
include("invert.jl")
"Shape of the generalised Pareto distribution by Zhang and Stephens (2009), with the prior of Vehtari et al. (2024)."
function pareto_shape(x)
    x = sort(x); n = length(x); m = 30 + floor(Int, sqrt(n)); q = x[max(1, floor(Int, n / 4 + 0.5))]; q > 0 || (q = x[findfirst(>(0), x)])
    b = [1 / x[end] + (1 - sqrt(m / (i - 0.5))) / 3q for i in 1:m]; k = [mean(log1p.(-β .* x)) for β in b]
    L = [n * (log(-β / κ) - κ - 1) for (β, κ) in zip(b, k)]; w = [1 / sum(exp.(L .- l)) for l in L]
    (n * mean(log1p.(-sum(b .* w) .* x)) + 5) / (n + 10)
end
"k̂ of the largest distances from the median, as many as in Pareto smoothed importance sampling. -1 if they are all equal."
function khat(v)
    all(isfinite, v) || return Inf; n = length(v); a = sort(abs.(v .- median(v))); M = ceil(Int, min(0.2n, 3sqrt(n))); t = a[n-M+1:n] .- a[n-M]
    t[end] > 0 ? pareto_shape(t) : -1.0
end
"k̂ of the corrected values at q, the larger of the two halves."
shape(H, q) = maximum(h -> khat(Est.corrected_cdf(h.f, h.r, q, h.t...)), H)
const DR, DU, IDX, OUT = ARGS[1:4]; const NCH, PART, PARTS = parse.(Int, ARGS[5:7])
open(OUT, "w") do io
    for (i, l) in enumerate(eachline(IDX))
        i % PARTS == PART || continue; name = String(split(l, '\t')[1]); f = joinpath(DU, "$name.jls"); isfile(f) || continue; dump = deserialize(f)
        for c in 1:NCH
            g = joinpath(DR, "$name.$c.jls"); isfile(g) || continue; ch = deserialize(g)
            for (m, o) in enumerate(dump)
                H = halves(ch.Q, ch.G, o.j)
                for (level, q) in zip(("q05", "q50", "q95"), o.qs); D = compare(H, q); @printf(io, "p\t%s\t%d\t%s\t%d\t%.10g\t%.10g\t%.4g\t%.10g\t%.10g\t%.5g\t%.8g\t%.8g\n", name, o.j, level, c, D.plain, D.corrected, shape(H, q), D.gain, D.floored, D.far, D.se_plain, D.se_corrected); end
                m in (1, length(dump)) || continue; x = ch.Q[o.j, :]
                for p in (0.05, 0.5, 0.95); q = quantile(x, p); @printf(io, "q\t%s\t%d\t%.2f\t%d\t%.10g\t%.10g\t%.10g\t%.10g\n", name, o.j, p, c, q, solve(H, p, q, std(x)), squirrel(H, p, x), compare(H, q).gain); end
            end
        end
        flush(io)
    end
end
