# Error bars of the end points of 90% intervals: the standard error of the estimate of P(x_j ≤ q) at the solution, with the weights of the safeguard computed there, divided by the marginal
# density there, which the fitted references of the two halves give. How far they are from the actual variance over the chains, and how often
# the interval of ±1.96 standard errors misses the mean of the other chains, also for averages of four chains.
# usage: julia quantile_error.jl <draws dir> <dump dir> <stan_by_posterior.tsv> <out.tsv> <chains> <part> <parts>
# rows: posterior, group, coordinate, level, estimated over actual variance (plain, corrected), percentage missed (plain, corrected, averages of four corrected chains)
include("invert.jl")
const DR, _, BY, OUT = ARGS[1:4]; const NCH, PART, PARTS = parse.(Int, ARGS[5:7])
"Marginal density of x_j at q, by the fitted references of the two halves."
density(H, q) = mean(o -> (i = o.f.j; Est.at(o.r, o.r.ρ, (q - o.f.m[i]) / o.f.σ[i]) / o.f.σ[i]), H)
missed(e, s) = 100mean(abs(e[c] - mean(e[1:end .!= c])) > 1.96s[c] for c in eachindex(e))
open(OUT, "w") do io
    for (i, l) in enumerate(eachline(BY))
        r = split(l, '\t'); i > 1 && i % PARTS == PART && r[end] in ("good", "low") || continue; name = String(r[1])
        ch = [deserialize(joinpath(DR, "$name.$c.jls")) for c in 1:NCH]
        for j in unique([1, size(ch[1].Q, 1)])
            any(c -> maximum(abs, view(c.G, j, :) .+ view(c.Q, j, :)) > 1e-10, ch) || continue; H = [halves(c.Q, c.G, j) for c in ch]
            for p in (0.05, 0.95)
                E = map(zip(ch, H)) do (c, h)
                    x = c.Q[j, :]; q₀ = quantile(x, p); q = solve(h, p, q₀, std(x)); (q₀, q, compare(h, q₀).se_plain / density(h, q₀), compare(h, q).se_corrected / density(h, q))
                end
                a, b, s, t = ([e[k] for e in E] for k in 1:4); B = Iterators.partition(1:NCH, 4)
                @printf(io, "%s\t%s\t%d\t%.2f\t%.6g\t%.6g\t%.4g\t%.4g\t%.4g\n", name, r[end], j, p, mean(abs2, s) / var(a), mean(abs2, t) / var(b),
                    missed(a, s), missed(b, t), missed([mean(b[k]) for k in B], [sqrt(sum(abs2, t[k])) / length(k) for k in B]))
            end
        end
        flush(io)
    end
end
