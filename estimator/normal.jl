# A competitor: the normal distribution with the mean and the variance from the quadratic control variates (cross-fitted, row 5 of the
# dumps of est_worker.jl), read off at q. Its error is bias as well as noise, so the gain is in mean square error around the mean of the
# corrected estimates, and that of the correction is the usual one.
# usage: julia --project=../turing normal.jl <dump dir> <stan_by_posterior.tsv> <out.tsv>
using Serialization, Statistics, Printf, Turing.Distributions
const DU, BY, OUT = ARGS
open(OUT, "w") do io
    println(io, "posterior\tfamily\tcoordinate\tlevel\tgain_mse_normal\tgain_corrected")
    for l in Iterators.drop(eachline(BY), 1)
        r = split(l, '\t'); r[end] == "good" || continue
        for o in deserialize(joinpath(DU, "$(r[1]).jls"))
            m = o.E[5, 1, :]; any(isnan, m) && continue; v = o.E[5, 2, :] .- (m .- o.μ) .^ 2     # row 5 has the mean square around μ, not the variance
            for (k, level) in enumerate(("0.05", "0.50", "0.95"))
                p, g = o.E[1, k+2, :], o.E[3, k+2, :]; e = [w > 0 ? cdf(Normal(a, sqrt(w)), o.qs[k]) : Float64(a <= o.qs[k]) for (a, w) in zip(m, v)]
                @printf(io, "%s\t%s\t%d\t%s\t%.8g\t%.8g\n", r[1], r[2], o.j, level, var(p) / mean(abs2, e .- mean(g)), var(p) / var(g))
            end
        end
    end
end
