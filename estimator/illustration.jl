# What the correction does to single draws: for the median of one coordinate in one chain, the plain value 1(x ≤ q) of every draw and
# the corrected value that is averaged in its place. For the two posteriors in the figure of credible intervals.
# usage: julia illustration.jl <draws dir> <dump dir> <out dir>
# writes illustration_{typical,hard}.tsv: draw, x in posterior standard deviations from the mean, plain value, corrected value
include("invert.jl")
const DR, DU, OUT = ARGS
for (label, name, j) in (("typical", "kidiq-kidscore_momhs", 3), ("hard", "radon_mn-radon_hierarchical_intercept_noncentered", 90))
    o = only(o for o in deserialize(joinpath(DU, "$name.jls")) if o.j == j); c = deserialize(joinpath(DR, "$name.1.jls")); q = o.qs[2]; x = c.Q[o.j, :]; H = halves(c.Q, c.G, o.j); β = weights(H, q)
    v = map((h, b) -> Est.blend(Float64.(h.xt .<= q), Est.corrected_cdf(h.f, h.r, q, h.t...), b), H, β); n = length(x) ÷ 2
    corrected = [v[2]; v[1]]                 # the first pair fits on the first half and averages over the second
    @assert mean(corrected) ≈ prob(H, β, q)
    open(joinpath(OUT, "illustration_$label.tsv"), "w") do io
        println(io, "draw\tx\tplain\tcorrected"); for t in 1:2:2n; @printf(io, "%d\t%.4f\t%d\t%.5f\n", t, (x[t] - mean(x)) / std(x), x[t] <= q, corrected[t]); end
    end
    @printf("%s: weights %s, standard deviation of a corrected value %.3g\n", label, β, std(corrected))
end
