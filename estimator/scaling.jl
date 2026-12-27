# More data, bigger gain: Bayesian logistic regression with 5 coefficients and simulated data, sampled with Stan like the
# other posteriors (stan/logistic.stan, stan/worker.jl).
# usage: julia scaling.jl data <data dir> <index.tsv>       simulates the data and writes the list of posteriors
#        julia scaling.jl <draws dir> <index.tsv> <out.tsv> <chains>
# Columns: observations, geometric-mean gain, Fisher divergence D, worst variance per draw of the method and of the basic
# form in Theorem 4, bound (π/8) D, gradients per draw.
include("est.jl"); using .Est, Random, Serialization, Statistics, LinearAlgebra, Printf
BLAS.set_num_threads(1); const SIZES = (100, 200, 400, 800, 1600, 3200, 6400)
function simulate(N)
    rng = Xoshiro(N); A = randn(rng, N, 5); A[:, 1] .= 1; β = [0.5, -1, 0.7, 0, 0.3]
    A, Int.(rand(rng, N) .< 1 ./ (1 .+ exp.(-A * β)))
end
if ARGS[1] == "data"
    for N in SIZES
        A, y = simulate(N); rows = join(("[" * join(repr.(r), ",") * "]" for r in eachrow(A)), ",")
        write(joinpath(ARGS[2], "logistic-$N.data.json"), "{\"N\": $N, \"K\": 5, \"y\": [$(join(y, ","))], \"x\": [$rows]}")
    end
    open(io -> foreach(N -> println(io, "logistic-$N\tlogistic\tscaling"), SIZES), ARGS[3], "w"); exit()
end
Φ(z) = (k = 4000; a = -12.0; h = (z - a) / k; h / 3 * sum((i == 0 || i == k ? 1 : isodd(i) ? 4 : 2) * exp(-(a + i * h)^2 / 2) / sqrt(2π) for i in 0:k))   # Simpson
"Largest variance of a single draw's value in the basic form of Theorem 4: reference N(m, Σ), no regression."
function basic(X, G, Σ, m)
    w = 0.0
    for j in axes(X, 1)
        s = sqrt(Σ[j, j]); z = (X[j, :] .- m[j]) ./ s; e = vec(Σ[:, j]'G) ./ s .+ z; Fz = Φ.(z); ϕ = exp.(-z .^ 2 ./ 2) ./ sqrt(2π)
        for p in (0.05, 0.5, 0.95); Fq = Φ((quantile(X[j, :], p) - m[j]) / s); w = max(w, var(Fq .- (min.(Fz, Fq) .- Fz .* Fq) ./ ϕ .* e)); end
    end
    return w
end
function row(name, dir, chains)
    ch = [deserialize(joinpath(dir, "$name.$c.jls")) for c in 1:chains]; X = reduce(hcat, c.Q for c in ch); G = reduce(hcat, c.G for c in ch)
    Σ = cov(X; dims = 2); m = mean(X; dims = 2); E = G .+ Σ \ (X .- m); D = mean(sum(E .* (Σ * E); dims = 1)); gain = Float64[]; worst = 0.0
    for j in axes(X, 1)
        qs = [quantile(X[j, :], p) for p in (0.05, 0.5, 0.95)]; O = [Est.estimate(c.Q, c.G, j, (), qs) for c in ch]
        v(i) = vec(var(reduce(hcat, o[i] for o in O); dims = 2)); append!(gain, v(1) ./ v(3)); worst = max(worst, maximum(v(3)))
    end
    return exp(mean(log.(gain))), D, worst * size(ch[1].Q, 2), basic(X, G, Σ, vec(m)), π / 8 * D, mean(c.gs for c in ch) / size(ch[1].Q, 2)
end
open(ARGS[3], "w") do io
    println(io, "observations\tgain_geomean\tfisher_divergence\tworst_variance_per_draw\tworst_variance_per_draw_basic\tbound\tgrads_per_draw")
    for l in eachline(ARGS[2])
        name = String(split(l, '\t')[1]); @printf(io, "%s\t%.4g\t%.4g\t%.4g\t%.4g\t%.4g\t%.1f\n", split(name, '-')[2], row(name, ARGS[1], parse(Int, ARGS[4]))...)
    end
end
