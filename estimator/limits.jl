# Where the correction fails although the draws are independent: heavy tails, and a centred hierarchical model whose gradients have no finite
# mean. Both with the program of the paper, on 1,000 independent exact draws per run and 200 runs. The centred and the non-centred
# version of eight schools see the same draws; the second gets its gradients from those of the first by the chain rule.
# Columns: case, coordinate, level, mean square error of the plain estimate of P(x_j ≤ q) over that of the corrected one, in every run
# and by the rule of the paper; the share of runs in which the rule corrects, in percent, and that of runs which only its second condition
# rejects; the largest error in standard deviations of the plain estimate, by the rule. q is the exact quantile.
# usage: julia --project=../turing limits.jl <data dir> <out.tsv>
using JSON, Random, Turing.Distributions
include("exact.jl"); include("invert.jl")
const RUNS, N, LEV = 200, 1000, (0.05, 0.5, 0.95)
function row(io, name, j, p, E, t)       # E: plain, corrected in every run, by the rule, rejected by the second condition alone
    e = [x[k] - t for x in E, k in 1:3]; m = vec(mean(abs2, e; dims = 1)); s = std(e[:, 1])
    @printf(io, "%s\t%s\t%.2f\t%.6g\t%.6g\t%.1f\t%.1f\t%.3g\n", name, j, p, m[1] / m[2], m[1] / m[3], 100mean(x[3] != x[1] for x in E), 100mean(x[4] for x in E), maximum(abs, e[:, 3]) / s)
end
answers(H, q) = (c = compare(H, q); (c.plain, c.corrected, squirrel_probability(H, q), c.floored > 1 && c.far >= 5))
"The same draws and gradients with η_k = (θ_k - μ)/τ in place of θ_k. Order: 8 effects, μ, log τ."
function noncentred(X, G)
    μ, τ = X[9, :]', exp.(X[10, :])'; η = (X[1:8, :] .- μ) ./ τ; g = τ .* G[1:8, :]
    [η; X[9:10, :]], [g; G[9, :]' .+ sum(G[1:8, :]; dims = 1); G[10, :]' .+ sum(η .* g; dims = 1) .+ 8]
end
function schools(D, rng)                 # exact draws of the centred version, and its score on the scale of log τ
    y, v = Float64.(D["y"]), Float64.(D["sigma"]) .^ 2; U = range(-25, 12; length = 20001)
    L = map(U) do u; τ = exp(u); w = v .+ τ^2; V = 1 / (1 / 25 + sum(1 ./ w)); m = V * sum(y ./ w); u - log1p((τ / 5)^2) - sum(log, w) / 2 + log(V) / 2 + m^2 / 2V - sum(y .^ 2 ./ w) / 2; end
    C = cumsum(exp.(L .- maximum(L))); X = zeros(10, N)
    for i in 1:N
        u = U[searchsortedfirst(C, rand(rng) * C[end])] + step(U) * (rand(rng) - 0.5); τ = exp(u); w = v .+ τ^2; V = 1 / (1 / 25 + sum(1 ./ w)); μ = V * sum(y ./ w) + sqrt(V) * randn(rng)
        s = 1 ./ (1 ./ v .+ 1 / τ^2); X[:, i] = [s .* (y ./ v .+ μ / τ^2) .+ sqrt.(s) .* randn(rng, 8); μ; u]
    end
    θ, μ, τ = X[1:8, :], X[9, :]', exp.(X[10, :])'; r = θ .- μ
    X, [(y .- θ) ./ v .- r ./ τ .^ 2; sum(r; dims = 1) ./ τ .^ 2 .- μ ./ 25; sum(abs2, r; dims = 1) ./ τ .^ 2 .- 8 .+ 1 .- 2τ .^ 2 ./ (25 .+ τ .^ 2)]
end
if abspath(PROGRAM_FILE) == @__FILE__
open(ARGS[2], "w") do io
    println(io, "case\tcoordinate\tlevel\tgain_always\tgain_rule\tcorrected_percent\trejected_far_percent\tlargest_error_rule")
    for ν in (1, 2, 3, 5, 10)
        rng = Xoshiro(ν); T = TDist(ν); R = [(X = rand(rng, T, 1, N); halves(X, -(ν + 1) .* X ./ (ν .+ X .^ 2), 1)) for _ in 1:RUNS]
        for p in LEV; q = quantile(T, p); row(io, "t distribution, $ν df", "x", p, [answers(H, q) for H in R], p); end
    end
    D = JSON.parsefile(joinpath(ARGS[1], "eight_schools-eight_schools_centered.data.json")); F = eight_schools(D); rng = Xoshiro(8); R = [schools(D, rng) for _ in 1:RUNS]
    for (name, f) in (("eight schools, centred", identity ∘ tuple), ("eight schools, non-centred", noncentred)), (j, l) in ((9, "mu"), (10, "log tau"))
        H = [halves(f(x, g)..., j) for (x, g) in R]
        for p in LEV; q = invert(z -> F(j, z), p, -20.0, 10.0); row(io, name, l, p, [answers(h, q) for h in H], F(j, q)); end
    end
end
end
