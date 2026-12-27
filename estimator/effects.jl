# Effects of the groups in non-centred models. Stan samples η with θ = μ + τη, and the coordinates of the benchmark are then η's. In the
# coordinates (μ, log τ, θ) the chain rule gives the gradients from the old ones, so that θ can be corrected without sampling again.
# usage: julia effects.jl <draws dir> <out.tsv> <chains>
# One row per coordinate and level: the gain for η, for θ with every chain corrected and with the rule, the share of the chains that the rule
# corrects, and the gain of the quantile of θ with the rule.
include("invert.jl")
const DR, OUT = ARGS[1:2]; const NCH = parse(Int, ARGS[3])
# posterior => blocks of (η, μ, log τ), as places in the vector of parameters
const MODELS = ["eight_schools-eight_schools_noncentered" => [(1:8, 9, 10)], "radon_mn-radon_hierarchical_intercept_noncentered" => [(1:85, 88, 89)],
    "radon_mn-radon_partially_pooled_noncentered" => [(1:85, 86, 87)], "radon_mn-radon_variable_intercept_noncentered" => [(1:85, 87, 88)],
    "radon_mn-radon_variable_intercept_slope_noncentered" => [(4:88, 174, 2), (89:173, 175, 3)], "radon_mn-radon_variable_slope_noncentered" => [(2:86, 87, 88)]]
"Draws and gradients in the coordinates (μ, log τ, θ)."
function centred(ch, blocks)
    Q = copy(ch.Q); G = copy(ch.G)
    for (r, m, l) in blocks
        τ = exp.(ch.Q[l, :])'; Q[r, :] .= ch.Q[m, :]' .+ τ .* ch.Q[r, :]; G[r, :] .= ch.G[r, :] ./ τ
        G[m, :] .-= vec(sum(G[r, :]; dims = 1)); G[l, :] .-= vec(sum(ch.Q[r, :] .* ch.G[r, :]; dims = 1)) .+ length(r)
    end
    Q, G
end
gain(E, a) = var(e[1] for e in E) / var(e[a] for e in E)
open(OUT, "w") do io
    println(io, "posterior\tcoordinate\tlevel\tgain_standardised\tgain_effect\tgain_effect_rule\tused\tgain_effect_quantile")
    for (name, blocks) in MODELS
        ch = [deserialize(joinpath(DR, "$name.$c.jls")) for c in 1:NCH]; d = size(ch[1].Q, 1); T = [centred(c, blocks) for c in ch]
        # E[(x - mean) ∂ log π / ∂x] = -1 in any coordinates; the average over the chains must be within 5 standard errors of it
        Q = reduce(hcat, t[1] for t in T); s = [mean((q[i, :] .- mean(Q[i, :])) .* g[i, :]) for i in 1:d, (q, g) in T]
        all(i -> abs(mean(s[i, :]) + 1) < 5std(s[i, :]) / sqrt(NCH), 1:d) || error("$name: wrong gradients")
        for j in unique(round.(Int, range(1, d; length = min(d, 10))))        # the coordinates of the benchmark, see est_worker.jl
            any(b -> j in b[1], blocks) && any(c -> maximum(abs, view(c.G, j, :) .+ view(c.Q, j, :)) > 1e-10, ch) || continue
            x = reduce(vcat, c.Q[j, :] for c in ch); H = [halves(c.Q, c.G, j) for c in ch]; K = [halves(t..., j) for t in T]
            for p in (0.05, 0.5, 0.95)
                q = quantile(x, p); A = map(h -> (z = compare(h, q); (z.plain, z.corrected)), H); q = quantile(Q[j, :], p)
                B = map(h -> (z = compare(h, q); (z.plain, z.corrected, squirrel_probability(h, q))), K); C = [(quantile(t[1][j, :], p), squirrel(h, p, t[1][j, :])) for (t, h) in zip(T, K)]
                @printf(io, "%s\t%d\t%.2f\t%.8g\t%.8g\t%.8g\t%.3f\t%.8g\n", name, j, p, gain(A, 2), gain(B, 2), gain(B, 3), mean(b[3] != b[1] for b in B), gain(C, 2))
            end
        end
        flush(io)
    end
end
