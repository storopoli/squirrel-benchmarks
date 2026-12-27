# Turing.jl ports of the posteriordb posteriors used in the Stan benchmark. Each port must give the
# same log density as the Stan program up to a constant, on the same unconstrained scale; verify.jl
# checks that. The Stan programs have a BSD 3-Clause licence, see ../THIRD_PARTY.md. Not ported: models that need an ODE solver or simplex parameters, and one with an approximate GP.
module Ports
using Turing, Bijectors, LinearAlgebra, Statistics, JSON
using Turing: Flat, FlatPos, BinomialLogit, LogPoisson
using LogExpFunctions: logaddexp

half(d) = truncated(d; lower = 0)
flat(K) = filldist(Flat(), K)
iid(σ, K) = MvNormal(zeros(K), σ^2 * I)

@model function linreg(X, y, βd, σd)
    β ~ βd
    σ ~ σd
    y ~ MvNormal(X * β, σ^2 * I)
end
@model function logitreg(X, y, βd)
    β ~ βd
    y ~ arraydist(BernoulliLogit.(X * β))
end
@model function binreg(X, n, N, βd)
    β ~ βd
    n ~ arraydist(BinomialLogit.(N, X * β))
end
# The likelihood through the QR factors of [X 1]: same density, without touching 5,000 rows per gradient
@model function diamonds(R, c, rest, N)
    b ~ iid(1.0, size(R, 2) - 1)
    a ~ 8 + 10 * TDist(3)
    σ ~ half(10 * TDist(3))
    e = c - R * [b; a]
    Turing.@addlogprob! -N / 2 * log(2π) - N * log(σ) - (sum(abs2, e) + rest) / (2σ^2)
end
# `check_args = false` below and in other models: see PROTOCOL.md
@model function rate(k, n)
    θ ~ Beta(1, 1)
    for i in eachindex(k); k[i] ~ Binomial(n[i], θ; check_args = false); end
end
@model function rate2(k, n)
    θ1 ~ Beta(1, 1)
    θ2 ~ Beta(1, 1)
    k[1] ~ Binomial(n[1], θ1; check_args = false)
    k[2] ~ Binomial(n[2], θ2; check_args = false)
end
@model function arma11(y)
    μ ~ Normal(0, 10); φ ~ Normal(0, 2); θ ~ Normal(0, 2); σ ~ half(Cauchy(0, 2.5))
    e = y[1] - (μ + φ * μ); Turing.@addlogprob! logpdf(Normal(0, σ), e)
    for t in 2:length(y)
        e = y[t] - (μ + φ * y[t-1] + θ * e); Turing.@addlogprob! logpdf(Normal(0, σ), e)
    end
end
@model function dogs_hier(shock, avoid, y)
    a ~ Uniform(0, 1); b ~ Uniform(0, 1)
    # no argument check (see PROTOCOL.md): the probability is exactly 1 when a rounds to 1
    for i in eachindex(y); y[i] ~ Bernoulli(a^shock[i] * b^avoid[i]; check_args = false); end
end
@model function dugongs(x, y)
    α ~ Normal(0, 1000); β ~ Normal(0, 1000); λ ~ Uniform(0.5, 1); τ ~ Gamma(1e-4, 1e4)
    y ~ MvNormal(α .- β .* λ .^ x, inv(τ) * I)
end
@model function schools_c(y, s)
    μ ~ Normal(0, 5); τ ~ half(Cauchy(0, 5)); θ ~ MvNormal(fill(μ, length(y)), τ^2 * I)
    y ~ MvNormal(θ, Diagonal(s .^ 2))
end
@model function schools_nc(y, s)
    z ~ iid(1.0, length(y)); μ ~ Normal(0, 5); τ ~ half(Cauchy(0, 5))
    y ~ MvNormal(z .* τ .+ μ, Diagonal(s .^ 2))
end
@model function garch(y, s1)
    μ ~ Flat(); α0 ~ FlatPos(0.0); α1 ~ Uniform(0, 1); β1 ~ Uniform(0, 1 - α1; check_args = false)
    Turing.@addlogprob! log1p(-α1)            # Stan's prior is flat on the triangle
    v = s1^2; Turing.@addlogprob! logpdf(Normal(μ, sqrt(v)), y[1])
    for t in 2:length(y)
        v = α0 + α1 * (y[t-1] - μ)^2 + β1 * v; Turing.@addlogprob! logpdf(Normal(μ, sqrt(v)), y[t])
    end
end
@model function glmm1(obs, site, J)
    μ ~ Normal(0, 10); s ~ Uniform(0, 5); α ~ MvNormal(fill(μ, J), s^2 * I)
    obs ~ arraydist(LogPoisson.(α[site]))
end
@model function glmm_poisson(C, X)
    α ~ Uniform(-20, 20); β ~ filldist(Uniform(-10, 10), 3); s ~ Uniform(0, 5); ε ~ MvNormal(zeros(length(C)), s^2 * I)
    C ~ arraydist(LogPoisson.(α .+ X * β .+ ε))
end
rbf(x, a, ρ) = [a^2 * exp(-(u - v)^2 / (2ρ^2)) for u in x, v in x]
@model function gp_pois(x, k)
    ρ ~ Gamma(25, 1 / 4); a ~ half(Normal(0, 2)); f ~ iid(1.0, length(x))
    C = cholesky(Symmetric(rbf(x, a, ρ) + 1e-10 * I); check = false)
    issuccess(C) || (Turing.@addlogprob!(-Inf); return)       # reject, as Stan does
    k ~ arraydist(LogPoisson.(C.L * f))
end
@model function gp_regr(x, y)
    ρ ~ Gamma(25, 1 / 4); a ~ half(Normal(0, 2)); σ ~ half(Normal(0, 1))
    C = cholesky(Symmetric(rbf(x, a, ρ) + σ * I); check = false)
    issuccess(C) || (Turing.@addlogprob!(-Inf); return)
    y ~ MvNormal(zeros(length(x)), Turing.Distributions.PDMats.PDMat(C))
end
@model function irt(y)                          # y is persons × items
    J, K = size(y)
    sθ ~ half(Cauchy(0, 2)); θ ~ MvNormal(zeros(J), sθ^2 * I); sa ~ half(Cauchy(0, 2)); a ~ filldist(LogNormal(0, sa), K)
    μb ~ Normal(0, 5); sb ~ half(Cauchy(0, 2)); b ~ MvNormal(fill(μb, K), sb^2 * I)
    y ~ arraydist(BernoulliLogit.(a' .* (θ .- b')))
end
@model function mix2(y)
    μ ~ ordered(MvNormal(zeros(2), 4.0 * I)); σ ~ filldist(half(Normal(0, 2)), 2); θ ~ Beta(5, 5)
    for i in eachindex(y)
        Turing.@addlogprob! logaddexp(log(θ) + logpdf(Normal(μ[1], σ[1]), y[i]), log1p(-θ) + logpdf(Normal(μ[2], σ[2]), y[i]))
    end
end
@model function radon_hier(y, c, u, fl, J)
    αr ~ iid(1.0, J); β ~ iid(10.0, 2); μα ~ Normal(0, 10); sα ~ half(Normal(0, 1)); sy ~ half(Normal(0, 1))
    y ~ MvNormal((μα .+ sα .* αr)[c] .+ u .* β[1] .+ fl .* β[2], sy^2 * I)
end
@model function radon_pp(y, c, J)
    μα ~ Normal(0, 10); sα ~ half(Normal(0, 1)); sy ~ half(Normal(0, 1)); α ~ MvNormal(fill(μα, J), sα^2 * I)
    y ~ MvNormal(α[c], sy^2 * I)
end
@model function radon_vi(y, c, fl, J)
    μα ~ Normal(0, 10); sα ~ half(Normal(0, 1)); sy ~ half(Normal(0, 1)); β ~ Normal(0, 10); α ~ MvNormal(fill(μα, J), sα^2 * I)
    y ~ MvNormal(α[c] .+ fl .* β, sy^2 * I)
end
@model function radon_vis(y, c, fl, J)
    sy ~ half(Normal(0, 1)); sα ~ half(Normal(0, 1)); sβ ~ half(Normal(0, 1)); αr ~ iid(1.0, J); βr ~ iid(1.0, J)
    μα ~ Normal(0, 10); μβ ~ Normal(0, 10)
    y ~ MvNormal((μα .+ sα .* αr)[c] .+ fl .* (μβ .+ sβ .* βr)[c], sy^2 * I)
end
@model function radon_vs(y, c, fl, J)
    α ~ Normal(0, 10); βr ~ iid(1.0, J); μβ ~ Normal(0, 10); sβ ~ half(Normal(0, 1)); sy ~ half(Normal(0, 1))
    y ~ MvNormal(α .+ fl .* (μβ .+ sβ .* βr)[c], sy^2 * I)
end
@model function rats(y, r, x, N)
    μα ~ Normal(0, 100); μβ ~ Normal(0, 100); sy ~ FlatPos(0.0); sα ~ FlatPos(0.0); sβ ~ FlatPos(0.0)
    α ~ MvNormal(fill(μα, N), sα^2 * I); β ~ MvNormal(fill(μβ, N), sβ^2 * I)
    y ~ MvNormal(α[r] .+ β[r] .* x, sy^2 * I)
end
@model function seeds(n, N, X, kind)            # X = [1 x1 x1x2 x2], the order in which Stan declares the slopes
    α ~ iid(kind === :bugs ? 1e3 : 1.0, 4)
    if kind === :bugs; τ ~ Gamma(1e-3, 1e3); s = 1 / sqrt(τ); else; s ~ half(Cauchy(0, 1)); end
    b ~ MvNormal(zeros(length(n)), s^2 * I)
    n ~ arraydist(BinomialLogit.(N, X * α .+ (kind === :centred ? b .- mean(b) : b)))
end
@model function surgical(r, n)
    μ ~ Normal(0, 1000); v ~ InverseGamma(1e-3, 1e-3); b ~ MvNormal(fill(μ, length(r)), v * I)
    r ~ arraydist(BinomialLogit.(n, b))
end
@model function pilots(y, g, s, G, S)
    μa ~ Normal(0, 1); μb ~ Normal(0, 1); sa ~ Uniform(0, 100); sb ~ Uniform(0, 100); sy ~ Uniform(0, 100)
    a ~ MvNormal(fill(10μa, G), sa^2 * I); b ~ MvNormal(fill(10μb, S), sb^2 * I)
    y ~ MvNormal(a[g] .+ b[s], sy^2 * I)
end

const V = Vector{Float64}
"""
    port(stan_model, data) -> (model, blocks, order)

`blocks` are the sizes of the parameters in the order in which Turing meets them; `order` lists them in
Stan's declaration order. Together they map a Turing vector to a Stan vector (see `permutation`).
"""
function port(m, D)
    f(k) = V(D[k]); i(k) = Int.(D[k]); o = ones(haskey(D, "N") && D["N"] isa Integer ? D["N"] : 1); z(v) = (v .- mean(v)) ./ std(v); same(b) = (b, 1:length(b))
    lin(X, y; σd = FlatPos(0.0), βd = flat(size(X, 2))) = (linreg(X, y, βd, σd), same([size(X, 2), 1])...)
    c25 = half(Cauchy(0, 2.5)); hn = half(Normal(0, 1))
    if m in ("Rate_1_model",); return rate([D["k"]], [D["n"]]), same([1])...
    elseif m == "Rate_2_model"; return rate2([D["k1"], D["k2"]], [D["n1"], D["n2"]]), same([1, 1])...
    elseif m in ("Rate_3_model", "Rate_5_model"); return rate([D["k1"], D["k2"]], [D["n1"], D["n2"]]), same([1])...
    elseif m == "arK"; y = f("y"); K = D["K"]; T = D["T"]
        return lin(hcat(ones(T - K), (y[K+1-k:T-k] for k in 1:K)...), y[K+1:T]; σd = c25, βd = iid(10.0, K + 1))
    elseif m == "arma11"; return arma11(f("y")), same([1, 1, 1, 1])...
    elseif m == "blr"; X = reduce(vcat, V(r)' for r in D["X"]); return lin(X, f("y"); σd = half(Normal(0, 10)), βd = iid(10.0, size(X, 2)))
    elseif m == "diamonds"; X = reduce(hcat, V(r) for r in D["X"])'[:, 2:end]; X = X .- mean(X; dims = 1); Y = f("Y"); F = qr([X ones(size(X, 1))]); c = (F.Q' * Y)[1:size(X, 2)+1]; return diamonds(Matrix(F.R), c, sum(abs2, Y - F.Q[:, 1:length(c)] * c), length(Y)), same([size(X, 2), 1, 1])...
    elseif m in ("dogs", "dogs_hierarchical"); Y = reduce(vcat, Int.(r)' for r in D["y"]); T = size(Y, 2)
        sh = hcat(zeros(size(Y, 1)), cumsum(Y; dims = 2)[:, 1:T-1]); av = hcat(zeros(size(Y, 1)), cumsum(1 .- Y; dims = 2)[:, 1:T-1])
        return m == "dogs" ? (logitreg([ones(length(Y)) vec(av) vec(sh)], vec(Y), iid(100.0, 3)), same([3])...) : (dogs_hier(vec(sh), vec(av), vec(Y)), same([1, 1])...)
    elseif m == "dugongs_model"; return dugongs(f("x"), f("Y")), same([1, 1, 1, 1])...
    elseif m == "eight_schools_centered"; J = D["J"]; return schools_c(f("y"), f("sigma")), [1, 1, J], [3, 1, 2]
    elseif m == "eight_schools_noncentered"; return schools_nc(f("y"), f("sigma")), same([D["J"], 1, 1])...
    elseif m == "garch11"; return garch(f("y"), D["sigma1"]), same([1, 1, 1, 1])...
    elseif m == "GLM_Binomial_model"; x = f("year"); return binreg([ones(length(x)) x x .^ 2], i("C"), i("N"), iid(100.0, 3)), same([3])...
    elseif m == "GLMM1_model"; J = D["nsite"]; return glmm1(i("obs"), i("obssite"), J), [1, 1, J], [3, 1, 2]
    elseif m == "GLMM_Poisson_model"; x = f("year"); return glmm_poisson(i("C"), [x x .^ 2 x .^ 3]), [1, 3, 1, length(x)], [1, 2, 4, 3]
    elseif m == "gp_pois_regr"; return gp_pois(f("x"), i("k")), same([1, 1, D["N"]])...
    elseif m == "gp_regr"; return gp_regr(f("x"), f("y")), same([1, 1, 1])...
    elseif m == "irt_2pl"; Y = reduce(hcat, Int.(r) for r in D["y"]); return irt(Y), same([1, size(Y, 1), 1, size(Y, 2), 1, 1, size(Y, 2)])...
    elseif m == "low_dim_gauss_mix"; return mix2(f("y")), same([2, 2, 1])...
    elseif m == "kilpisjarvi"; return lin([o f("x")], f("y"); βd = MvNormal(V([D["pmualpha"], D["pmubeta"]]), Diagonal(V([D["psalpha"], D["psbeta"]]) .^ 2)))
    elseif startswith(m, "kidscore"); y = f("kid_score")
        m == "kidscore_mom_work" && (w = i("mom_work"); return lin([o w .== 2 w .== 3 w .== 4], y))
        m == "kidscore_momhs" && return lin([o f("mom_hs")], y; σd = c25); q = f("mom_iq"); m == "kidscore_momiq" && return lin([o q], y; σd = c25); h = f("mom_hs")
        m == "kidscore_momhsiq" && return lin([o h q], y; σd = c25); m == "kidscore_interaction" && return lin([o h q h .* q], y; σd = c25)
        a, b = m == "kidscore_interaction_c" ? (h .- mean(h), q .- mean(q)) : m == "kidscore_interaction_c2" ? (h .- 0.5, q .- 100) : (z(h) ./ 2, z(q) ./ 2)
        return lin([o a b a .* b], y)
    elseif m == "earn_height"; return lin([o f("height")], f("earn"))
    elseif occursin("earn_", m); h = f("height"); y = m == "log10earn_height" ? log10.(f("earn")) : log.(f("earn")); m in ("log10earn_height", "logearn_height") && return lin([o h], y); g = f("male")
        return m == "logearn_height_male" ? lin([o h g], y) : m == "logearn_logheight_male" ? lin([o log.(h) g], y) : m == "logearn_interaction" ? lin([o h g h .* g], y) : lin([o z(h) g z(h) .* g], y)
    elseif occursin("mesquite", m); w, a, b, c = f("weight"), f("diam1"), f("diam2"), f("canopy_height"); vol, ar, sh = log.(a .* b .* c), log.(a .* b), log.(a ./ b)
        m == "logmesquite_logvolume" && return lin([o vol], log.(w)); g = f("group"); m == "logmesquite_logva" && return lin([o vol ar g], log.(w)); t = f("total_height")
        m == "logmesquite_logvash" && return lin([o vol ar sh log.(t) g], log.(w)); de = f("density"); m == "logmesquite_logvas" && return lin([o vol ar sh log.(t) log.(de) g], log.(w))
        return m == "mesquite" ? lin([o a b c t de g], w) : lin([o log.(a) log.(b) log.(c) log.(t) log.(de) g], log.(w))
    elseif m == "nes"; a = i("age_discrete"); return lin([o f("real_ideo") f("race_adj") a .== 2 a .== 3 a .== 4 f("educ1") f("gender") f("income")], f("partyid7"))
    elseif m == "sesame_one_pred_a"; return lin([o f("encouraged")], f("watched"))
    elseif m == "nes_logit_model"; return logitreg([o f("income")], i("vote"), flat(2)), same([2])...
    elseif m == "wells_dist"; return logitreg([o f("dist")], i("switched"), flat(2)), same([2])...
    elseif m == "wells_dist100_model"; return logitreg([o f("dist") ./ 100], i("switched"), flat(2)), same([2])...
    elseif m == "radon_pooled"; return lin([o f("floor_measure")], f("log_radon"); σd = hn, βd = iid(10.0, 2))
    elseif startswith(m, "radon"); y, c, J = f("log_radon"), i("county_idx"), D["J"]; m == "radon_partially_pooled_centered" && return radon_pp(y, c, J), [1, 1, 1, J], [4, 1, 2, 3]; fl = f("floor_measure")
        m == "radon_hierarchical_intercept_noncentered" && return radon_hier(y, c, f("log_uppm"), fl, J), same([J, 2, 1, 1, 1])...
        m == "radon_variable_intercept_centered" && return radon_vi(y, c, fl, J), [1, 1, 1, 1, J], [5, 4, 1, 2, 3]
        m == "radon_variable_slope_noncentered" && return radon_vs(y, c, fl, J), same([1, J, 1, 1, 1])...
        m == "radon_variable_intercept_slope_noncentered" && return radon_vis(y, c, fl, J), same([1, 1, 1, J, J, 1, 1])...
    elseif m == "rats_model"; N = D["N"]; return rats(f("y"), i("rat"), f("x") .- D["xbar"], N), [1, 1, 1, 1, 1, N, N], [6, 7, 1, 2, 3, 4, 5]
    elseif startswith(m, "seeds"); I = D["I"]; x1, x2 = f("x1"), f("x2"); X = [ones(I) x1 x1 .* x2 x2]
        return m == "seeds_model" ? (seeds(i("n"), i("N"), X, :bugs), same([4, 1, I])...) : (seeds(i("n"), i("N"), X, m == "seeds_centered_model" ? :centred : :plain), [4, 1, I], [1, 3, 2])
    elseif m == "surgical_model"; return surgical(i("r"), i("n")), same([1, 1, D["N"]])...
    elseif m == "pilots"; G, S = D["n_groups"], D["n_scenarios"]; return pilots(f("y"), i("group_id"), i("scenario_id"), G, S), [1, 1, 1, 1, 1, G, S], [6, 7, 1, 2, 3, 4, 5]
    end
    return nothing
end
"Index vector P with `q_stan = q_turing[P]`."
function permutation(blocks, order)
    s = cumsum([0; blocks]); return reduce(vcat, collect(s[b]+1:s[b+1]) for b in order)
end
load(name, model, dir) = port(model, JSON.parsefile(joinpath(dir, name * ".data.json")))
end
