# Reweighting and thinning of a chain by its kernel Stein discrepancy, for comparison with est.jl.
# X, S: d×n draws and scores, as in est.jl.
module Stein
using LinearAlgebra, Statistics
export rescale, stein_kernel, simplex_weights, signed_weights, thin, weighted_quantile

"Squared distances between the columns of Z."
function sqdist(Z)
    G = Z'Z; g = diag(G)
    return max.(g .+ g' .- 2 .* G, 0.0)
end
"Median of the distances between different draws."
function median_distance(X)
    D = sqdist(X); n = size(D, 1)
    return sqrt(median([D[i, k] for k in 2:n for i in 1:k-1]))
end
"""The draws and scores in new coordinates, because the kernels depend on the units of the parameters.
`:std`: every coordinate is divided by its mean absolute deviation, as the software of Riabiz et al. (2022) does by default.
`:wh`: the draws are whitened with their covariance matrix."""
function rescale(X, S, kind)
    Y = X .- mean(X; dims = 2)
    if kind == :std
        c = mean(abs.(Y); dims = 2); all(>(0), c) || error("a coordinate is constant"); return Y ./ c, S .* c
    elseif kind == :wh
        L = cholesky(Symmetric(cov(X; dims = 2))).L; return L \ Y, L'S
    end
    throw(ArgumentError("unknown scaling $kind"))
end
"""Langevin Stein kernel matrix k_p(xᵢ, xₖ) for one of three base kernels, with ℓ the median distance between the draws.
`:imq_id`, `:imq_med`: (1 + |x-y|²)^(-1/2) and (1 + |x-y|²/ℓ²)^(-1/2) (Riabiz et al. 2022).
`:rbf_med`: exp(-|x-y|²/ℓ²) (Liu and Lee 2017)."""
function stein_kernel(X, S, kind)
    kind in (:imq_id, :imq_med, :rbf_med) || throw(ArgumentError("unknown kernel $kind"))
    d, n = size(X); SS = S'S; R = sqdist(X); XS = X'S; a = diag(XS)       # (x-y)·(s_x-s_y) = a_x + a_y - x·s_y - y·s_x
    ℓ = kind == :imq_id ? 1.0 : median_distance(X); h = ℓ > 0 ? ℓ^2 : 1.0
    if kind == :rbf_med
        K = exp.(-R ./ h) .* (SS .+ (2 / h) .* (a .+ a' .- XS .- XS') .+ 2d / h .- 4 .* R ./ h^2)
    else
        u = 1 .+ R ./ h; K = @. (d + a + a' - XS - XS') / h / u^1.5 - 3 * R / h^2 / u^2.5 + SS / sqrt(u)
    end
    return Symmetric((K .+ K') ./ 2)
end

"""Weights w ≥ 0 with sum 1 that minimise wᵀKw. They are proportional to the minimiser of vᵀKv/2 - Σv over v ≥ 0, which a
primal-dual interior point method with Mehrotra's correction finds. It stops when wᵀKw is within a fraction `tol` of the minimum. In one or two dimensions the minimum is flat, and a smaller
`tol` gives less even weights, which are worse for an indicator function."""
function simplex_weights(K; kw...)
    # On badly scaled posteriors K is singular up to rounding errors. Then try again with a small jitter, and a larger one if needed.
    for jitter in (0.0, 1e-10, 1e-8, 1e-6)
        try return interior_point(K, jitter; kw...) catch ex; ex isa Union{PosDefException,ErrorException} || rethrow(); end
    end
    error("the quadratic program did not converge")
end
"The interior point method, with `jitter` times the mean of the diagonal of K added to the diagonal."
function interior_point(K, jitter; tol = 1e-4, maxiter = 100)
    n = size(K, 1); D = mean(diag(K)); H = Matrix(K) ./ D; H[diagind(H)] .+= jitter
    v = fill(n / max(sum(H), n * 1e-12), n); z = max.(H * v .- 1, 1.0)
    step(x, dx) = minimum(dx[i] < 0 ? -x[i] / dx[i] : Inf for i in eachindex(x))
    for _ in 1:maxiter
        r = H * v .- 1 .- z; gap = dot(v, z)                     # at a feasible point the objective is at most `gap` too high
        gap <= tol * sum(v) / 2 && maximum(abs, r) <= tol && return v ./ sum(v)
        M = copy(H); for i in 1:n; M[i, i] += z[i] / v[i]; end; C = cholesky!(Symmetric(M)); μ = gap / n
        dv = C \ (-r .- z); dz = -z .- z ./ v .* dv; α = min(1.0, step(v, dv), step(z, dz))
        σ = (dot(v .+ α .* dv, z .+ α .* dz) / gap)^3; t = (σ * μ .- dv .* dz) ./ v
        dv = C \ (-r .- z .+ t); dz = -z .+ t .- z ./ v .* dv; α = min(1.0, 0.995 * step(v, dv), 0.995 * step(z, dz))
        v .+= α .* dv; z .+= α .* dz
    end
    error("the quadratic program did not converge")
end
"Weights with sum 1 of either sign: a normalised control functional. `ridge` is relative to the mean of the diagonal."
function signed_weights(K; ridge = 1e-6)
    H = Matrix(K); H[diagind(H)] .+= ridge * mean(diag(K)); v = cholesky(Symmetric(H)) \ ones(size(H, 1))
    return v ./ sum(v)
end
"Greedy Stein thinning: weights of the draws after each number of selections in `ms`. Draws may be selected again."
function thin(K, ms)
    n = size(K, 1); score = diag(K) ./ 2; count = zeros(n); out = Vector{Float64}[]
    for m in 1:maximum(ms)
        i = argmin(score); count[i] += 1; score .+= @view K[:, i]
        m in ms && push!(out, count ./ m)
    end
    return out
end
"Quantile of a weighted sample, interpolated between the midpoints of the steps of its distribution function."
function weighted_quantile(x, w, p)
    o = sortperm(x); xs = x[o]; c = cumsum(w[o]) .- w[o] ./ 2
    k = searchsortedfirst(c, p); k == 1 && return xs[1]; k > length(c) && return xs[end]
    c[k] == c[k-1] && return xs[k]
    return xs[k-1] + (p - c[k-1]) / (c[k] - c[k-1]) * (xs[k] - xs[k-1])
end
end
