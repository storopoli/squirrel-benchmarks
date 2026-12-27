# Runs Turing's NUTS with the default settings of Stan: 1,000 warmup iterations and a target acceptance rate of 0.8. The tree
# depth (10), the diagonal metric, the warmup windows and the starting values, uniform on (-2, 2), are the same in both programs.
# Keeps, for each draw, the unconstrained parameters and the gradient the sampler already holds. Output has the same layout as the Stan worker's.
# usage: julia --project=. worker.jl <index.tsv> <data dir> <out dir> <chains>
include("models.jl")
using .Ports, Turing, Random, Serialization, Printf, LinearAlgebra, ADTypes
import Mooncake
BLAS.set_num_threads(1); Turing.setprogress!(false)
const WARMUP, δ = 1000, 0.8
const IDX, DATA, OUTD, NCH = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4])
function chain(m, P, d, seed)
    Q = zeros(d, 1000); G = zeros(d, 1000); lp = zeros(1000); n = Ref(0); steps = Ref(0); ndiv = Ref(0); deep = Ref(0); ε = Ref(0.0); t1 = Ref(0.0)
    # AdvancedHMC stores the gradient of the potential energy, i.e. minus the score
    function keep(rng, model, sampler, transition, state, i; kw...)
        n[] += 1; k = n[]; z = state.z; s = transition.stats; k == 1 && (t1[] = time())
        Q[:, k] = z.θ[P]; G[:, k] = .-z.ℓπ.gradient[P]; lp[k] = z.ℓπ.value
        steps[] += s.n_steps; ndiv[] += s.numerical_error; deep[] += s.tree_depth >= 10; ε[] = s.step_size
    end
    alg = d > 30 ? NUTS(WARMUP, δ; adtype = AutoMooncake(; config = nothing)) : NUTS(WARMUP, δ); t0 = time()
    sample(Xoshiro(seed), m, alg, 1000; callback = keep, progress = false, verbose = false)
    n[] == 1000 || error("callback saw $(n[]) draws")
    (; Q, G, lp, gs = steps[], gw = 0, div = ndiv[], maxtree = deep[], step = ε[], warm = t1[] - t0, samp = time() - t1[])
end
save(f, r) = (serialize(f * ".part", r); mv(f * ".part", f; force = true))      # never leaves half a file
claim(f) = try mkdir(joinpath(OUTD, f * ".lock")); true; catch; false; end        # atomic
function block(name, p, b)
    claim("$name.$b") || return
    t0 = time(); bad = 0; ndiv = 0; m, blocks, order = p; P = Ports.permutation(blocks, order)
    for c in b:min(b + 9, NCH)
        try r = chain(m, P, length(P), 20261224 + c); save(joinpath(OUTD, "$name.$c.jls"), r); ndiv += r.div
        catch ex; bad += 1; println("FAIL $name $c ", first(replace(sprint(showerror, ex), '\n' => ' '), 250)); end
    end
    @printf("%-52s chains %d+ failed %d divergent %d  %.1fs\n", name, b, bad, ndiv, time() - t0); flush(stdout)
end
# First pass: one process per posterior, so each model is compiled once. Second pass: help with what is left.
for pass in 1:2, l in eachline(IDX)
    name, model = String.(Base.split(l, '\t')); all(b -> isdir(joinpath(OUTD, "$name.$b.lock")), 1:10:NCH) && continue     # nothing left
    p = Ports.load(name, model, DATA); p === nothing && (println("NOPORT $name"); continue)
    pass == 1 && !claim(name) && continue
    for b in 1:10:NCH; block(name, p, b); end
end
