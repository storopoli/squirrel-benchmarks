# Compares each Turing port with the Stan program it copies, through BridgeStan: log density up to a
# constant, and gradient, at random unconstrained points.
# Exits with 1 if a port differs or cannot be checked.
# usage: julia --project=. verify.jl <index.tsv> <data dir> <part> <parts> <dir with <model>_model.so>...
include("models.jl")
using .Ports, Turing, DynamicPPL, LogDensityProblems, ADTypes, Libdl, LinearAlgebra, Random, Statistics, Printf
const IDX, DATA = ARGS[1], ARGS[2]; const PART, PARTS = parse.(Int, ARGS[3:4]); const DIRS = ARGS[5:end]
function stan(model, data)
    lib = dlopen(joinpath(first(d for d in DIRS if isfile(joinpath(d, "$(model)_model.so"))), "$(model)_model.so")); e = Ref{Cstring}(C_NULL)
    h = ccall(dlsym(lib, :bs_model_construct), Ptr{Cvoid}, (Cstring, Cuint, Ptr{Cstring}), data, 1, e); h == C_NULL && error(unsafe_string(e[]))
    d = Int(ccall(dlsym(lib, :bs_param_unc_num), Cint, (Ptr{Cvoid},), h)); f = dlsym(lib, :bs_log_density_gradient)
    d, q -> (g = zeros(d); v = Ref(0.0); rc = ccall(f, Cint, (Ptr{Cvoid}, Bool, Bool, Ptr{Float64}, Ref{Float64}, Ptr{Float64}, Ptr{Cstring}), h, true, true, q, v, g, e); rc == 0 ? (v[], g) : (NaN, g))
end
const FAILED = Ref(0); bad(s) = (FAILED[] += 1; println(s))
function check(name, model)
    p = Ports.load(name, model, DATA); p === nothing && return println("NOPORT $name")
    m, blocks, order = p; P = Ports.permutation(blocks, order)
    vi = DynamicPPL.link(DynamicPPL.VarInfo(Xoshiro(1), m), m)
    ℓ = DynamicPPL.LogDensityFunction(m, DynamicPPL.getlogjoint_internal, vi; adtype = AutoForwardDiff())
    d, s = stan(model, joinpath(DATA, name * ".data.json")); LogDensityProblems.dimension(ℓ) == d == sum(blocks) || return bad("BAD    $name dimension Turing $(LogDensityProblems.dimension(ℓ)) Stan $d blocks $(sum(blocks))")
    rng = Xoshiro(2); off = Float64[]; err = 0.0; big = 1.0
    for _ in 1:200
        qs = 0.5 .* randn(rng, d); vs, gs = s(qs); isfinite(vs) || continue
        q = zeros(d); q[P] = qs; vt, gt = LogDensityProblems.logdensity_and_gradient(ℓ, q); isfinite(vt) || return bad("BAD    $name Turing log density $vt where Stan has $vs")
        push!(off, vt - vs); big = max(big, abs(vs)); err = max(err, norm(gt[P] .- gs) / max(norm(gs), 1)); length(off) == 6 && break
    end
    spread = maximum(abs, off .- off[1]) / big; ok = length(off) >= 4 && spread < 1e-11 && err < 1e-9; ok || (FAILED[] += 1)
    @printf("%s %-52s d %-4d points %d  offset %.6g  spread %.1e  gradient %.1e\n", ok ? "ok    " : "BAD   ", name, d, length(off), off[1], spread, err)
end
for (i, l) in enumerate(eachline(IDX))
    i % PARTS == PART || continue; name, model = String.(Base.split(l, '\t'))
    try check(name, model); catch ex; bad("ERROR  $name " * first(replace(sprint(showerror, ex), '\n' => ' '), 300)); end; flush(stdout)
end
exit(FAILED[] == 0 ? 0 : 1)
