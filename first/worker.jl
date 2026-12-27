# The first benchmark: samples with our own NUTS (estimator/nuts.jl), four long chains per posterior, with BridgeStan for the density.
# The seeds come from Julia's `hash`, which can change from one Julia version to the next. The published results used 1.13.4.
# usage: julia worker.jl <dir with <model>_model.so and <posterior>.data.json> <out dir> <draws per chain> <index.tsv>
include(joinpath(@__DIR__, "..", "estimator", "nuts.jl")); using .Core, Serialization, Libdl, Random, Statistics, LinearAlgebra, Printf
BLAS.set_num_threads(1); const DIR, OUTD, NDRAW = ARGS[1], ARGS[2], parse(Int, ARGS[3])
struct Model; h::Ptr{Cvoid}; f::Ptr{Cvoid}; d::Int; end
function load(name, model)
    lib = dlopen(joinpath(DIR, model * "_model.so")); err = Ref{Cstring}(C_NULL)
    h = ccall(dlsym(lib, :bs_model_construct), Ptr{Cvoid}, (Cstring, Cuint, Ptr{Cstring}), joinpath(DIR, name * ".data.json"), 1, err)
    h == C_NULL && error(unsafe_string(err[])); Model(h, dlsym(lib, :bs_log_density_gradient), ccall(dlsym(lib, :bs_param_unc_num), Cint, (Ptr{Cvoid},), h))
end
function (m::Model)(q::Vector{Float64})
    g = zeros(m.d); v = Ref(0.0); e = Ref{Cstring}(C_NULL)
    rc = ccall(m.f, Cint, (Ptr{Cvoid}, Bool, Bool, Ptr{Float64}, Ref{Float64}, Ptr{Float64}, Ptr{Cstring}), m.h, true, true, q, v, g, e)
    (rc != 0 || !isfinite(v[]) || !all(isfinite, g)) ? (-Inf, zeros(m.d)) : (v[], g)
end
init(rng, m) = (for _ in 1:500; q = 4 .* rand(rng, m.d) .- 2; isfinite(m(q)[1]) && return q; end; error("no init"))
jobs = [(split(l, '\t')..., c) for c in 1:4 for l in eachline(ARGS[4])]
for (name, model, c) in jobs
    out = joinpath(OUTD, "$name.$c.jls")
    try mkdir(out * ".lock"); catch; continue; end          # atomic claim
    try
        t0 = time(); m = load(name, model); rng = Xoshiro(hash((String(name), c)))
        r = Core.nuts(rng, m, init(rng, m); N = NDRAW)
        serialize(out * ".part", (; name = String(name), chain = c, r.Q, r.G, r.gs, r.gw)); mv(out * ".part", out; force = true)      # never leaves half a file
        @printf("%-46s c%d d=%-3d grads/draw %.1f warmup %d  %.1fs\n", name, c, m.d, r.gs / NDRAW, r.gw, time() - t0)
    catch ex; println("FAIL $name $c ", sprint(showerror, ex)[1:min(end, 150)]); end
    flush(stdout)
end
