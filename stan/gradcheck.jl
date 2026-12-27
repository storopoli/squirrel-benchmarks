# Compares the gradients a sampler stored with BridgeStan's, at 5 stored draws from every chain.
# A chain that disagrees is listed with its log density and with what a change of one coordinate by one unit in the last place
# does to the gradient (the largest relative change over the coordinates), which tells an ill-conditioned gradient from a wrong one.
# usage: julia gradcheck.jl <index.tsv> <draws dir> <data dir> <dir with <model>_model.so>...
using Libdl, Printf, LinearAlgebra, Serialization
const IDX, DRAWS, DATA, DIRS = ARGS[1], ARGS[2], ARGS[3], ARGS[4:end]
rel(a, b) = norm(a .- b) / max(norm(b), 1)
function check(name, model, files)
    lib = dlopen(joinpath(first(d for d in DIRS if isfile(joinpath(d, "$(model)_model.so"))), "$(model)_model.so")); e = Ref{Cstring}(C_NULL)
    h = ccall(dlsym(lib, :bs_model_construct), Ptr{Cvoid}, (Cstring, Cuint, Ptr{Cstring}), joinpath(DATA, "$name.data.json"), 1, e); f = dlsym(lib, :bs_log_density_gradient); v = Ref(0.0)
    gradient(x) = (g = zeros(length(x)); rc = ccall(f, Cint, (Ptr{Cvoid}, Bool, Bool, Ptr{Float64}, Ref{Float64}, Ptr{Float64}, Ptr{Cstring}), h, true, true, x, v, g, e); rc == 0 ? g : fill(Inf, length(x)))
    w = 0.0; n = 0; odd = String[]
    for (c, file) in files
        r = deserialize(file); N = size(r.Q, 2); I = [N ÷ 10 + (k - 1) * (N ÷ 5) for k in 1:5]; m, k = findmax(i -> rel(r.G[:, i], gradient(r.Q[:, i])), I); w = max(w, m); n += length(I); m < 1e-6 && continue
        x = r.Q[:, I[k]]; g = gradient(x); ulp = maximum(j -> (y = copy(x); y[j] = nextfloat(y[j]); rel(gradient(y), g)), eachindex(x)); gradient(x)
        push!(odd, @sprintf("    chain %d: relative difference %.1e, log density %.1e, one unit in the last place %.1e", c, m, v[], ulp))
    end
    w, n, odd
end
ok = 0; bad = 0; absent = String[]
for l in eachline(IDX)
    name, model = String.(split(l, '\t')); fs = filter(x -> isfile(x[2]), [(c, joinpath(DRAWS, "$name.$c.jls")) for c in 1:count(startswith("$name."), readdir(DRAWS))])
    isempty(fs) && (push!(absent, name); continue)
    w, n, odd = check(name, model, fs); w < 1e-6 ? (global ok += 1) : (global bad += 1); @printf("%s %-52s %3d draws, largest relative difference %.1e\n", w < 1e-6 ? "ok " : "BAD", name, n, w); foreach(println, odd)
end
println("agree $ok, disagree $bad, no draws for $(length(absent)): ", join(absent, ", "))
