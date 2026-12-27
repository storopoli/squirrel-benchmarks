# Runs CmdStan at its default settings, one chain per process, and keeps the draws and the
# gradients that Stan itself writes to its diagnostic file.
# usage: julia worker.jl <exe dir> <data dir> <out dir> <chains> <index.tsv>
using Serialization, Printf
const EXE, DATA, OUTD, NCH, IDX = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), ARGS[5]
function readdiag(file)
    cols = String[]; rows = Vector{Float64}[]; warm = samp = NaN
    for l in eachline(file)
        if startswith(l, '#')
            m = match(r"([\d.eE+-]+) seconds \((Warm-up|Sampling)\)", l); m === nothing && continue
            m[2] == "Sampling" ? (samp = parse(Float64, m[1])) : (warm = parse(Float64, m[1]))
        elseif isempty(cols); cols = String.(split(l, ',')); else push!(rows, parse.(Float64, split(l, ','))); end
    end
    A = reduce(hcat, rows); ns = findlast(endswith("__"), cols); d = (length(cols) - ns) ÷ 3
    @assert cols[ns+1+d] == "p_" * cols[ns+1] && cols[ns+1+2d] == "g_" * cols[ns+1]
    col(n) = A[findfirst(==(n), cols), :]
    # Stan stores the gradient of the potential energy, i.e. minus the score
    (; Q = A[ns+1:ns+d, :], G = -A[ns+2d+1:ns+3d, :], lp = col("lp__"), gs = Int(sum(col("n_leapfrog__"))), gw = 0,
       div = Int(sum(col("divergent__"))), maxtree = count(>=(10), col("treedepth__")), step = A[findfirst(==("stepsize__"), cols), 1], warm, samp)
end
save(f, r) = (serialize(f * ".part", r); mv(f * ".part", f; force = true))      # never leaves half a file
jobs = [(String.(split(l, '\t')[1:2])..., b) for b in 1:10:NCH for l in eachline(IDX)]     # blocks of 10 chains
for (name, model, b) in jobs
    try mkdir(joinpath(OUTD, "$name.$b.lock")); catch; continue; end                 # atomic claim
    t0 = time(); bad = 0; ndiv = 0
    for c in b:min(b + 9, NCH)
        tmp = joinpath(OUTD, "$name.$c.diag.csv"); out = joinpath(OUTD, "$name.$c.out.csv")
        try
            run(pipeline(`$(joinpath(EXE, model)) sample data file=$(joinpath(DATA, name * ".data.json")) random seed=$(20261224 + c) id=$c output file=$out diagnostic_file=$tmp refresh=0 sig_figs=18`; stdout = devnull, stderr = joinpath(OUTD, "$name.$c.err")))
            r = readdiag(tmp); size(r.Q, 2) == 1000 || error("$(size(r.Q, 2)) draws"); save(joinpath(OUTD, "$name.$c.jls"), r); ndiv += r.div
            rm(joinpath(OUTD, "$name.$c.err"); force = true)
        catch ex; bad += 1; println("FAIL $name $c ", first(sprint(showerror, ex), 150)); end
        rm(tmp; force = true); rm(out; force = true)
    end
    @printf("%-52s chains %d+ failed %d divergent %d  %.1fs\n", name, b, bad, ndiv, time() - t0); flush(stdout)
end
