# worst-coordinate ESS per 1000 draws of plain NUTS, to relate failures to the usual diagnostic
# usage: julia ess.jl <draws dir> <index.tsv>
using Serialization, Statistics, Printf
bm(x) = (b = 250; v = var([mean(@view x[(i-1)*b+1:i*b]) for i in 1:length(x)÷b]) * b; var(x) / v * 1000)
const dir, idx = ARGS
for l in eachline(idx)
    n = split(l, '\t')[1]; all(isfile("$dir/$n.$c.jls") for c in 1:4) || continue
    X = reduce(hcat, deserialize("$dir/$n.$c.jls").Q for c in 1:4); @printf("%s\t%.0f\n", n, minimum(bm(X[j, :]) for j in axes(X, 1)))
end
