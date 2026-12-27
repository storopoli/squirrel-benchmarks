# The precision of the end points of 90% intervals after fewer draws: the first 100, 200 and 500 draws of every chain, and all
# 1,000, in the first and last coordinate of the posteriors whose chains agree.
# Columns: posterior, coordinate, level, draws, spread over the chains of the plain end point, of the corrected one and of the one by the
# rule of the paper, in posterior standard deviations.
# usage: julia draws.jl <draws dir> <dump dir> <by_posterior.tsv> <out.tsv> <chains> <part> <parts>
include("invert.jl")
const DR, DU, BYP, OUT = ARGS[1:4]; const NCH, PART, PARTS = parse.(Int, ARGS[5:7])
names = [String(split(l, '\t')[1]) for l in eachline(BYP) if endswith(l, r"good|low")]
open(OUT, "w") do io
    for (i, name) in enumerate(names)
        i % PARTS == PART || continue; ch = [deserialize(joinpath(DR, "$name.$c.jls")) for c in 1:NCH if isfile(joinpath(DR, "$name.$c.jls"))]; dump = deserialize(joinpath(DU, "$name.jls"))
        for o in dump[unique([1, length(dump)])]
            sd = std(reduce(vcat, c.Q[o.j, :] for c in ch))
            for n in (100, 200, 500, 1000)
                E = map(ch) do c
                    x = c.Q[o.j, 1:n]; H = halves(c.Q[:, 1:n], c.G[:, 1:n], o.j); [(a = quantile(x, p); (a, solve(H, p, a, std(x)), squirrel(H, p, x))) for p in (0.05, 0.95)]
                end
                for (k, p) in enumerate(("0.05", "0.95")); @printf(io, "%s\t%d\t%s\t%d\t%.8g\t%.8g\t%.8g\n", name, o.j, p, n, (std(e[k][m] for e in E) / sd for m in 1:3)...); end
            end
        end
        flush(io)
    end
end
