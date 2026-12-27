"""Joins the results of the first benchmark into the files in data/.
usage: python3 combine.py <work dir with res.<group>/ and ess.<group>.tsv> <out dir>"""
import glob, math, statistics as st, sys
W, OUT = sys.argv[1:]
H = "posterior\td\treplicates\tcoordinate\tfunctional\tvar_plain\tvr_corrected\tvr_guarded\tvr_zv1\tvr_zv2\tz_corrected\tz_guarded\tgrads_per_draw\trhat\test_over_actual_var\n"
read = lambda d: [l.split("\t") for f in sorted(glob.glob(f"{W}/{d}/*.tsv")) for l in open(f)]
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
out = []
for g in ("main", "hard", "holdout"):
    ess = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(f"{W}/ess.{g}.tsv")}
    rows = read(f"res.{g}")
    open(f"{OUT}/{g}.tsv", "w").write(H + "".join("\t".join(r) for r in rows))
    for n in sorted({r[0] for r in rows}):
        q = [r for r in rows if r[0] == n and r[4][0] == "q"]
        out.append((g, n, int(q[0][1]), ess[n], gm([float(r[7]) for r in q]), min(float(r[7]) for r in q)))
open(f"{OUT}/main_200draws.tsv", "w").write(H + "".join("\t".join(r) for r in read("res200.main")))
with open(f"{OUT}/by_posterior.tsv", "w") as f:
    f.write("set\tposterior\td\tworst_ESS_per_1000\tquantile_vr_geomean\tquantile_vr_min\n")
    for g, n, d, e, v, m in sorted(out, key=lambda o: (o[0], o[4])): f.write(f"{g}\t{n}\t{d}\t{e:.0f}\t{v:.4g}\t{m:.4g}\n")
for name, ok in (("ESS >= 100", True), ("ESS < 100", False)):
    P = [o for o in out if (o[3] >= 100) == ok]
    if P: print(f"{name}: {len(P)} posteriors, median gain {st.median(o[4] for o in P):.3g}, smallest {min(o[4] for o in P):.3g}")
