# Formats the results in data/ for the LaTeX paper. Run it again whenever a file in data/ changes.
# usage: julia latex_numbers.jl <paper folder>
# writes to the paper folder: numbers.tex, with the numbers that \val{...} prints and the rows of the tables, and the files that
# the figures read: data/{gains,draws,scaling,rules}.tsv, data/intervals_{typical,hard}.tsv and data/illustration_{typical,hard}.tsv.
#
# \val{stan.ends_median} is the entry ends_median of data/stan_numbers.toml. To add a file, put it in FILES. RULES
# says how an entry is printed, by its name. An integer without a rule is printed as it is. Any other entry without
# a rule is left out, and LaTeX stops with an error if the paper asks for it.
using TOML, Printf, Statistics, Random
const PAPER = only(ARGS); data(f) = joinpath(dirname(@__DIR__), "data", f); mkpath(joinpath(PAPER, "data"))
for f in ("scaling", "illustration_typical", "illustration_hard"); cp(data("$f.tsv"), joinpath(PAPER, "data", "$f.tsv"); force = true); end

const FILES = ["stan" => "stan_numbers", "time" => "interval_time", "extra" => "extra_numbers", "exact" => "stan_exact_numbers", "stein" => "stein_numbers", "machine" => "machine", "rules" => "stan_rules_numbers", "turules" => "turing_rules_numbers"]

# ---- how to print a number
dec(x, n) = Printf.format(Printf.Format("%.$(n)f"), round(x, RoundNearestTiesAway; digits = n))              # n decimals
sep(n) = replace(string(round(Int, n)), r"(?<=\d)(?=(\d{3})+$)" => ",")                                      # 12345 -> 12,345
tens(x) = sep(10round(x / 10, RoundNearestTiesAway))
function big(x)            # two significant digits, but small numbers keep their decimals: 12345.6 -> 12,000
    x < 0.01 && return dec(x, 4); x < 0.1 && return dec(x, 3); x < 1 && return dec(x, 2); x < 9.95 && return dec(x, 1)
    x < 99.5 && return dec(x, 0); e = floor(Int, log10(x)) - 1; sep(round(x / 10.0^e, RoundNearestTiesAway) * 10.0^e)
end
word(n) = n > 9 ? sep(n) : ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")[n+1]
span(v, f) = (a = f(minimum(v)); b = f(maximum(v)); a == b ? a : "$a to $b")                                # a range
sci(x) = (e = floor(Int, log10(x)); "\$$(dec(x / 10.0^e, 1)) \\cdot 10^{$e}\$")
const RULES = [r"^seconds_" => x -> dec(x, 1), r"plain_sd$" => x -> dec(x, 3), r"corr(ected)?_sd$" => x -> dec(x, 4),
    r"_shift_largest$" => x -> dec(x, 2), r"_misses$|_shift_over2$|_used$" => x -> dec(x, 1), r"_shift_sd$" => x -> dec(x, 2), r"(z|ref_corr|ref_plain|bias)_over2$|outlier_.*_z$|ratio_max$" => x -> dec(x, 1),                         # percentages and z values
    r"est_over_actual|inv_ratio|in_sd$|ratio_min$" => x -> dec(x, 2), r"percent$|correction_ms$" => x -> dec(x, 0),
    r"ends_.*_worst$" => x -> dec(x, 2), r"_worst$" => x -> dec(x, 1), r"_geomean$" => x -> dec(x, 1), r"rmse|shift_max$" => sci, r"interval_ms$" => (x -> dec(x, 0)), r"(gain_mse|median|min|max|q\d\d|squirrel|zv\d)$" => big]     # the last ones are gains
function show_number(k, v)
    v isa String && return v
    for (r, f) in RULES; occursin(r, k) && return f(float(v)); end
    v isa Integer ? sep(v) : nothing
end

# ---- the entries of the .toml files
const VAL = Dict{String,String}(); const N = Dict(p => TOML.parsefile(data(f * ".toml")) for (p, f) in FILES)
for (p, _) in FILES, (k, v) in N[p]; s = show_number(k, v); s === nothing || (VAL["$p.$k"] = s); end

# ---- numbers that are computed from other entries
S, X, E = N["stan"], N["extra"], N["exact"]
table(f) = (t = [split(l, '\t') for l in eachline(data(f))]; h = String.(t[1]); [Dict(zip(h, String.(r))) for r in t[2:end]]); num(x) = parse(Float64, x)
VAL["stan.good_worst_factor"] = dec(1 / S["good_min"], 1); VAL["stan.low_worst_factor"] = dec(1 / S["low_min"], 1)
VAL["extra.unguarded_worst_factor"] = big(1 / X["unguarded_min"]); VAL["extra.marginal_worst_factor"] = big(1 / X["marginal_min"])
VAL["stan.agreeing_posteriors"] = sep(S["good_posteriors"] + S["low_posteriors"])
VAL["exact.success_posteriors"] = word(E["posteriors"] - E["regressions"] - 1); VAL["exact.expected_over2"] = dec(0.052E["quantiles"], 0)
VAL["stan.sd_ratio"] = dec(S["inv_plain_sd"] / S["inv_corr_sd"], 0); VAL["stan.time_chain_s"] = dec(S["time_warmup_s"] + S["time_sampling_s"], 1)
for k in ("not_linear", "hierarchical"); VAL["stan.$(k)_sd_ratio"] = dec(S["$(k)_ends_plain_sd"] / S["$(k)_ends_corrected_sd"], 0); end
SET = Dict(r["posterior"] => r["data_set"] for r in table("families.tsv"))
FAM = Dict(r["posterior"] => replace(r["family"], " regression" => "") for r in table("families.tsv")); for f in ("linear", "hierarchical", "other"); VAL["families.$f"] = string(count(==(f), values(FAM))); end
# time to correct every coordinate over the time to run the chain, one value per posterior
cost = Dict{String,Vector{Float64}}()
for r in table("stan_check.tsv"); push!(get!(cost, r["posterior"], Float64[]), num(r["d"]) * num(r["correction_s_per_coord"]) / (num(r["warmup_s"]) + num(r["sampling_s"]))); end
chain_s = Dict(r["posterior"] => num(r["warmup_s"]) + num(r["sampling_s"]) for r in table("stan_check.tsv")); VAL["cost.slowest_s"] = dec(maximum(values(chain_s)), 0)
VAL["cost.posteriors"] = string(length(cost)); VAL["cost.over_tenth"] = string(count(>(0.1) ∘ mean, values(cost))); VAL["cost.over_half"] = string(count(>(0.5) ∘ mean, values(cost)))
SC = table("scaling.tsv"); loose = [num(r["bound"]) / num(r["worst_variance_per_draw_basic"]) for r in SC]
VAL["scaling.bound_ratio_min"] = dec(minimum(loose), 0); VAL["scaling.bound_ratio_max"] = dec(maximum(loose), 0)

# ---- cells of the long tables
function short(n)          # the data set in brackets, unless it says nothing new
    (a, b) = split(n, '-'; limit = 2); a == b || a == "nes_logit_data" ? b : "$b ($(replace(a, "_data" => "")))"
end
mono(n) = "\\texttt{" * replace(n, "_" => "\\_\\allowbreak{}") * "}"
just_below(x) = x < 0.9995 ? dec(x, 3) : "\$<1\$"      # a gain that would be printed as 1.00
cells(r) = [sep(num(r["ess"])), dec(num(r["rhat"]), 2), big(num(r["gain_geomean"])), (m = num(r["gain_min"]); 0.995 <= m < 1 ? just_below(m) : big(m)), r["worse"] * "/" * r["quantiles"]]

# ---- the benchmark as a whole, and the posteriors that were not used in development
ST = table("stan_by_posterior.tsv"); GROUP = Dict(r["posterior"] => r["group"] for r in ST); HF = Dict(r["posterior"] => r for r in table("heldout_families.tsv"))
isnew(r) = haskey(HF, r["posterior"]); good = [r for r in ST if r["group"] == "good"]
VAL["bench.largest_d"] = string(maximum(parse(Int, r["d"]) for r in ST)); VAL["bench.low_hierarchical_word"] = word(count(r -> r["group"] == "low" && FAM[r["posterior"]] == "hierarchical", ST))
VAL["stan.low_word"] = word(S["low_posteriors"]); VAL["stan.maxtree_word"] = word(S["maxtree_posteriors"])
VAL["bench.failed_word"] = uppercasefirst(replace(word(S["failed_chains"]), "none" => "no")); VAL["bench.draws_millions"] = big(S["chains"] / 1000); VAL["bench.digits_loss_percent"] = string(ceil(Int, 100(1 - S["digits_ratio_min"])))
VAL["new.candidates"] = string(length(HF)); VAL["exact.mse_worse_word"] = word(E["mse_worse"])
fresh = [num(r["gain_geomean"]) for r in good if isnew(r) && HF[r["posterior"]]["data_used_in_development"] == "no"]
VAL["new.fresh_word"] = word(length(fresh)); VAL["new.dev_not_linear_median"] = big(median(num(r["gain_geomean"]) for r in good if !isnew(r) && FAM[r["posterior"]] != "linear"))
@assert all(FAM[r["posterior"]] != "linear" for r in good if isnew(r) && HF[r["posterior"]]["data_used_in_development"] == "no")
NO = [r["posterior"] for r in good if isnew(r) && FAM[r["posterior"]] == "other"]; VAL["new.known_data_word"] = word(count(n -> HF[n]["data_used_in_development"] == "yes", NO)); VAL["new.wells_word"] = word(count(n -> SET[n] == "wells", NO))
@assert issubset(filter(n -> HF[n]["data_used_in_development"] == "yes", NO), [filter(n -> SET[n] == "wells", NO); "dogs-dogs_log"])
 VAL["new.fresh_data_median"] = big(median(fresh))
zs = [(abs(num(r["z_guarded"])), r["posterior"]) for r in table("stan_all.tsv") if startswith(r["functional"], "q") && GROUP[r["posterior"]] == "good"]
VAL["bench.next_z"] = dec(maximum(z for (z, n) in zs if n != "dogs-dogs_log"), 1); VAL["jump.max_z"] = dec(maximum(zs)[1], 1); VAL["jump.z_four"] = dec(maximum(zs)[1] / sqrt(10), 1)
CK = table("stan_check.tsv"); REF = [abs(num(r[k])) for r in CK if GROUP[r["posterior"]] == "good" && r["z_corr_vs_reference"] != "NaN" for k in ("z_corr_vs_reference", "z_plain_vs_reference")]; VAL["stan.ref_max_word"] = word(ceil(Int, maximum(REF)))

# ---- posteriors with the same or related data are not independent, so the bootstrap draws the groups of families.tsv
sets = sort(unique(SET[r["posterior"]] for r in good)); of_set(R) = [[num(r[2]) for r in R if SET[r[1]] == s] for s in sets]
function boot(G); rng = Xoshiro(1); m = [median(reduce(vcat, G[rand(rng, eachindex(G), length(G))])) for _ in 1:100_000]; big(quantile(m, 0.025)), big(quantile(m, 0.975)); end
QT = table("stan_quantiles.tsv"); ENDS = [r for r in QT if GROUP[r["posterior"]] == "good" && r["level"] != "0.50"]
G1 = of_set([(r["posterior"], r["gain_geomean"]) for r in good]); G2 = of_set([(r["posterior"], r["gain"]) for r in ENDS])
VAL["sets.good"] = string(length(sets)); VAL["sets.names"] = string(length(unique(first(split(r["posterior"], "-")) for r in good))); VAL["sets.median"] = big(median(exp(mean(log.(g))) for g in G1)); VAL["sets.boot_low"], VAL["sets.boot_high"] = boot(G1); VAL["sets.ends_boot_low"], VAL["sets.ends_boot_high"] = boot(G2)
DIM = Dict(r["posterior"] => r["d"] for r in ST)
for (k, f) in ("first" => r -> r["coordinate"] == "1", "last" => r -> r["coordinate"] == DIM[r["posterior"]]); VAL["ends.linear_$k"] = big(median(num(r["gain"]) for r in ENDS if FAM[r["posterior"]] == "linear" && f(r))); end

# ---- standard deviations between groups, and other levels
TG = table("stan_targets.tsv"); SG = [r for r in TG if r["kind"] == "scale"]; g(R) = [num(r["gain"]) for r in R]
VAL["scales.posteriors"] = string(length(unique(r["posterior"] for r in SG))); VAL["scales.quantiles"] = string(length(SG)); VAL["scales.median"] = big(median(g(SG))); VAL["scales.worse"] = string(count(<(1), g(SG)))
above = [n for n in unique(r["posterior"] for r in SG) if maximum(g(r for r in SG if r["posterior"] == n)) >= 3]
VAL["scales.above3_word"] = word(length(above)); VAL["scales.below3"] = string(length(unique(r["posterior"] for r in SG)) - length(above)); VAL["scales.above3_median"] = big(median(g(r for r in SG if r["posterior"] in above)))
for (k, l) in ("05" => ("0.050", "0.950"), "025" => ("0.025", "0.975"), "005" => ("0.005", "0.995"))
    R = [r for r in TG if r["kind"] == "level" && r["level"] in l]; VAL["levels.g$k"] = big(median(g(R))); VAL["levels.worse$k"] = string(count(<(1), g(R))); VAL["levels.n$k"] = string(length(R))
end

# ---- effects of the groups in non-centred models, the normal approximation, and the error bars of the end points
EF = table("stan_effects.tsv"); gm(v) = exp(mean(log.(v))); col(R, k) = [num(r[k]) for r in R]
VAL["effects.probabilities"] = string(length(EF)); VAL["effects.models_word"] = word(length(unique(r["posterior"] for r in EF)))
for (k, c) in ("standardised" => "gain_standardised", "always" => "gain_effect", "rule" => "gain_effect_rule"); VAL["effects.$(k)_median"] = big(median(col(EF, c))); VAL["effects.$(k)_worse"] = string(count(<(1), col(EF, c))); end
let M = sort([gm(num(r["gain_effect_rule"]) for r in EF if r["posterior"] == n) for n in unique(r["posterior"] for r in EF)])
    @assert length(M) == 6 && M[4] < 3 && M[5] > 20; VAL["effects.small"] = span(M[1:4], big); VAL["effects.large"] = replace(span(M[5:6], big), " to " => " and ")
end
NA = table("stan_normal.tsv"); by(n, k) = gm(num(r[k]) for r in NA if r["posterior"] == n); NP = unique(r["posterior"] for r in NA); NL = filter(n -> FAM[n] == "linear", NP); NR = setdiff(NP, NL)
@assert length(NP) == S["good_paired_q_posteriors"] && length(NA) == S["good_paired_q_n"]
for (k, P) in ("all" => NP, "linear" => NL, "other" => NR); VAL["normal.$(k)_posteriors"] = string(length(P)); VAL["normal.$(k)_median"] = big(median(by(n, "gain_mse_normal") for n in P)); VAL["normal.$(k)_squirrel"] = big(median(by(n, "gain_corrected") for n in P)); end
VAL["normal.by_probability"] = big(median(col(NA, "gain_mse_normal"))); VAL["normal.worse"] = string(count(<(1), col(NA, "gain_mse_normal"))); @assert all(by(n, "gain_corrected") > by(n, "gain_mse_normal") for n in NP)
EE = table("stan_end_errors.tsv")
for g in ("good", "low")
    R = [r for r in EE if r["group"] == g]; q = quantile(col(R, "ratio_corrected"), (0.1, 0.5, 0.9)); VAL["enderr.$(g)_n"] = string(length(R)); for (k, x) in zip(("p10", "median", "p90"), q); VAL["enderr.$(g)_$k"] = dec(x, 2); end
    for k in ("plain", "corrected", "four"); VAL["enderr.$(g)_$k"] = dec(mean(col(R, "missed_$k")), 1); end
end
CP = TOML.parsefile(data("compare_numbers.toml")); for k in ("plain", "corrected", "turing"); VAL["rats.$k"] = dec(100CP["rats_$k"], 1); end
@assert abs(CP["rats_turing"] - CP["rats_corrected"]) < 2CP["rats_turing_se"] < 2.5CP["rats_turing_se"] < abs(CP["rats_turing"] - CP["rats_plain"])

# ---- exact draws from posteriors with heavy tails
LM = table("limits.tsv"); VAL["limits.runs"] = "200"; lim(c, j, k) = [num(r[k]) for r in LM if (r["case"], r["coordinate"]) == (c, j)]
for (n, c) in ("centered" => "eight schools, centred", "noncentered" => "eight schools, non-centred"), (m, j) in ("mu" => "mu", "tau" => "log tau")
    a, b = lim(c, j, "gain_always"), lim(c, j, "gain_rule"); VAL["limits.$(n)_$(m)_always"] = span(a, big); VAL["limits.$(n)_$(m)_rule"] = span(b, big); VAL["limits.$(n)_$(m)_factor"] = big(1 / minimum(a))
end
@assert Set(r["case"] for r in LM if num(r["rejected_far_percent"]) > 0) == Set(["t distribution, 1 df"])       # the second condition of the rule
for n in (3, 5, 10), k in ("always", "rule"); VAL["limits.t$(n)_$k"] = span(lim("t distribution, $n df", "x", "gain_$k"), big); end
let v = 1 ./ [lim("t distribution, 1 df", "x", "gain_rule"); lim("t distribution, 2 df", "x", "gain_rule")]; VAL["limits.t12_rule_low"] = big(minimum(v)); VAL["limits.t12_rule_high"] = big(maximum(v)); end
HX = table("heldout_exact.tsv"); jump = only(r for r in HX if (r["posterior"], r["coordinate"], r["level"]) == ("dogs-dogs_log", "2", "0.05"))
VAL["jump.exact"] = dec(100num(jump["exact"]), 1); VAL["jump.corrected"] = dec(100num(jump["mean_corrected"]), 1); VAL["jump.mse_factor"] = dec(1 / num(jump["gain_mse"]), 1)
VAL["jump.edge"] = dec(100num(jump["density_at_lower_edge"]), 0); row = only(r for r in ST if r["posterior"] == "dogs-dogs_log"); VAL["jump.divergences"] = sep(num(row["divergences"])); VAL["jump.divergences_per_chain"] = tens(num(row["divergences"]) / 40)
VAL["jump.variance_gain"] = big(num(only(r for r in table("stan_all.tsv") if (r["posterior"], r["coordinate"], r["functional"]) == ("dogs-dogs_log", "2", "q05"))["vr_guarded"]))

# ---- the rows of the table of gains
gains(n, g, w, q, e, p, c) = join([sep(n), big(g), "$(sep(w)) of $(sep(q))", big(e), dec(p, 3), dec(c, 4)], " & ")
for f in ("dev_linear", "dev_hierarchical", "dev_other", "new_linear", "new_hierarchical", "new_other")
    VAL["row.$f"] = gains((S["$(f)_$k"] for k in ("posteriors", "posterior_median", "worse", "quantiles", "ends_median", "ends_plain_sd", "ends_corrected_sd"))...)
end
VAL["row.all"] = gains((S[k] for k in ("good_posteriors", "good_posterior_median", "good_worse", "good_quantiles", "ends_median", "inv_plain_sd", "inv_corr_sd"))...)
for g in ("low", "mixed"); VAL["row.$g"] = gains((S["$(g)_$k"] for k in ("posteriors", "posterior_median", "worse", "quantiles", "ends_median", "ends_plain_sd", "ends_corrected_sd"))...); end

# ---- the figures of gains and of the number of draws, and the numbers for the figure of single draws
open(joinpath(PAPER, "data", "gains.tsv"), "w") do io
    println(io, "ess\tgain\tclass"); foreach(r -> println(io, r["ess"], '\t', r["gain_geomean"], '\t', FAM[r["posterior"]], isnew(r) ? "-new" : ""), ST)
end
DA = table("stan_draws.tsv"); DW = [r for r in DA if GROUP[r["posterior"]] == "good"]; at_n(k, n, f) = median(num(r[k]) for r in DW if r["draws"] == n && (f == "all" || FAM[r["posterior"]] == f))
open(joinpath(PAPER, "data", "draws.tsv"), "w") do io
    println(io, "draws\tplain\tlinear\thierarchical\tother")
    for n in ("100", "200", "500", "1000"); println(io, join([n; [@sprintf("%.4g", x) for x in (at_n("plain_sd", n, "all"), (at_n("corrected_sd", n, f) for f in ("linear", "hierarchical", "other"))...)]], '\t')); end
end
full = Dict((r["posterior"], r["coordinate"], r["level"]) => num(r["plain_sd"]) for r in DW if r["draws"] == "1000"); beats(n, f) = dec(100mean(num(r["corrected_sd"]) < full[(r["posterior"], r["coordinate"], r["level"])] for r in DW if r["draws"] == n && FAM[r["posterior"]] == f), 0)
for f in ("linear", "other", "hierarchical"), n in ("200", "500"); VAL["draws.short$(n)_$f"] = beats(n, f); end
VAL["draws.end_points"] = sep(length(full)); VAL["draws.worse200"] = sep(count(r -> r["draws"] == "200" && num(r["corrected_sd"]) > num(r["plain_sd"]), DW)); VAL["draws.agree_end_points"] = sep(count(r -> r["draws"] == "200", DA))
for n in ("100", "200"), (k, c) in ("always" => "corrected_sd", "rule" => "rule_sd"); VAL["draws.rule$(n)_$k"] = sep(count(r -> r["draws"] == n && num(r[c]) > num(r["plain_sd"]), DA)); end
for k in ("typical", "hard"); VAL["illustration.$(k)_sd"] = big(std(num(r["corrected"]) for r in table("illustration_$k.tsv"))); end

# ---- rules for when to correct a chain
for n in ("always", "khat_07", "khat_05", "gain")
    VAL["rulerow.$n"] = join([c for p in ("rules", "turules") for c in (dec(N[p]["agree_$(n)_used"], 0) * "\\%", sep(N[p]["agree_$(n)_worse"]), dec(N[p]["agree_$(n)_worst"], 1), dec(N[p]["low_$(n)_geomean"], 1))], " & ")
end
RL = table("stan_rules.tsv"); RT = table("turing_rules.tsv"); pos(g, r) = r["group"] != "mixed" && num(r["var_$g"]) > num(r["var_plain"]); harmed = filter(r -> pos("always", r), RL)
@assert length(harmed) == N["rules"]["agree_always_worse"]; VAL["rules.harm_kept_percent"] = dec(100(1 - mean(num(r["used_gain"]) for r in harmed)), 0)
agreeing(T) = Set(r["posterior"] for r in T if r["group"] != "mixed"); VAL["turules.all_word"] = string(length(Set(r["posterior"] for r in RT))); VAL["turules.common_word"] = string(length(agreeing(RL) ∩ agreeing(RT)))
strict = Set(r["posterior"] for r in ST if r["group"] != "mixed" && num(r["rhat_rank"]) > 1.01); VAL["strict.agree_word"] = uppercasefirst(word(length(strict)))
for k in ("always", "gain"); VAL["strict.$k"] = string(count(r -> pos(k, r) && r["posterior"] in strict, RL)); end
VAL["exact.centered_percent"] = dec(100E["centered_exact"], 1); VAL["exact.ends_gain"] = big(E["ends_gain_mse_median"]); VAL["exact.ends_worse_word"] = word(E["ends_mse_worse"]); VAL["rules.agree_chains_thousands"] = dec(N["rules"]["agree_chains"] / 1000, 0)
# the figure leaves out gains above 3,000; the caption says that these points lie on the dashed line
let R = [r for r in RL if r["group"] != "mixed" && num(r["var_plain"]) / num(r["var_always"]) >= 3000]
    VAL["rules.not_shown"] = sep(length(R)); @assert all(r["var_always"] == r["var_gain"] for r in R)
end
open(joinpath(PAPER, "data", "rules.tsv"), "w") do io
    println(io, "always\tgain\tgroup")
    for r in RL
        g = [num(r["var_plain"]) / num(r["var_$k"]) for k in ("always", "gain")]; r["group"] != "mixed" && g[1] < 3000 && println(io, join([[@sprintf("%.4g", x) for x in g]; r["group"]], '\t'))
    end
end
# the text says that k̂ is small where the correction does harm and often large where it is very precise
@assert mean(num(r["khat"]) < 0.5 for r in harmed) > 0.8 && mean(num(r["khat"]) > 0.7 for r in RL if r["group"] != "mixed" && num(r["gain"]) > 1000) > 0.25
@assert all(N[p]["low_gain_geomean"] > N[p]["low_always_geomean"] for p in ("rules", "turules"))

# ---- the two examples in the figure of credible intervals
const EXAMPLES = ["typical" => ("kidiq-kidscore_momhs", "3"), "hard" => ("radon_mn-radon_hierarchical_intercept_noncentered", "90")]
Q = table("stan_quantiles.tsv")
for (name, id) in EXAMPLES
    R = [split(l, '\t') for l in eachline(data("fig_$name.tsv"))]          # posterior, coordinate, level, chain, plain, corrected
    @assert all(r -> (r[1], r[2]) == id, R) "the caption of the figure names another posterior than fig_$name.tsv"
    g = [num(r["gain"]) for r in Q if (r["posterior"], r["coordinate"]) == id && r["level"] != "0.50"]; VAL["$name.gain"] = big(sqrt(prod(g)))
    at = Dict((r[3], r[4], k) => String(r[k]) for r in R for k in (5, 6)); chains = unique(r[4] for r in R); levels = ("0.05", "0.50", "0.95")
    open(joinpath(PAPER, "data", "intervals_$name.tsv"), "w") do io
        println(io, "chain\tplain_q05\tplain_q50\tplain_q95\tcorrected_q05\tcorrected_q50\tcorrected_q95")
        for c in chains; println(io, join([c; [at[l, c, k] for k in (5, 6) for l in levels]], '\t')); end
    end
    (lo, hi) = extrema(num(r[5]) for r in R if r[3] != "0.50"); pad = 0.05(hi - lo)       # both panels show the range of the plain intervals
    VAL["$name.xmin"] = @sprintf("%.5g", lo - pad); VAL["$name.xmax"] = @sprintf("%.5g", hi + pad)
end

# ---- the rows of the long tables
for (k, r) in (("first", SC[1]), ("last", SC[end])); VAL["scaling.$(k)_D"] = big(num(r["fisher_divergence"])); VAL["scaling.$(k)_gain"] = big(num(r["gain_geomean"])); end
posteriors = [join([mono(short(r["posterior"])) * (isnew(r) ? "\\,*" : "") * (r["posterior"] == "dogs-dogs_log" ? "\\,\\dag" : ""); FAM[r["posterior"]]; r["d"]; cells(r)], " & ") for r in ST]

# ---- the two slower posteriors
let P = "rstan_downloads-prophet", M = "normal_5-normal_mixture_k", B = Dict(r["posterior"] => r for r in table("slow_by_posterior.tsv")), CH = Dict(r["posterior"] => r for r in table("slow_check.tsv"))
    G = [num(r["vr_guarded"]) for r in table("slow_all.tsv") if r["posterior"] == P && startswith(r["functional"], "q")]; ends = [num(r["gain"]) for r in table("slow_quantiles.tsv") if r["posterior"] == P && r["level"] != "0.50"]
    R = [r for r in table("slow_rules.tsv") if r["posterior"] == P]; b, c, m = B[P], CH[P], B[M]; @assert b["group"] == "good" && m["group"] == "mixed" && all(r["used_gain"] == "1.000" for r in R) && num(b["worse"]) == 0
    for (k, v) in ("d" => b["d"], "ess" => dec(num(b["ess"]), 0), "gain" => big(num(b["gain_geomean"])), "min" => big(minimum(G)), "max" => big(maximum(G)), "probabilities" => string(length(G)), "ends_min" => big(minimum(ends)), "ends_max" => big(maximum(ends)),
        "chain_s" => sep(num(c["warmup_s"]) + num(c["sampling_s"])), "correction_ms" => dec(1000num(c["correction_s_per_coord"]), 0), "mixture_rhat" => dec(num(m["rhat"]), 1), "mixture_gain" => big(num(m["gain_geomean"])))
        VAL["slow.$k"] = v
    end
end

# ---- statements in the text that are written in words
@assert Dict(r["posterior"] => r["worse"] for r in good if num(r["worse"]) > 0) == Dict("mcycle_gp-accel_gp" => "5", "mcycle_splines-accel_splines" => "2", "gp_pois_regr-gp_pois_regr" => "1")
let L = [r for r in good if FAM[r["posterior"]] == "linear"]; @assert [r["posterior"] for r in L if isnew(r)] == ["radon_mn-radon_county_intercept"] && argmin(r -> num(r["gain_geomean"]), L)["posterior"] == "radon_mn-radon_county_intercept"; end
@assert argmax(r -> num(r["maxtree"]), table("stan_check.tsv"))["posterior"] == "mcycle_splines-accel_splines"
@assert maximum(zs)[2] == "dogs-dogs_log" && maximum(zs)[1] > 6 && S["ref_corr_over4"] == 0
SP = table("stein_by_posterior.tsv"); STN = N["stein"]; versions = [k[6:end] for k in keys(SP[1]) if startswith(k, "gain_") && !startswith(k, "gain_mse_") && k != "gain_squirrel"]; @assert length(versions) == 8
best(r) = num(r["gain_mse_" * r["best_stein_mse"]]); ahead(g) = [r["posterior"] for r in SP if r["group"] == g && best(r) > num(r["gain_mse_squirrel"])]
VAL["stein.all_good_top_mse_median"] = big(maximum(STN["all_good_$(v)_mse_median"] for v in versions)); VAL["stein.exact_top_median"] = big(maximum(STN["exact_$(v)_median"] for v in versions))
let R = [r for r in table("stein_ends.tsv") if r["group"] == "good" && r["level"] != "0.50"]; VAL["stein.ends_top_median"] = big(maximum(median(col(R, "gain_mse_$v")) for v in versions)); end
VAL["stein.squirrel_ahead"] = string(STN["all_good_posteriors"] - length(ahead("good"))); VAL["stein.poor_top"] = big(maximum(best(r) for r in SP if r["group"] != "good")); println("Stein ahead: ", ahead("good"), ' ', ahead("low"), ' ', ahead("mixed"))

open(joinpath(PAPER, "numbers.tex"), "w") do io
    println(io, "% Written by estimator/latex_numbers.jl of storopoli/squirrel-benchmarks. Do not edit.")
    println(io, "\\makeatletter"); foreach(k -> println(io, "\\@namedef{val@$k}{$(VAL[k])}"), sort!(collect(keys(VAL)))); println(io, "\\makeatother")
    for (n, rows) in ("posteriorrows" => posteriors,); println(io, "\\newcommand{\\$n}{%"); foreach(r -> println(io, "  ", r, " \\\\"), rows); println(io, "}"); end
end
