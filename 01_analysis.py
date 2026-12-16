"""
Checklists in the Wild -- Step 1: every statistic, table and figure in the manuscript.

Input : checklists_in_the_wild_deidentified.csv  (from 00_prepare_deidentified_data.py)
Output: printed results (redirect to results.txt) and Figure1-4.png

Usage:
    python 01_analysis.py checklists_in_the_wild_deidentified.csv > results.txt

Section headers below match the manuscript (Results, Tables 1-4, Figures 1-4).
"""
import sys
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "checklists_in_the_wild_deidentified.csv"


def hdr(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)"


def selected(series, option):
    """Multi-select items are stored as comma-joined labels."""
    return series.fillna("").astype(str).apply(lambda v: option in [x.strip() for x in v.split(",")])


def chi_p(a, b):
    """Chi-square test on a 2x2 table of two boolean series (Yates-corrected, scipy default)."""
    t = np.array([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])
    return stats.chi2_contingency(t)[1]


# ---------------------------------------------------------------------------
# 0. Load and define the analysis population
# ---------------------------------------------------------------------------
raw = pd.read_csv(DATA, dtype=str)
raw["Progress"] = pd.to_numeric(raw["Progress"])
D = raw[raw["Q5"].notna()].copy()          # analysis population: answered checklist-use item
N = len(D)

FREQ = ["Never", "Sometimes", "About half the time", "Most of the time", "Always"]
D["freq_num"] = D["Q5"].map({v: i for i, v in enumerate(FREQ)})
D["regular"] = D["freq_num"] >= 3           # most of the time or always
D["always"] = D["freq_num"] == 4            # before every outing

YEARS = ["1-3", "4-7", "8-15", "15+"]       # reported in manuscript as up to 3, 4-7, 8-15, >15
D["years_cat"] = D["Q2"].map({v: i for i, v in enumerate(YEARS)})
SKILL = ["Begineer", "Intermediate", "Advanced", "Expert"]   # "Begineer" is the survey's spelling
D["skill_cat"] = D["Q3"].map({v: i for i, v in enumerate(SKILL)})

D["professional"] = D["Q22"].fillna("").str.contains("Professional/Guide")   # any professional role
D["rec_only"] = D["Q22"].fillna("").str.strip() == "Recreational"

# Equipment omission score: 13 items, Never=0, 1-3 Times=1, Many Times=2; unanswered=0; range 0-26
ITEMS = {1: "Avalanche transceiver", 2: "Helmet", 3: "Rope, protection, or belay device",
         4: "Headlamp", 5: "First aid kit", 6: "Food or water", 7: "Sunscreen",
         8: "Correct footwear", 9: "Knife", 10: "InReach or SOS device", 11: "GoPro or camera",
         12: "Route plan, avalanche or weather check", 13: "Radio or walkie-talkie"}
W = {"Never": 0, "1-3 Times": 1, "Many Times": 2}
q10 = [f"Q10_{i}" for i in ITEMS]
for c in q10:
    D[c + "_w"] = D[c].map(W)
wcols = [c + "_w" for c in q10]
D["n_items_answered"] = D[q10].notna().sum(axis=1)
D["omission_score"] = D[wcols].fillna(0).sum(axis=1)
D["n_distinct"] = (D[wcols].fillna(0) > 0).sum(axis=1)
D["mean_per_answered_item"] = D[wcols].mean(axis=1)          # sensitivity analysis
E = D[D["n_items_answered"] > 0].copy()                      # omission analyses: >=1 item answered

hdr("RESPONDENTS")
print(f"Total responses (both distributions): {len(raw)}")
print(f"Did not reach checklist-use item (excluded): {len(raw) - N}")
print(f"Analysis population: {N}; completed in full (Finished=True): {(D['Finished'] == 'True').sum()}")
print(f"Field period: {raw['RecordedDate'].min()[:10]} to {raw['RecordedDate'].max()[:10]}")

# ---------------------------------------------------------------------------
hdr("TABLE 1  Respondent characteristics")
def tab(col, label, order=None):
    s = D[col].dropna()
    vc = s.value_counts()
    if order:
        vc = vc.reindex([o for o in order if o in vc.index])
    print(f"\n{label} (answered {len(s)})")
    for k, v in vc.items():
        print(f"   {k:44s} {pct(v, N)}")
def multi(col, label, options):
    s = D[col].dropna()
    print(f"\n{label} (multi-select, answered {len(s)})")
    for o in options:
        print(f"   {o:44s} {pct(selected(D[col], o).sum(), N)}")
tab("Q3", "Self-rated skill", SKILL)
tab("Q2", "Years of participation", YEARS)
tab("Q22", "Outdoor purpose")
print(f"   {'Any professional or guiding role':44s} {pct(D['professional'].sum(), N)}")
# Survey option labels are reproduced as exported, including the "Backountry" misspelling
multi("Q1", "Primary activity", ["Backountry Skiing", "Rock Climbing", "Mixed/Combination",
                                 "Technical Mountaineering", "Non-technical Alpine Climbing"])
multi("Q4", "Typical environment", ["Backountry", "Alpine", "Crag", "Expedition", "Gym"])
tab("region", "Region (derived from geo-IP)")

# ---------------------------------------------------------------------------
hdr("TABLE 2  Checklist use, format, timing, drivers, attitudes  /  FIGURE 1")
tab("Q5", "Frequency of use", FREQ)
print(f"   {'Regular use (most of the time or always)':44s} {pct(D['regular'].sum(), N)}")
multi("Q6", "Format", ["Hard-copy", "Mental Checklist", "Phone note", "Partner cross-check", "Other"])
multi("Q7", "When checked", ["While packing", "While in transit", "At trailhead",
                             "At transition point", "Before committing terrain"])
multi("Q8", "Reasons for using", ["Prevents mistakes", "Safety", "Saves time", "Other"])
multi("Q9", "Reasons for not using", ["Feels unnecessary", "Social pressure", "Waste of time",
                                      "I don't forget things", "Other"])

# Free-text "other" barriers: hand-coded for situational time pressure (being rushed,
# short on time, quick turnarounds). All 38 responses are printed with their code so the
# coding can be checked. Rule: word-boundary match so "sometimes" does not count, then
# two exclusions read by hand ("at the time" = point in time; "more time involved" = a
# judgement that checklists cost time, not being rushed).
txt = D["Q9_5_TEXT"].dropna()
rule = re.compile(r"\btime\b|rush|turnaround|pace of life", re.I)
exclude = re.compile(r"more time involved|at the time", re.I)
code = txt.apply(lambda t: bool(rule.search(t)) and not exclude.search(t))
print(f"\nFree-text 'other' barriers written: {len(txt)}; coded as situational time pressure: {code.sum()}")
for t, c in sorted(zip(txt, code), key=lambda z: not z[1]):
    print(f"   [{'TIME' if c else '    '}] {' '.join(t.split())}")

print(f"\nWould use more if (answered {D['Q19'].notna().sum()})")
for o in ["Sport-specific", "Short", "In a convenient location", "App-based", "Printable", "Color-coded"]:
    n = D["Q19"].fillna("").str.contains(o, regex=False).sum()   # one option contains a comma
    print(f"   {o:44s} {pct(n, N)}")

safer = D["Q17"].isin(["Safer", "Somewhat safer"]); a17 = D["Q17"].notna().sum()
print(f"\nCheckists make people safer: {pct(safer.sum(), a17)}")
print(f"Push toward greater risk (any): {D['Q17'].value_counts().to_dict()}")
a16 = D["Q16"].notna().sum()
print(f"Agree experience alone prevents mistakes: {pct(D['Q16'].isin(['Somewhat agree', 'Strongly agree']).sum(), a16)}")
print(f"Disagree: {pct(D['Q16'].isin(['Somewhat disagree', 'Strongly Disagree']).sum(), a16)}")
press = D["Q18"].isin(["Yes", "Possibly"]); a18 = D["Q18"].notna().sum()
print(f"Felt social pressure not to use a checklist: {pct(press.sum(), a18)}")
prob = D["Q32"].fillna("").str.contains("Yes"); a32 = D["Q32"].notna().sum()
print(f"Checklist contributed to a problem: {pct(prob.sum(), a32)}")
P = D.loc[prob, "Q32"]
for key, lab in [("incomplete", "followed an incomplete list"), ("false confidence", "false confidence"),
                 ("delay or distraction", "delay or distraction")]:
    print(f"   {lab:30s} {P.str.contains(key, regex=False).sum()} of {prob.sum()} (multi-select)")

# ---------------------------------------------------------------------------
hdr("USE BY EXPERIENCE  /  FIGURE 2")
for col, order, lab in [("Q3", SKILL, "self-rated skill"), ("Q2", YEARS, "years")]:
    print(f"\nBy {lab}:")
    for lv in order:
        s = D[D[col] == lv]
        if len(s):
            print(f"   {lv:14s} n={len(s):3d}  regular {100 * s.regular.mean():3.0f}%  always {100 * s.always.mean():3.0f}%")
    sub = D[D[col].notna()]
    rho, p = stats.spearmanr(sub[col].map({v: i for i, v in enumerate(order)}), sub["freq_num"])
    print(f"   Spearman rho (level vs 5-point use) = {rho:.2f}, p = {p:.3g}, n = {len(sub)}")

# ---------------------------------------------------------------------------
hdr("TABLE 4  Professional/guide vs recreational only")
g, r = D[D.professional], D[D.rec_only]
print(f"Professional/guide n={len(g)}, recreational only n={len(r)}")
rows = [("Regular use", lambda x: x.regular),
        ("Always uses a checklist", lambda x: x.always),
        ("Hard-copy format", lambda x: selected(x["Q6"], "Hard-copy")),
        (">15 years", lambda x: x["Q2"] == "15+"),
        ("Cites social pressure as a barrier", lambda x: selected(x["Q9"], "Social pressure")),
        ("Has felt social pressure to skip", lambda x: x["Q18"].isin(["Yes", "Possibly"])),
        ("Believes checklists make people safer", lambda x: x["Q17"].isin(["Safer", "Somewhat safer"])),
        ("Near-miss from forgotten equipment", lambda x: x["Q12"].isin(["Once", "Multiple Times"]))]
SRC = {"Regular use": "Q5", "Always uses a checklist": "Q5", "Hard-copy format": "Q6", ">15 years": "Q2",
       "Cites social pressure as a barrier": "Q9", "Has felt social pressure to skip": "Q18",
       "Believes checklists make people safer": "Q17", "Near-miss from forgotten equipment": "Q12"}
print("   A = denominator is each group's full n (earlier draft)")
print("   B = denominator is respondents in each group who answered that item (as in manuscript Table 4)")
for lab, f in rows:
    a, b = f(g), f(r)
    q = SRC[lab]; ga, ra = g[q].notna(), r[q].notna()
    pb = chi_p(a[ga], b[ra])
    print(f"   {lab:40s} A {100 * a.mean():3.0f}% vs {100 * b.mean():3.0f}% p={chi_p(a, b):.3g}   |   "
          f"B {a[ga].sum()}/{ga.sum()} ({100 * a[ga].mean():.0f}%) vs {b[ra].sum()}/{ra.sum()} ({100 * b[ra].mean():.0f}%) p={pb:.3g}")

gs, rs = g[g.Q2 == "15+"], r[r.Q2 == "15+"]
print(f"\nStratified, >15 years only: professional n={len(gs)}, recreational n={len(rs)}")
for lab, f in rows[:3]:
    a, b = f(gs), f(rs)
    print(f"   {lab:40s} {100 * a.mean():3.0f}% vs {100 * b.mean():3.0f}%   p={chi_p(a, b):.3g}")

hdr("TABLE 4 continued  Adjusted logistic models")
M = D[D.Q22.notna() & D.Q2.notna()].copy()
def logit(y, terms, data, label):
    X = sm.add_constant(pd.DataFrame({t: data[t].astype(float) for t in terms}))
    fit = sm.Logit(data[y].astype(int), X).fit(disp=0)
    ci = np.exp(fit.conf_int())
    print(f"\n{label} (n={len(data)})")
    for t in terms:
        print(f"   {t:14s} OR {np.exp(fit.params[t]):.2f} (95% CI {ci.loc[t, 0]:.2f}-{ci.loc[t, 1]:.2f}), p={fit.pvalues[t]:.3g}")
logit("regular", ["professional", "years_cat"], M, "Regular use ~ professional role + years category")
logit("always", ["professional", "years_cat"], M, "Use before every outing ~ professional role + years category")
M3 = M[M.Q3.notna()]
logit("regular", ["professional", "years_cat", "skill_cat"], M3, "Regular use ~ role + years + self-rated skill")

# ---------------------------------------------------------------------------
hdr("TABLE 3  Forgotten equipment  /  FIGURE 3")
print(f"Excluded (answered no inventory item): {N - len(E)}; omission analyses n={len(E)}")
anyf = E["n_distinct"] > 0
print(f"Forgot >=1 intended item: {pct(anyf.sum(), len(E))}")
print(f"Distinct items forgotten: median {E.n_distinct.median():.0f} (IQR {E.n_distinct.quantile(.25):.0f}-{E.n_distinct.quantile(.75):.0f})")
item_rows = []
for i, name in ITEMS.items():
    c = f"Q10_{i}"
    ever = E[c].isin(["1-3 Times", "Many Times"]).sum()
    item_rows.append((name, E[c].notna().sum(), ever))
for name, ans, ever in sorted(item_rows, key=lambda x: -x[2]):
    print(f"   {name:40s} answered {ans:3d}  ever forgot {pct(ever, len(E))}")

hdr("PRIMARY OUTCOME  Equipment omission score  /  FIGURE 4")
for f in FREQ:
    s = E[E.Q5 == f].omission_score
    print(f"   {f:22s} n={len(s):3d}  mean {s.mean():.2f}  SD {s.std():.2f}  median {s.median():.0f}")
a, o = E[E.always].omission_score, E[~E.always].omission_score
U, p = stats.mannwhitneyu(a, o, alternative="two-sided")
print(f"\nAlways (n={len(a)}) mean {a.mean():.2f} SD {a.std():.2f} median {a.median():.0f}  vs  "
      f"all others (n={len(o)}) mean {o.mean():.2f} SD {o.std():.2f} median {o.median():.0f}")
print(f"   Mann-Whitney U={U:.0f}, p={p:.3g}, rank-biserial r={abs(1 - 2 * U / (len(a) * len(o))):.3f}")
mid = E[(E.freq_num > 0) & (E.freq_num < 4)].omission_score
U2, p2 = stats.mannwhitneyu(a, mid, alternative="two-sided")
print(f"Always vs intermittent only (never-users excluded, n={len(mid)}): {a.mean():.2f} vs {mid.mean():.2f}, p={p2:.3g}")

rho, p = stats.spearmanr(E.freq_num, E.n_items_answered)
print(f"\nNon-response check: items answered vs use frequency, Spearman rho={rho:.2f}, p={p:.2f}")
s1, s2 = E[E.always].mean_per_answered_item, E[~E.always].mean_per_answered_item
U3, p3 = stats.mannwhitneyu(s1, s2, alternative="two-sided")
print(f"Sensitivity (mean score per answered item): {s1.mean():.2f} vs {s2.mean():.2f}, p={p3:.3g}")

T = E[E.Q22.notna() & E.Q2.notna()].copy()
X = sm.add_constant(pd.DataFrame({"always": T.always.astype(float),
                                  "professional": T.professional.astype(float),
                                  "years_cat": T.years_cat.astype(float)}))
nb = sm.GLM(T.omission_score.astype(float), X, family=sm.families.NegativeBinomial()).fit()
ci = np.exp(nb.conf_int())
print(f"\nNegative binomial GLM, omission score (n={len(T)}); dispersion alpha fixed at statsmodels default 1.0")
for t in ["always", "years_cat", "professional"]:
    print(f"   {t:14s} IRR {np.exp(nb.params[t]):.2f} (95% CI {ci.loc[t, 0]:.2f}-{ci.loc[t, 1]:.2f}), p={nb.pvalues[t]:.3g}")
# Check: same model with alpha estimated by maximum likelihood
nb2 = sm.NegativeBinomial(T.omission_score.astype(float), X).fit(disp=0)
ci2 = np.exp(nb2.conf_int())
print(f"Check with alpha estimated (alpha={nb2.params['alpha']:.2f}):")
for t in ["always", "years_cat", "professional"]:
    print(f"   {t:14s} IRR {np.exp(nb2.params[t]):.2f} (95% CI {ci2.loc[t, 0]:.2f}-{ci2.loc[t, 1]:.2f}), p={nb2.pvalues[t]:.3g}")

# ---------------------------------------------------------------------------
hdr("TABLE 3 continued  Consequences and severity")
CONS = {1: "Turned around", 2: "Judged non-essential and continued", 3: "Continued, no consequence",
        4: "Continued, slight inconvenience", 5: "Continued, increased risk", 6: "Continued, injury",
        7: "Continued, severe near-miss", 8: "Continued, delayed rescue"}
for i, lab in CONS.items():
    print(f"   {lab:40s} {pct(D[f'Q11_{i}'].notna().sum(), N)}")
a12 = D.Q12.notna().sum()
print(f"\nNear-miss from forgotten equipment (answered {a12}): {D.Q12.value_counts().to_dict()}")
print(f"   once or multiple times: {pct(D.Q12.isin(['Once', 'Multiple Times']).sum(), a12)}")
a13 = D.Q13.notna().sum()
med = D.Q13.isin(["Self-treatment", "Outpatient or emergency department", "Hospital admission"])
print(f"Medical attention (answered {a13}, shown to yes AND maybe): {pct(med.sum(), a13)}  {D.Q13.value_counts().to_dict()}")
a20 = D.Q20.notna().sum()
print(f"Unable to participate afterward (answered {a20}): {pct((D.Q20 == 'Yes').sum(), a20)}")

# ---------------------------------------------------------------------------
# Figures (grayscale, 300 dpi)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
DARK, LIGHT = "#2b2b2b", "#c8c8c8"
LBL = ["Never", "Sometimes", "About half\nthe time", "Most of\nthe time", "Always"]

fig, ax = plt.subplots(figsize=(5.2, 3.2))
cnt = [(D.Q5 == f).sum() for f in FREQ]
ax.bar(LBL, cnt, color=[LIGHT] * 3 + ["#7a7a7a", DARK], edgecolor="black", linewidth=.6)
for i, c in enumerate(cnt):
    ax.text(i, c + 1, f"{c}\n({100 * c / N:.0f}%)", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("Respondents"); ax.set_xlabel("Frequency of pre-activity checklist use")
fig.tight_layout(); fig.savefig("Figure1.png"); plt.close()

lv = ["Intermediate", "Advanced", "Expert"]; x = np.arange(3)
reg = [100 * D[D.Q3 == l].regular.mean() for l in lv]; alw = [100 * D[D.Q3 == l].always.mean() for l in lv]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.bar(x - .18, reg, .36, color="#7a7a7a", edgecolor="black", linewidth=.6, label="Regular use")
ax.bar(x + .18, alw, .36, color=DARK, edgecolor="black", linewidth=.6, label="Use before every outing")
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n(n={(D.Q3 == l).sum()})" for l in lv])
ax.set_ylabel("Percentage of respondents"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("Figure2.png"); plt.close()

SAFETY = {1, 2, 3, 5, 10, 12}
rows3 = sorted([(ITEMS[i], E[f"Q10_{i}"].isin(["1-3 Times", "Many Times"]).sum(), i in SAFETY) for i in ITEMS],
               key=lambda z: z[1])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh(range(13), [z[1] for z in rows3], color=[DARK if z[2] else LIGHT for z in rows3],
        edgecolor="black", linewidth=.6)
ax.set_yticks(range(13)); ax.set_yticklabels([z[0] for z in rows3], fontsize=8)
ax.set_xlabel(f"Respondents reporting item forgotten at least once (n={len(E)})")
fig.tight_layout(); fig.savefig("Figure3.png"); plt.close()

m = np.array([E[E.Q5 == f].omission_score.mean() for f in FREQ])
sd = np.array([E[E.Q5 == f].omission_score.std() for f in FREQ])
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.bar(range(5), m, yerr=[np.minimum(sd, m), sd], capsize=3.5, color=[LIGHT] * 4 + [DARK],
       edgecolor="black", linewidth=.6)
ax.set_xticks(range(5)); ax.set_xticklabels([f"{l}\n(n={(E.Q5 == f).sum()})" for l, f in zip(LBL, FREQ)])
ax.set_ylabel("Equipment omission score (0-26), mean ± SD")
fig.tight_layout(); fig.savefig("Figure4.png"); plt.close()

import sys as _s, scipy, statsmodels, matplotlib as _m
hdr("ENVIRONMENT")
print(f"Python {_s.version.split()[0]}; pandas {pd.__version__}; NumPy {np.__version__}; "
      f"SciPy {scipy.__version__}; statsmodels {statsmodels.__version__}; matplotlib {_m.__version__}")
