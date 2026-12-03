"""Запуск полного анализа: python run.py out_dir pilot1.csv pilot2.csv ..."""
import json, sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pipeline as P

OUT = sys.argv[1]
PILOT_FILES = sys.argv[2:]
os.makedirs(OUT, exist_ok=True)

N_SYN = 12
DELTA_H1 = 10.0      # мс, сценарий «эффект есть»
SD_DELTA = 10.0      # мс, индивидуальный разброс асимметрии
SEED = 2026

LEFT, RIGHT = "#257de0", "#f47230"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})

res = {}

# ---------------- пилот
if PILOT_FILES:
    real = pd.concat([P.load_csv(f) for f in PILOT_FILES], ignore_index=True)
    d_real = P.preprocess(real)
    params = P.fit_params(d_real)
    s_real = P.summarize(d_real)
    res["pilot_summary"] = s_real.round(3).to_dict(orient="records")
    res["pilot_excluded"] = P.exclusions(s_real).to_dict()
    res["pilot_counts"] = {"|".join(k): int(v) for k, v in d_real.groupby(["participant_id", "ear", "trial_type"]).size().items()}
    res["pilot_anticipatory"] = int(d_real["anticipatory"].sum())
    res["pilot_latency"] = real.groupby("participant_id")["audio_output_latency_ms"].first().to_dict()
    res["pilot_test_rt"] = P.group_test(s_real, "median_rt", seed=SEED)
    res["pilot_diffs"] = P.paired_differences(s_real, "median_rt").round(2).to_dict()
    res["pilot_ml"] = P.ml_eval(d_real, "all", n_perm=100, seed=SEED) + P.ml_eval(d_real, "hits", n_perm=100, seed=SEED)
else:
    d_real, s_real = None, None
    params = dict(P.DEFAULT_PARAMS)
res["params"] = params

# ---------------- синтетические когорты
cohorts = {}
for name, delta in [("H0", 0.0), ("H1", DELTA_H1)]:
    syn = P.preprocess(P.simulate_cohort(params, N_SYN, delta, SD_DELTA, seed=SEED + int(delta),
                                         prefix=f"S{name}_"))
    s = P.summarize(syn)
    excl = P.exclusions(s)
    keep = excl[~excl].index
    syn, s = syn[syn.participant_id.isin(keep)], s[s.participant_id.isin(keep)]
    cohorts[name] = (syn, s)
    res[f"syn_{name}"] = dict(
        n_rows=len(syn), n_participants=int(len(keep)), excluded=int(excl.sum()),
        mean_hit_rate=float(s.hit_rate.mean()), mean_fa_rate=float(s.fa_rate.mean()),
        mean_median_rt=float(s.median_rt.mean()),
        test_rt=P.group_test(s, "median_rt", seed=SEED), test_dprime=P.group_test(s, "dprime", seed=SEED),
        ml=P.ml_eval(syn, "all", n_perm=100, seed=SEED) + P.ml_eval(syn, "hits", n_perm=100, seed=SEED),
    )
    syn.to_csv(os.path.join(OUT, f"synthetic_{name}.csv"), index=False)

# ---------------- мощность
NS = [10, 12, 20, 30, 40, 50, 100]
pw = P.power_analysis(params, deltas=[0, 5, 10, 20, 40], ns=NS, sd_delta=SD_DELTA, n_sim=400, seed=SEED)
pw.to_csv(os.path.join(OUT, "power.csv"), index=False)
res["power"] = pw.to_dict(orient="records")
# чувствительность к принятому разбросу асимметрии между людьми
sens = pd.concat([P.power_analysis(params, deltas=[5, 10], ns=NS, sd_delta=sd, n_sim=400, seed=SEED + int(sd))
                  for sd in (5.0, 20.0)] + [pw[pw.delta_ms.isin([5, 10])]], ignore_index=True)
sens.to_csv(os.path.join(OUT, "power_sensitivity.csv"), index=False)
res["power_sensitivity"] = sens.to_dict(orient="records")

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2, default=float)

# ================= РИСУНКИ =================
def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)

# Рис. 1 — пилот: RT попаданий по ушам
if d_real is not None:
    pids = sorted(d_real.participant_id.unique())
    fig, axes = plt.subplots(1, len(pids), figsize=(3.3 * len(pids), 2.8), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, pid in zip(axes, pids):
        g = d_real[(d_real.participant_id == pid) & (d_real.hit == 1)]
        for x, ear, col, lab in [(0, "left", LEFT, "левое"), (1, "right", RIGHT, "правое")]:
            v = g[g.ear == ear].rt_ms.values
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=col, alpha=0.55,
                       edgecolor="white", linewidth=0.4)
            med = np.median(v)
            ax.hlines(med, x - 0.28, x + 0.28, color=INK, linewidth=2)
            ax.text(x + 0.31, med, f"{med:.0f}", va="center", fontsize=8, color=INK)
        ax.set_xticks([0, 1], ["левое ухо", "правое ухо"]); ax.set_xlim(-0.5, 1.7)
        ax.set_title(f"Участник {pid}", fontsize=9, color=INK); style(ax)
    axes[0].set_ylabel("Время реакции на попадания, мс")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_pilot.png"), dpi=300); plt.close(fig)

# Рис. 2 — синтетика: индивидуальные разности R − L
fig, ax = plt.subplots(figsize=(4.6, 3.0))
labels = {"H0": "без эффекта\n(δ = 0 мс)", "H1": f"с эффектом\n(δ = {DELTA_H1:.0f} мс)"}
rng = np.random.default_rng(1)
for x, name in enumerate(["H0", "H1"]):
    diff = P.paired_differences(cohorts[name][1], "median_rt").values
    ax.scatter(x + rng.uniform(-0.12, 0.12, len(diff)), diff, s=22, color=LEFT, alpha=0.75,
               edgecolor="white", linewidth=0.6, zorder=3)
    t = res[f"syn_{name}"]["test_rt"]
    ax.errorbar(x + 0.3, t["mean_diff"], yerr=[[t["mean_diff"] - t["ci_low"]], [t["ci_high"] - t["mean_diff"]]],
                fmt="o", color=INK, markersize=5, capsize=3, linewidth=1.5, zorder=4)
    ax.text(x + 0.4, t["mean_diff"], f"{t['mean_diff']:.1f} мс\np = {t['p_signflip']:.3f}",
            va="center", fontsize=7.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.axhline(0, color=MUTED, linewidth=1, linestyle="--")
ax.set_xticks([0, 1], [labels["H0"], labels["H1"]]); ax.set_xlim(-0.5, 1.9)
ax.set_ylabel("Разность медиан RT\n(правое − левое ухо), мс"); style(ax)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_synthetic.png"), dpi=300); plt.close(fig)

# Рис. 3 — мощность
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ramp = {5: "#84b9f3", 10: "#519ced", 20: "#2370cd", 40: "#0e3d7e"}
handles = {}
for delta, g in pw.groupby("delta_ms"):
    col = MUTED if delta == 0 else ramp[delta]
    ls = "--" if delta == 0 else "-"
    lab = "δ = 0 мс (ложные срабатывания)" if delta == 0 else f"δ = {delta} мс"
    (h,) = ax.plot(g.n, g.power, color=col, linewidth=2, linestyle=ls, marker="o", markersize=4, label=lab)
    handles[delta] = h
order = sorted(handles, reverse=True)
ax.legend([handles[d] for d in order], [handles[d].get_label() for d in order], loc="lower right", bbox_to_anchor=(1.0, 0.1),
          fontsize=7.5, frameon=False)
ax.axhline(0.8, color=MUTED, linewidth=0.8, linestyle=":")
ax.text(6, 0.82, "мощность 0,8", fontsize=7, color=MUTED)
ax.set_xlabel("Число участников"); ax.set_ylabel("Мощность теста со сменой знака")
ax.set_ylim(0, 1.02); ax.set_xlim(5, 105); style(ax)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_power.png"), dpi=300); plt.close(fig)

print(json.dumps({k: v for k, v in res.items() if k not in ("power", "pilot_counts", "power_sensitivity")}, ensure_ascii=False, indent=1, default=float)[:6000])
print(pw.pivot(index="n", columns="delta_ms", values="power"))
print(pw.pivot(index="n", columns="delta_ms", values="power_wilcoxon"))
print(sens.pivot_table(index="n", columns=["delta_ms","sd_delta"], values="power"))
