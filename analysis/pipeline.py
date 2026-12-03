"""
Анализ данных дихотического oddball-эксперимента.

Блоки:
  1. Загрузка и предобработка реальных записей (CSV из браузерного эксперимента).
  2. Оценка параметров модели по пилотным данным.
  3. Генерация синтетических участников по этой модели (тот же протокол: 500 проб).
  4. Групповой статистический анализ (левое vs правое ухо).
  5. ML: классификация уха предъявления с валидацией по участникам (GroupKFold / LOSO).
  6. Анализ мощности: сколько участников нужно для эффекта заданной величины.
"""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HIT_WINDOW = (100.0, 1000.0)   # мс
ANTICIP_MS = 100.0
EXCL_MIN_HIT = 0.70
EXCL_MAX_FA = 0.20

PROTOCOL = dict(target_per_ear=50, standard_per_ear=200, isi=(1.0, 2.0))


# ---------------------------------------------------------------- 1. загрузка
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["rt_ms"] = pd.to_numeric(df["rt_ms"], errors="coerce")
    df["participant_id"] = df["participant_id"].astype(str)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Только основной блок; переклассификация ответов по единым правилам."""
    d = df[df["block"] == "main"].copy()
    d["responded"] = d["rt_ms"].notna().astype(int)
    d["anticipatory"] = (d["responded"] == 1) & (d["rt_ms"] < ANTICIP_MS)
    tgt = d["trial_type"] == "target"
    in_win = d["rt_ms"].between(*HIT_WINDOW)
    d["hit"] = (tgt & in_win).astype(int)
    d["false_alarm"] = (~tgt & (d["responded"] == 1) & ~d["anticipatory"]).astype(int)
    return d


def summarize(d: pd.DataFrame) -> pd.DataFrame:
    """Показатели по участнику и уху: медианный RT попаданий, доля попаданий, ЛТ, d'."""
    rows = []
    for (pid, ear), g in d.groupby(["participant_id", "ear"]):
        t = g[g["trial_type"] == "target"]
        s = g[g["trial_type"] == "standard"]
        n_t, n_s = len(t), len(s)
        h = t["hit"].sum()
        fa = s["false_alarm"].sum()
        # log-linear поправка, чтобы d' был конечным при 0 и 100%
        hr_c, far_c = (h + 0.5) / (n_t + 1), (fa + 0.5) / (n_s + 1)
        rows.append(dict(
            participant_id=pid, ear=ear,
            median_rt=t.loc[t["hit"] == 1, "rt_ms"].median(),
            hit_rate=h / n_t if n_t else np.nan,
            fa_rate=fa / n_s if n_s else np.nan,
            dprime=stats.norm.ppf(hr_c) - stats.norm.ppf(far_c),
            n_hits=int(h),
        ))
    return pd.DataFrame(rows)


def exclusions(summary: pd.DataFrame) -> pd.Series:
    agg = summary.groupby("participant_id").agg(hit=("hit_rate", "mean"), fa=("fa_rate", "mean"))
    return (agg["hit"] < EXCL_MIN_HIT) | (agg["fa"] > EXCL_MAX_FA)


# ---------------------------------------------------------- 2. параметры модели
DEFAULT_PARAMS = dict(          # используются, только если пилотных данных нет
    exg_K=1.5, exg_loc=330.0, exg_scale=45.0,   # экс-гауссово распределение RT (scipy exponnorm)
    sd_between=50.0,           # разброс средней скорости между людьми, мс
    hit_rate=0.95, fa_rate=0.01,
)
MIN_SD_BETWEEN = 40.0          # нижняя граница: по двум людям разброс оценить нельзя


def fit_params(d_real: pd.DataFrame) -> dict:
    """Параметры по пилоту: форма распределения RT по попаданиям, центрированным внутри участника."""
    hits = d_real[(d_real["trial_type"] == "target") & (d_real["hit"] == 1)].copy()
    subj_med = hits.groupby("participant_id")["rt_ms"].median()
    grand = subj_med.mean()
    centred = hits["rt_ms"] - hits["participant_id"].map(subj_med) + grand
    K, loc, scale = stats.exponnorm.fit(centred.values)
    sd_between = float(subj_med.std(ddof=1)) if len(subj_med) > 1 else np.nan
    t = d_real[d_real["trial_type"] == "target"]
    s = d_real[d_real["trial_type"] == "standard"]
    return dict(
        exg_K=float(K), exg_loc=float(loc), exg_scale=float(scale),
        sd_between_observed=sd_between,
        sd_between=float(max(np.nan_to_num(sd_between, nan=0.0), MIN_SD_BETWEEN)),
        hit_rate=float(t["hit"].mean()),
        fa_rate=float(s["false_alarm"].mean()),
        grand_median_rt=float(grand),
        n_pilot=int(subj_med.size),
    )


# ------------------------------------------------- 3. синтетические участники
def simulate_participant(params: dict, delta_ms: float, sd_delta: float,
                         rng: np.random.Generator, pid: str) -> pd.DataFrame:
    """Одна сессия по протоколу эксперимента. delta_ms — средний сдвиг RT для правого уха
    относительно левого (R − L); sd_delta — индивидуальный разброс этого сдвига."""
    shift = rng.normal(0.0, params["sd_between"])          # индивидуальная скорость
    my_delta = rng.normal(delta_ms, sd_delta)              # индивидуальная асимметрия
    hit_p = np.clip(params["hit_rate"] + rng.normal(0, 0.02), 0.5, 0.999)
    fa_p = np.clip(params["fa_rate"] + abs(rng.normal(0, 0.005)), 0.0, 0.2)

    trials = []
    for ear in ("left", "right"):
        trials += [(ear, "target")] * PROTOCOL["target_per_ear"]
        trials += [(ear, "standard")] * PROTOCOL["standard_per_ear"]
    order = rng.permutation(len(trials))
    rows = []
    for k, idx in enumerate(order, start=1):
        ear, ttype = trials[idx]
        rt = np.nan
        if ttype == "target":
            if rng.random() < hit_p:
                rt = stats.exponnorm.rvs(params["exg_K"], loc=params["exg_loc"], scale=params["exg_scale"],
                                         random_state=rng) + shift + (my_delta if ear == "right" else 0.0)
        else:
            if rng.random() < fa_p:
                rt = rng.uniform(150, 900)
        rows.append(dict(participant_id=pid, mode="synthetic", block="main", trial_index=k,
                         ear=ear, trial_type=ttype, rt_ms=rt))
    return pd.DataFrame(rows)


def simulate_cohort(params, n, delta_ms, sd_delta, seed, prefix="SYN"):
    rng = np.random.default_rng(seed)
    return pd.concat([simulate_participant(params, delta_ms, sd_delta, rng, f"{prefix}{i+1:02d}")
                      for i in range(n)], ignore_index=True)


# ------------------------------------------------------ 4. групповой анализ
def paired_differences(summary: pd.DataFrame, col: str) -> pd.Series:
    w = summary.pivot(index="participant_id", columns="ear", values=col)
    return (w["right"] - w["left"]).dropna()


def sign_flip_test(diff: np.ndarray, n_perm: int = 20000, seed: int = 0) -> float:
    """Перестановочный тест со сменой знака (двусторонний), точный при n ≤ 16."""
    diff = np.asarray(diff, float)
    n, obs = len(diff), abs(diff.mean())
    if n <= 16:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_perm, n))
    null = np.abs((signs * diff).mean(axis=1))
    return float((null >= obs - 1e-12).mean())


def group_test(summary: pd.DataFrame, col: str, seed: int = 0) -> dict:
    diff = paired_differences(summary, col).values
    rng = np.random.default_rng(seed)
    boots = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(5000)]
    sd = diff.std(ddof=1) if len(diff) > 1 else np.nan
    try:
        w_p = stats.wilcoxon(diff).pvalue if len(diff) >= 2 else np.nan
    except ValueError:
        w_p = np.nan
    return dict(measure=col, n=len(diff), mean_diff=float(diff.mean()),
                ci_low=float(np.percentile(boots, 2.5)), ci_high=float(np.percentile(boots, 97.5)),
                cohen_dz=float(diff.mean() / sd) if sd and sd > 0 else np.nan,
                p_signflip=sign_flip_test(diff, seed=seed), p_wilcoxon=float(w_p))


# ------------------------------------------------------------------- 5. ML
def ml_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    rt = d["rt_ms"].where(d["responded"] == 1)
    mu = rt.groupby(d["participant_id"]).transform("mean")
    sd = rt.groupby(d["participant_id"]).transform("std").replace(0, np.nan)
    d["rt_z"] = ((rt - mu) / sd).fillna(0.0)          # нормировка внутри участника
    d["no_response"] = (d["responded"] == 0).astype(int)
    d["is_target"] = (d["trial_type"] == "target").astype(int)
    d["trial_pos"] = d["trial_index"] / d.groupby("participant_id")["trial_index"].transform("max")
    d["y"] = (d["ear"] == "right").astype(int)
    return d


FEATURES = ["rt_z", "no_response", "is_target", "trial_pos"]


def _loso_scores(X, y, groups, make_model):
    """Leave-one-subject-out. Метрики считаются отдельно на каждом отложенном участнике и усредняются:
    при объединении предсказаний всех фолдов в одну кривую ROC сдвиг свободного члена между фолдами
    даёт систематически заниженную AUC (известный артефакт объединённой кросс-валидации)."""
    baccs, aucs = [], []
    for tr, te in GroupKFold(n_splits=len(np.unique(groups))).split(X, y, groups):
        m = make_model().fit(X[tr], y[tr])
        proba = m.predict_proba(X[te])[:, 1]
        thr = np.median(proba)   # порог по медиане внутри участника: убирает тот же сдвиг для точности
        pred = (proba > thr).astype(int)
        if len(np.unique(y[te])) == 2:
            baccs.append(balanced_accuracy_score(y[te], pred))
            aucs.append(roc_auc_score(y[te], proba))
    return float(np.mean(baccs)), float(np.mean(aucs))


MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=1000),
    "gboost": lambda: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3),
}


def ml_eval(d: pd.DataFrame, subset: str = "all", n_perm: int = 100, seed: int = 0) -> list[dict]:
    f = ml_features(d)
    if subset == "hits":
        f = f[(f["trial_type"] == "target") & (f["hit"] == 1)]
    X, y, g = f[FEATURES].values, f["y"].values, f["participant_id"].values
    rng = np.random.default_rng(seed)
    out = []
    for name, mk in MODELS.items():
        bacc, auc = _loso_scores(X, y, g, mk)
        null = []
        for _ in range(n_perm if name == 'logreg' else max(20, n_perm // 3)):   # перемешиваем метки уха внутри каждого участника
            y_p = y.copy()
            for pid in np.unique(g):
                idx = np.where(g == pid)[0]
                y_p[idx] = rng.permutation(y_p[idx])
            null.append(_loso_scores(X, y_p, g, mk)[1])
        p = (np.sum(np.array(null) >= auc) + 1) / (len(null) + 1)
        out.append(dict(subset=subset, model=name, n_rows=len(y), balanced_acc=bacc, roc_auc=auc,
                        p_perm=p, n_perm=len(null)))
    return out


# --------------------------------------------------------- 6. анализ мощности
def _signflip_pvalues(D: np.ndarray, n_perm: int = 4000, seed: int = 0) -> np.ndarray:
    """p-значения теста со сменой знака для каждой строки D (симуляции × участники).
    Тот же тест, что и в основном анализе: точный при n ≤ 16, иначе Монте-Карло."""
    n = D.shape[1]
    if n <= 16:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)), dtype=float)
    else:
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n_perm, n))
    obs = np.abs(D.mean(axis=1))                       # (S,)
    null = np.abs(D @ signs.T) / n                     # (S, n_signs)
    return (null >= obs[:, None] - 1e-12).mean(axis=1)


def simulate_diffs(params, delta, n, sd_delta, n_sim, rng):
    """Симуляция на уровне медиан попаданий (стандартные пробы на RT не влияют)."""
    n_t = PROTOCOL["target_per_ear"]
    D = np.empty((n_sim, n))
    for s_ in range(n_sim):
        for i in range(n):
            shift = rng.normal(0, params["sd_between"])
            my_delta = rng.normal(delta, sd_delta)
            hp = np.clip(params["hit_rate"] + rng.normal(0, 0.02), 0.5, 0.999)
            nl, nr = rng.binomial(n_t, hp), rng.binomial(n_t, hp)
            rl = stats.exponnorm.rvs(params["exg_K"], loc=params["exg_loc"], scale=params["exg_scale"],
                                     size=nl, random_state=rng) + shift
            rr = stats.exponnorm.rvs(params["exg_K"], loc=params["exg_loc"], scale=params["exg_scale"],
                                     size=nr, random_state=rng) + shift + my_delta
            D[s_, i] = np.median(rr) - np.median(rl)
    return D


def power_analysis(params, deltas, ns, sd_delta, n_sim=400, seed=0, alpha=0.05):
    """Мощность основного теста (смена знака) и, для сравнения, критерия Уилкоксона
    на одних и тех же симулированных выборках."""
    rng = np.random.default_rng(seed)
    rows = []
    for delta in deltas:
        for n in ns:
            D = simulate_diffs(params, delta, n, sd_delta, n_sim, rng)
            p_sf = _signflip_pvalues(D, seed=seed + n)
            p_w = np.array([stats.wilcoxon(d).pvalue for d in D])
            rows.append(dict(delta_ms=delta, n=n, sd_delta=sd_delta,
                             power=float((p_sf < alpha).mean()),
                             power_wilcoxon=float((p_w < alpha).mean())))
    return pd.DataFrame(rows)
