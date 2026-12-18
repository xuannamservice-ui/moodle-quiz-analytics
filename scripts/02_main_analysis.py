"""Main analyses: mixed models (RQ1), 5-fold grouped CV & prior baseline (RQ2), Shapley & transfer (RQ3)."""
import itertools
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor


class SimpleGBRT:
    """Exact Friedman Gradient Boosted Regression Trees (L2 loss) using DecisionTreeRegressor."""

    def __init__(self, n_estimators=120, learning_rate=0.05, max_depth=3, min_samples_leaf=10, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        self.init_val = float(np.mean(y))
        pred = np.full(len(y), self.init_val, dtype=float)
        self.trees = []
        for m in range(self.n_estimators):
            resid = y - pred
            t = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state + m,
            )
            t.fit(X, resid)
            pred += self.learning_rate * t.predict(X)
            self.trees.append(t)
        return self

    def predict(self, X):
        pred = np.full(len(X), self.init_val, dtype=float)
        for t in self.trees:
            pred += self.learning_rate * t.predict(X)
        return pred

warnings.filterwarnings("ignore")

from config import OUT_MAIN as OUT_DIR, PROC_DIR, ensure_dirs

SEED = 42
ensure_dirs()

LMS6 = [
    "n_clicks_session",
    "n_page_views",
    "n_questions_revisited",
    "click_rate_per_min",
    "n_idle_periods_30s",
    "total_idle_seconds",
]
PRE_QUIZ = [
    "pre_video_views",
    "pre_slide_views",
    "pre_forum_events",
    "pre_active_days",
    "pre_study_regularity",
    "pre_total_course_events",
]
SESSION_EXT = LMS6 + ["active_duration_sec"]


def safe_std(arr):
    s = np.std(arr, axis=0)
    return np.where(s == 0, 1.0, s)


def compute_metrics(y, p, g=None):
    e = y - p
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    denom = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum(e ** 2) / denom) if denom > 0 else np.nan
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-12 else 0.0
    out = {"RMSE": rmse, "MAE": mae, "R2": r2, "r": r}
    if g is not None:
        tmp = pd.DataFrame({"g": g, "y": y, "p": p})
        gm = tmp.groupby("g")[["y", "p"]].mean()
        out["r_between"] = float(gm["y"].corr(gm["p"])) if gm["p"].std() > 1e-12 else np.nan
        yc = tmp["y"] - tmp.groupby("g")["y"].transform("mean")
        pc = tmp["p"] - tmp.groupby("g")["p"].transform("mean")
        out["r_within"] = float(np.corrcoef(yc, pc)[0, 1]) if (pc.std() > 1e-12 and yc.std() > 1e-12) else 0.0
    return out


def cluster_bootstrap_indices(g, B=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    ids = np.unique(g)
    gidx = {s: np.where(g == s)[0] for s in ids}
    return [np.concatenate([gidx[s] for s in rng.choice(ids, len(ids))]) for _ in range(B)]


def run_mixed_rq1(df, predictors, label):
    d = df.copy().reset_index(drop=True)
    used_preds = []
    for v in predictors:
        m = d.groupby("student_id")[v].transform("mean")
        b_sd = d.groupby("student_id")[v].mean().std()
        w = d[v] - m
        w_sd = w.std()
        if b_sd > 1e-12 and w_sd > 1e-12:
            d[v + "_b"] = (m - m.mean()) / b_sd
            d[v + "_w"] = w / w_sd
            used_preds.append(v)

    formula = "quiz_score ~ " + " + ".join([v + "_b" for v in used_preds] + [v + "_w" for v in used_preds]) + " + C(quiz_id)"
    mm = smf.mixedlm(formula, d, groups=d["student_id"]).fit(reml=True)
    ci = mm.conf_int()
    rows = []
    for v in used_preds:
        for lvl, tag in [("_b", "between"), ("_w", "within")]:
            k = v + lvl
            rows.append({
                "var": v,
                "level": tag,
                "b": round(float(mm.params[k]), 4),
                "lo": round(float(ci.loc[k, 0]), 4),
                "hi": round(float(ci.loc[k, 1]), 4),
                "p": round(float(mm.pvalues[k]), 5),
            })

    m0 = smf.mixedlm("quiz_score ~ 1", d, groups=d["student_id"]).fit(reml=True)
    u0 = float(m0.cov_re.iloc[0, 0])
    e0 = float(m0.scale)
    icc = u0 / (u0 + e0) if (u0 + e0) > 0 else np.nan

    feat_iccs = {}
    for v in used_preds:
        try:
            vs = (d[v] - d[v].mean()) / (d[v].std() if d[v].std() > 0 else 1.0)
            tmp_df = pd.DataFrame({"val": vs, "student_id": d["student_id"]})
            mv = smf.mixedlm("val ~ 1", tmp_df, groups=tmp_df["student_id"]).fit(reml=True, maxiter=100)
            uv = float(mv.cov_re.iloc[0, 0])
            ev = float(mv.scale)
            feat_iccs[v] = round(uv / (uv + ev), 3) if (uv + ev) > 0 else np.nan
        except Exception:
            feat_iccs[v] = None

    return {
        "label": label,
        "n_sessions": int(len(d)),
        "n_students": int(d["student_id"].nunique()),
        "icc_score": round(float(icc), 4),
        "var_student_null": round(u0, 4),
        "var_resid_null": round(e0, 4),
        "var_student_full": round(float(mm.cov_re.iloc[0, 0]), 4),
        "var_resid_full": round(float(mm.scale), 4),
        "converged": bool(mm.converged),
        "coefficients": rows,
        "feature_iccs": feat_iccs,
    }


def run_cv_suite(df, label, save_folds=False):
    d = df.copy().reset_index(drop=True)
    y = d["quiz_score"].values
    g = d["student_id"].values
    qd = pd.get_dummies(d["quiz_id"], drop_first=True).astype(float).values

    folds = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(d, y, g)):
        folds[te] = k + 1

    if save_folds:
        fold_df = d[["student_id", "course_code"]].drop_duplicates().copy()
        s2f = dict(zip(d["student_id"], folds))
        fold_df["fold"] = fold_df["student_id"].map(s2f)
        fold_df.sort_values(["student_id", "course_code"]).to_csv(
            os.path.join(OUT_DIR, "fold_assignment.csv"), index=False
        )

    model_specs = {
        "M0_QuizOnly": ("lin", []),
        "M_IComposite": ("icomp", LMS6),
        "M1_SessionLMS6": ("lin", LMS6),
        "M2_PreQuiz6": ("lin", PRE_QUIZ),
        "M3_FullLMS_Linear": ("lin", SESSION_EXT + PRE_QUIZ),
        "M4_FullLMS_HGB": ("hgb", SESSION_EXT + PRE_QUIZ),
    }

    oof = {}
    per_fold_rows = []
    for name, (mtype, cols) in model_specs.items():
        p = np.zeros(len(y))
        for k in range(1, 6):
            tr, te = folds != k, folds == k
            if mtype == "lin":
                if cols:
                    Xa = d[cols].values.astype(float)
                    mu, sd = Xa[tr].mean(0), safe_std(Xa[tr])
                    X = np.hstack([(Xa - mu) / sd, qd])
                else:
                    X = qd
                p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
            elif mtype == "icomp":
                scaled = []
                for c in LMS6:
                    vals = d[c].values.astype(float)
                    lo, hi = vals[tr].min(), vals[tr].max()
                    rng_v = hi - lo if hi > lo else 1.0
                    scaled.append(np.clip((vals - lo) / rng_v, 0.0, 1.5))
                C, V, R, Cd, Ph, Sg = scaled
                I = 0.5 * (1.0 - (C + V + R + Cd) / 4.0) + 0.5 * (Ph + Sg) / 2.0
                Iz = (I - I[tr].mean()) / (I[tr].std() if I[tr].std() > 0 else 1.0)
                X = np.hstack([Iz[:, None], qd])
                p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
            elif mtype == "hgb":
                X = np.hstack([d[cols].values.astype(float), qd])
                mdl = SimpleGBRT(n_estimators=120, learning_rate=0.05, max_depth=3, min_samples_leaf=10, random_state=SEED)
                p[te] = mdl.fit(X[tr], y[tr]).predict(X[te])

            fm = compute_metrics(y[te], p[te])
            per_fold_rows.append({"dataset": label, "model": name, "fold": k, "n_test": int(te.sum()), **fm})
        oof[name] = p

    boots = cluster_bootstrap_indices(g, B=1000, seed=SEED)
    summary = []
    for name in model_specs:
        m = compute_metrics(y, oof[name], g)
        bs_rmse = [float(np.sqrt(np.mean((y[i] - oof[name][i]) ** 2))) for i in boots]
        lo, hi = np.percentile(bs_rmse, [2.5, 97.5])
        summary.append({
            "model": name,
            "RMSE": round(m["RMSE"], 4),
            "RMSE_lo": round(float(lo), 4),
            "RMSE_hi": round(float(hi), 4),
            "MAE": round(m["MAE"], 4),
            "R2": round(m["R2"], 4),
            "r": round(m["r"], 4),
            "r_between": round(m["r_between"], 4) if pd.notna(m["r_between"]) else None,
            "r_within": round(m["r_within"], 4),
        })

    comparisons = [
        ("M1_SessionLMS6", "M0_QuizOnly"),
        ("M_IComposite", "M1_SessionLMS6"),
        ("M2_PreQuiz6", "M0_QuizOnly"),
        ("M3_FullLMS_Linear", "M1_SessionLMS6"),
        ("M3_FullLMS_Linear", "M2_PreQuiz6"),
        ("M4_FullLMS_HGB", "M3_FullLMS_Linear"),
    ]
    diffs = []
    for a, b in comparisons:
        est = float(np.sqrt(np.mean((y - oof[a]) ** 2)) - np.sqrt(np.mean((y - oof[b]) ** 2)))
        bs = [
            float(np.sqrt(np.mean((y[i] - oof[a][i]) ** 2)) - np.sqrt(np.mean((y[i] - oof[b][i]) ** 2)))
            for i in boots
        ]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        diffs.append({
            "compare": f"{a} - {b}",
            "dRMSE": round(est, 4),
            "lo": round(float(lo), 4),
            "hi": round(float(hi), 4),
        })

    if save_folds:
        pd.DataFrame(per_fold_rows).to_csv(os.path.join(OUT_DIR, "cv_per_fold.csv"), index=False)
        oof_df = pd.DataFrame({
            "session_key": d["session_key"],
            "student_id": g,
            "course_code": d["course_code"],
            "quiz_id": d["quiz_id"],
            "fold": folds,
            "y_true": y,
            **{k: np.round(v, 4) for k, v in oof.items()},
        })
        oof_df.to_csv(os.path.join(OUT_DIR, "oof_predictions.csv"), index=False)

    return {
        "label": label,
        "n_sessions": int(len(d)),
        "n_students": int(d["student_id"].nunique()),
        "models": summary,
        "comparisons": diffs,
    }


def run_prior_baseline(df, label):
    d = df[df["prior_quiz_mean_score"].notna()].copy().reset_index(drop=True)
    y = d["quiz_score"].values
    g = d["student_id"].values
    qd = pd.get_dummies(d["quiz_id"], drop_first=True).astype(float).values

    folds = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(d, y, g)):
        folds[te] = k + 1

    specs = {
        "B0_PriorScore": ["prior_quiz_mean_score"],
        "B1_Prior_Plus_PreQuiz": ["prior_quiz_mean_score"] + PRE_QUIZ,
        "B2_Prior_Plus_PreQuiz_SessionLMS": ["prior_quiz_mean_score"] + PRE_QUIZ + SESSION_EXT,
    }
    oof = {}
    for name, cols in specs.items():
        p = np.zeros(len(y))
        Xa = d[cols].values.astype(float)
        for k in range(1, 6):
            tr, te = folds != k, folds == k
            X = np.hstack([(Xa - Xa[tr].mean(0)) / safe_std(Xa[tr]), qd])
            p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
        oof[name] = p

    boots = cluster_bootstrap_indices(g, B=1000, seed=SEED)
    models = []
    for name in specs:
        m = compute_metrics(y, oof[name], g)
        bs_rmse = [float(np.sqrt(np.mean((y[i] - oof[name][i]) ** 2))) for i in boots]
        lo, hi = np.percentile(bs_rmse, [2.5, 97.5])
        models.append({
            "model": name,
            "RMSE": round(m["RMSE"], 4),
            "RMSE_lo": round(float(lo), 4),
            "RMSE_hi": round(float(hi), 4),
            "MAE": round(m["MAE"], 4),
            "R2": round(m["R2"], 4),
            "r_between": round(m["r_between"], 4) if pd.notna(m["r_between"]) else None,
            "r_within": round(m["r_within"], 4),
        })

    diffs = []
    for a, b in [
        ("B1_Prior_Plus_PreQuiz", "B0_PriorScore"),
        ("B2_Prior_Plus_PreQuiz_SessionLMS", "B1_Prior_Plus_PreQuiz"),
        ("B2_Prior_Plus_PreQuiz_SessionLMS", "B0_PriorScore"),
    ]:
        est = float(np.sqrt(np.mean((y - oof[a]) ** 2)) - np.sqrt(np.mean((y - oof[b]) ** 2)))
        bs = [
            float(np.sqrt(np.mean((y[i] - oof[a][i]) ** 2)) - np.sqrt(np.mean((y[i] - oof[b][i]) ** 2)))
            for i in boots
        ]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        diffs.append({"compare": f"{a} - {b}", "dRMSE": round(est, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)})

    return {
        "label": label,
        "n_sessions": int(len(d)),
        "n_students": int(d["student_id"].nunique()),
        "models": models,
        "comparisons": diffs,
    }


def group_shapley(df, groups, target="quiz_score", B=300):
    d = df.reset_index(drop=True)
    names = list(groups.keys())
    n = len(names)
    all_cols = sum([groups[k] for k in names], [])
    col_idx = {c: i for i, c in enumerate(all_cols)}
    grp_idx = {k: [col_idx[c] for c in cols] for k, cols in groups.items()}
    X_full = d[all_cols].values.astype(float)
    y_full = d[target].values.astype(float)

    def calc_once(Xmat, yv):
        yc = yv - yv.mean()
        sst = float(np.dot(yc, yc))
        if sst <= 1e-12:
            return {gn: 0.0 for gn in names}, 0.0
        Xc = Xmat - Xmat.mean(axis=0)
        cache = {(): 0.0}

        def R(S):
            key = tuple(sorted(S))
            if key not in cache:
                idx_c = sum([grp_idx[x] for x in key], [])
                Xs = Xc[:, idx_c]
                beta, _, _, _ = np.linalg.lstsq(Xs, yc, rcond=None)
                resid = yc - Xs @ beta
                cache[key] = max(0.0, float(1.0 - np.dot(resid, resid) / sst))
            return cache[key]

        res = {}
        for gn in names:
            others = [o for o in names if o != gn]
            tot = 0.0
            for k in range(n):
                w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                for S in itertools.combinations(others, k):
                    tot += w * (R(S + (gn,)) - R(S))
            res[gn] = tot
        return res, R(tuple(names))

    sh, total_r2 = calc_once(X_full, y_full)
    boots = cluster_bootstrap_indices(d["student_id"].values, B=B, seed=SEED)
    bs_shares = []
    for idx in boots:
        shb, tb = calc_once(X_full[idx], y_full[idx])
        if tb > 1e-9:
            bs_shares.append({k: v / tb for k, v in shb.items()})
    bs_df = pd.DataFrame(bs_shares)

    out_shares = {}
    for k, v in sh.items():
        share = v / total_r2 if total_r2 > 1e-9 else 0.0
        out_shares[k] = {
            "r2_contrib": round(float(v), 4),
            "share": round(float(share), 4),
            "lo": round(float(bs_df[k].quantile(0.025)), 4),
            "hi": round(float(bs_df[k].quantile(0.975)), 4),
        }
    return {"total_R2": round(float(total_r2), 4), "channels": out_shares}


def run_cross_course_transfer(df):
    results = []
    feats = SESSION_EXT + PRE_QUIZ
    for tr_c, te_c in [("INT1319", "MUL13151"), ("MUL13151", "INT1319")]:
        dtr = df[df["course_code"] == tr_c].copy()
        tr_students = set(dtr["student_id"])
        dte = df[(df["course_code"] == te_c) & (~df["student_id"].isin(tr_students))].copy()

        Xtr_raw = dtr[feats].values.astype(float)
        Xte_raw = dte[feats].values.astype(float)
        Xtr = (Xtr_raw - Xtr_raw.mean(0)) / safe_std(Xtr_raw)
        Xte = (Xte_raw - Xte_raw.mean(0)) / safe_std(Xte_raw)

        Xte_trnorm = (Xte_raw - Xtr_raw.mean(0)) / safe_std(Xtr_raw)

        ytr = dtr["quiz_score"].values
        yte = dte["quiz_score"].values
        gte = dte["student_id"].values

        mdl = LinearRegression().fit(Xtr, ytr)
        p_within_norm = mdl.predict(Xte)
        p_raw_norm = mdl.predict(Xte_trnorm)

        m_wn = compute_metrics(yte, p_within_norm, gte)
        m_rn = compute_metrics(yte, p_raw_norm, gte)

        results.append({
            "train_course": tr_c,
            "test_course": te_c,
            "n_train": int(len(dtr)),
            "n_test_disjoint": int(len(dte)),
            "test_students_disjoint": int(dte["student_id"].nunique()),
            "transfer_course_zscore": {k: round(v, 4) if pd.notna(v) else None for k, v in m_wn.items()},
            "transfer_train_scaler": {k: round(v, 4) if pd.notna(v) else None for k, v in m_rn.items()},
        })
    return results


def main():
    first_df = pd.read_csv(os.path.join(PROC_DIR, "moodle_first_attempts.csv"))
    all_df = pd.read_csv(os.path.join(PROC_DIR, "moodle_all_attempts.csv"))
    all_df = all_df[(all_df["consented"] == 1) & (all_df["log_matched"] == 1)].reset_index(drop=True)

    desc_cols = ["quiz_score", "active_duration_sec", "wall_duration_sec"] + LMS6 + PRE_QUIZ
    desc = first_df[desc_cols].agg(["mean", "std", "median", "min", "max"]).T.round(3)
    corr_score = first_df[LMS6 + PRE_QUIZ + ["active_duration_sec"]].corrwith(first_df["quiz_score"]).round(4)

    quiz_summary = []
    for (cc, qid, qt, qtype), grp in first_df.groupby(["course_code", "quiz_id", "quiz_title", "quiz_type"]):
        quiz_summary.append({
            "course_code": cc,
            "quiz_id": qid,
            "quiz_title": qt,
            "quiz_type": qtype,
            "n_sessions": int(len(grp)),
            "score_mean": round(float(grp["quiz_score"].mean()), 3),
            "score_sd": round(float(grp["quiz_score"].std()), 3),
            "score_median": round(float(grp["quiz_score"].median()), 3),
            "active_min_median": round(float(grp["active_duration_sec"].median() / 60.0), 2),
            "clicks_mean": round(float(grp["n_clicks_session"].mean()), 1),
            "revisits_mean": round(float(grp["n_questions_revisited"].mean()), 2),
            "idle_sec_mean": round(float(grp["total_idle_seconds"].mean()), 1),
        })

    rq1_vars = [
        "n_clicks_session",
        "n_questions_revisited",
        "click_rate_per_min",
        "total_idle_seconds",
        "pre_video_views",
        "pre_slide_views",
        "pre_active_days",
    ]
    rq1_combined = run_mixed_rq1(first_df, rq1_vars, "Combined (INT1319 + MUL13151, first attempts)")
    rq1_int = run_mixed_rq1(first_df[first_df.course_code == "INT1319"], rq1_vars, "INT1319 only (first attempts)")
    rq1_mul = run_mixed_rq1(first_df[first_df.course_code == "MUL13151"], rq1_vars, "MUL13151 only (first attempts)")
    rq1_all_att = run_mixed_rq1(all_df, rq1_vars, "Combined (all attempts sensitivity)")

    rq2_combined = run_cv_suite(first_df, "Combined_FirstAttempts", save_folds=True)
    rq2_int = run_cv_suite(first_df[first_df.course_code == "INT1319"], "INT1319_FirstAttempts", save_folds=False)
    rq2_mul = run_cv_suite(first_df[first_df.course_code == "MUL13151"], "MUL13151_FirstAttempts", save_folds=False)
    rq2_no_long = run_cv_suite(first_df[first_df.long_session_flag == 0], "NoLongSessions_le_60min", save_folds=False)
    rq2_all_att = run_cv_suite(all_df, "AllAttempts_Sensitivity", save_folds=False)

    prior_combined = run_prior_baseline(first_df, "Combined_FirstAttempts_Prior")
    prior_int = run_prior_baseline(first_df[first_df.course_code == "INT1319"], "INT1319_FirstAttempts_Prior")
    prior_mul = run_prior_baseline(first_df[first_df.course_code == "MUL13151"], "MUL13151_FirstAttempts_Prior")

    lms_groups = {
        "Session Activity": ["n_clicks_session", "n_page_views", "click_rate_per_min", "active_duration_sec"],
        "Revisit & Idle": ["n_questions_revisited", "n_idle_periods_30s", "total_idle_seconds"],
        "Pre-Quiz Content": ["pre_video_views", "pre_slide_views", "pre_forum_events"],
        "Study Regularity": ["pre_active_days", "pre_study_regularity", "pre_total_course_events"],
    }
    rq3_combined = group_shapley(first_df, lms_groups, B=300)
    rq3_int = group_shapley(first_df[first_df.course_code == "INT1319"], lms_groups, B=300)
    rq3_mul = group_shapley(first_df[first_df.course_code == "MUL13151"], lms_groups, B=300)

    cross_course = run_cross_course_transfer(first_df)

    corr_lms6 = first_df[LMS6].corr().round(3).to_dict()

    out = {
        "source": "Moodle exports (INT1319 & MUL13151, Semester 1, 2025-2026)",
        "primary_sample": {
            "n_sessions": int(len(first_df)),
            "n_students": int(first_df["student_id"].nunique()),
            "n_int1319": int((first_df["course_code"] == "INT1319").sum()),
            "n_mul13151": int((first_df["course_code"] == "MUL13151").sum()),
            "n_long_sessions_gt_60min": int((first_df["long_session_flag"] == 1).sum()),
        },
        "descriptives": desc.to_dict(orient="index"),
        "correlations_with_score": corr_score.to_dict(),
        "corr_lms6": corr_lms6,
        "quiz_summary": quiz_summary,
        "rq1": {
            "combined": rq1_combined,
            "INT1319": rq1_int,
            "MUL13151": rq1_mul,
            "all_attempts": rq1_all_att,
        },
        "rq2": {
            "combined": rq2_combined,
            "INT1319": rq2_int,
            "MUL13151": rq2_mul,
            "no_long_sessions": rq2_no_long,
            "all_attempts": rq2_all_att,
        },
        "prior_baseline": {
            "combined": prior_combined,
            "INT1319": prior_int,
            "MUL13151": prior_mul,
        },
        "rq3_shapley": {
            "combined": rq3_combined,
            "INT1319": rq3_int,
            "MUL13151": rq3_mul,
        },
        "cross_course_transfer": cross_course,
    }

    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Main analysis complete.")
    print(f"Primary Sample: N={len(first_df)} first-attempt sessions, {first_df['student_id'].nunique()} students")
    print(f"Score ICC: Combined={rq1_combined['icc_score']}, INT1319={rq1_int['icc_score']}, MUL13151={rq1_mul['icc_score']}")
    print("\n--- Correlations with Quiz Score (First Attempts) ---")
    for k, v in corr_score.items():
        print(f"  {k:25s}: r = {v:+.4f}")
    print("\n--- RQ1 Combined MixedLM (points per SD) ---")
    print(pd.DataFrame(rq1_combined["coefficients"]).to_string(index=False))
    print("\n--- RQ2 Combined Out-of-Sample CV ---")
    print(pd.DataFrame(rq2_combined["models"]).to_string(index=False))
    print("\n--- RQ2 RMSE Differences (Bootstrap 95% CI) ---")
    print(pd.DataFrame(rq2_combined["comparisons"]).to_string(index=False))
    print("\n--- Prior-Score Baseline (Combined) ---")
    print(pd.DataFrame(prior_combined["models"]).to_string(index=False))
    print("\n--- RQ3 Group Shapley (Combined) ---")
    print(f"  Total R2 = {rq3_combined['total_R2']}")
    for ch, vals in rq3_combined["channels"].items():
        print(f"  {ch:20s}: share={vals['share']:.3f} [{vals['lo']:.3f}, {vals['hi']:.3f}] (R2={vals['r2_contrib']:.4f})")
    print("\n--- Cross-Course Transfer ---")
    for cc in cross_course:
        print(f"  {cc['train_course']} -> {cc['test_course']} (n={cc['n_test_disjoint']}): r={cc['transfer_course_zscore']['r']}, RMSE={cc['transfer_course_zscore']['RMSE']}, within_r={cc['transfer_course_zscore']['r_within']}")


if __name__ == "__main__":
    main()
