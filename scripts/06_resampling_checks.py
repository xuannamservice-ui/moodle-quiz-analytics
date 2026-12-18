"""Resampling checks: repeated 5-fold CV, nested CV, refitted cluster bootstrap, permutations, LOGO-CV."""
import itertools
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

from config import OUT_VER as VER_DIR, PROC_DIR, ensure_dirs

SEED = 42
ensure_dirs()

PROGRESS_PATH = os.path.join(VER_DIR, "resampling_progress.json")
RESULTS_PATH = os.path.join(VER_DIR, "resampling_results.json")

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
RQ1_CORE = ["n_clicks_session", "n_questions_revisited", "click_rate_per_min", "total_idle_seconds"]


class SimpleGBRT:
    def __init__(self, n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=10, random_state=42):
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
            t = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state + m,
            )
            t.fit(X, y - pred)
            pred += self.learning_rate * t.predict(X)
            self.trees.append(t)
        return self

    def predict(self, X):
        pred = np.full(len(X), self.init_val, dtype=float)
        for t in self.trees:
            pred += self.learning_rate * t.predict(X)
        return pred


def safe_std(a):
    s = np.std(a, axis=0)
    return np.where(s == 0, 1.0, s)


def random_group_folds(groups, n_splits=5, rng=None):
    uniq = np.unique(groups)
    perm = rng.permutation(uniq)
    stu_to_fold = {s: (i % n_splits) + 1 for i, s in enumerate(perm)}
    return np.array([stu_to_fold[s] for s in groups], dtype=int)


def calc_metrics(y, p, g):
    e = y - p
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    denom = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum(e ** 2) / denom) if denom > 0 else 0.0
    dfm = pd.DataFrame({"g": g, "y": y, "p": p})
    gm = dfm.groupby("g")[["y", "p"]].mean()
    rb = float(gm["y"].corr(gm["p"])) if gm["p"].std() > 1e-12 else 0.0
    yc = dfm["y"] - dfm.groupby("g")["y"].transform("mean")
    pc = dfm["p"] - dfm.groupby("g")["p"].transform("mean")
    rw = float(np.corrcoef(yc, pc)[0, 1]) if (pc.std() > 1e-12 and yc.std() > 1e-12) else 0.0
    return rmse, mae, r2, rb, rw


def compute_icomp_oof(d, y, qd, folds):
    p = np.zeros(len(y))
    raw_cols = [d[c].values.astype(float) for c in LMS6]
    for k in range(1, 6):
        tr, te = folds != k, folds == k
        sc = []
        for vals in raw_cols:
            lo, hi = vals[tr].min(), vals[tr].max()
            sc.append(np.clip((vals - lo) / (hi - lo if hi > lo else 1.0), 0.0, 1.5))
        sC, sV, sR, sCd, sPh, sSg = sc
        I_val = 0.5 * (1.0 - (sC + sV + sR + sCd) / 4.0) + 0.5 * (sPh + sSg) / 2.0
        Iz = (I_val - I_val[tr].mean()) / (I_val[tr].std() or 1.0)
        X = np.hstack([Iz[:, None], qd])
        p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
    return p


def write_progress(state):
    state["updated_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def save_results(res):
    res["updated_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)


def stage1_repeated_cv(df_first, progress, results, R=100):
    t0 = time.time()
    rng = np.random.default_rng(SEED + 1)
    datasets = {
        "combined": df_first.reset_index(drop=True),
        "INT1319": df_first[df_first.course_code == "INT1319"].reset_index(drop=True),
        "MUL13151": df_first[df_first.course_code == "MUL13151"].reset_index(drop=True),
    }
    stage_out = {}
    total_steps = len(datasets) * R
    done = 0

    for dname, d in datasets.items():
        y = d["quiz_score"].values.astype(float)
        g = d["student_id"].values
        qd = pd.get_dummies(d["quiz_id"], drop_first=True).astype(float).values
        X_lms6 = d[LMS6].values.astype(float)
        X_pre = d[PRE_QUIZ].values.astype(float)
        X_full = d[SESSION_EXT + PRE_QUIZ].values.astype(float)

        rec = {m: [] for m in ["M0_QuizOnly", "M_IComposite", "M1_SessionLMS6", "M2_PreQuiz6", "M3_FullLMS_OLS", "M4_Ridge10", "M5_Lasso005", "M6_GBRT"]}
        deltas = {"LMS6_minus_M0": [], "IComp_minus_LMS6": [], "GBRT_minus_LMS6": []}

        for rep in range(R):
            folds = random_group_folds(g, n_splits=5, rng=rng)
            oofs = {}

            p = np.zeros(len(y))
            for k in range(1, 6):
                tr, te = folds != k, folds == k
                p[te] = LinearRegression().fit(qd[tr], y[tr]).predict(qd[te])
            oofs["M0_QuizOnly"] = p

            oofs["M_IComposite"] = compute_icomp_oof(d, y, qd, folds)

            for nm, Xa, mdl_fn in [
                ("M1_SessionLMS6", X_lms6, lambda: LinearRegression()),
                ("M2_PreQuiz6", X_pre, lambda: LinearRegression()),
                ("M3_FullLMS_OLS", X_full, lambda: LinearRegression()),
                ("M4_Ridge10", X_full, lambda: Ridge(alpha=10.0)),
                ("M5_Lasso005", X_full, lambda: Lasso(alpha=0.05, max_iter=2000)),
            ]:
                p = np.zeros(len(y))
                for k in range(1, 6):
                    tr, te = folds != k, folds == k
                    X = np.hstack([(Xa - Xa[tr].mean(0)) / safe_std(Xa[tr]), qd])
                    p[te] = mdl_fn().fit(X[tr], y[tr]).predict(X[te])
                oofs[nm] = p

            p = np.zeros(len(y))
            X_gb = np.hstack([X_full, qd])
            for k in range(1, 6):
                tr, te = folds != k, folds == k
                p[te] = SimpleGBRT(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=SEED + rep * 10 + k).fit(X_gb[tr], y[tr]).predict(X_gb[te])
            oofs["M6_GBRT"] = p

            for nm, pv in oofs.items():
                rmse, mae, r2, rb, rw = calc_metrics(y, pv, g)
                rec[nm].append((rmse, mae, r2, rb, rw))

            r_m0 = rec["M0_QuizOnly"][-1][0]
            r_ic = rec["M_IComposite"][-1][0]
            r_l6 = rec["M1_SessionLMS6"][-1][0]
            r_gb = rec["M6_GBRT"][-1][0]
            deltas["LMS6_minus_M0"].append(r_l6 - r_m0)
            deltas["IComp_minus_LMS6"].append(r_ic - r_l6)
            deltas["GBRT_minus_LMS6"].append(r_gb - r_l6)

            done += 1
            if done % 10 == 0 or done == total_steps:
                progress["current_stage"] = f"Stage 1/5: Repeated 5-Fold CV ({dname} {rep+1}/{R})"
                progress["stage_pct"] = round(done / total_steps * 100, 1)
                progress["overall_pct"] = round((done / total_steps) * 20.0, 1)
                write_progress(progress)

        summary_models = []
        for nm, vals in rec.items():
            arr = np.array(vals)
            summary_models.append({
                "model": nm,
                "RMSE_mean": round(float(arr[:, 0].mean()), 4),
                "RMSE_sd": round(float(arr[:, 0].std()), 4),
                "RMSE_p2_5": round(float(np.percentile(arr[:, 0], 2.5)), 4),
                "RMSE_p97_5": round(float(np.percentile(arr[:, 0], 97.5)), 4),
                "R2_mean": round(float(arr[:, 2].mean()), 4),
                "R2_sd": round(float(arr[:, 2].std()), 4),
                "r_between_mean": round(float(arr[:, 3].mean()), 4),
                "r_within_mean": round(float(arr[:, 4].mean()), 4),
            })
        summary_deltas = {
            k: {
                "mean": round(float(np.mean(v)), 4),
                "sd": round(float(np.std(v)), 4),
                "p2_5": round(float(np.percentile(v, 2.5)), 4),
                "p97_5": round(float(np.percentile(v, 97.5)), 4),
                "share_positive": round(float(np.mean(np.array(v) > 0)), 4),
            }
            for k, v in deltas.items()
        }
        stage_out[dname] = {"R_repeats": R, "n_sessions": int(len(d)), "models": summary_models, "deltas": summary_deltas}

    stage_out["elapsed_sec"] = round(time.time() - t0, 1)
    results["stage1_repeated_cv"] = stage_out
    save_results(results)
    print(f"[Stage 1 DONE in {stage_out['elapsed_sec']}s] Repeated 5-fold CV (R={R}) saved.", flush=True)


def stage2_nested_cv(df_first, progress, results, R=20):
    t0 = time.time()
    rng = np.random.default_rng(SEED + 2)
    datasets = {
        "combined": df_first.reset_index(drop=True),
        "INT1319": df_first[df_first.course_code == "INT1319"].reset_index(drop=True),
    }
    ridge_grid = [0.01, 0.1, 1.0, 10.0, 50.0, 200.0]
    lasso_grid = [0.001, 0.005, 0.02, 0.08, 0.25]
    gbrt_grid = [(2, 0.05, 80), (3, 0.05, 100), (4, 0.05, 120), (3, 0.03, 150)]

    out = {}
    total = len(datasets) * R * 5
    done = 0

    for dname, d in datasets.items():
        y = d["quiz_score"].values.astype(float)
        g = d["student_id"].values
        qd = pd.get_dummies(d["quiz_id"], drop_first=True).astype(float).values
        Xa = d[SESSION_EXT + PRE_QUIZ].values.astype(float)

        rec = {"Nested_Ridge": [], "Nested_Lasso": [], "Nested_GBRT": []}
        chosen_params = {"Ridge_alpha": [], "Lasso_alpha": [], "GBRT_cfg": []}

        for rep in range(R):
            outer_f = random_group_folds(g, n_splits=5, rng=rng)
            p_r = np.zeros(len(y))
            p_l = np.zeros(len(y))
            p_g = np.zeros(len(y))

            for ok in range(1, 6):
                tr_mask, te_mask = outer_f != ok, outer_f == ok
                g_tr = g[tr_mask]
                y_tr = y[tr_mask]
                X_tr_raw = Xa[tr_mask]
                qd_tr = qd[tr_mask]
                inner_f = random_group_folds(g_tr, n_splits=5, rng=rng)

                best_a_r, best_mse_r = ridge_grid[0], 1e18
                for a in ridge_grid:
                    mses = []
                    for ik in range(1, 6):
                        itr, ite = inner_f != ik, inner_f == ik
                        Xs = np.hstack([(X_tr_raw - X_tr_raw[itr].mean(0)) / safe_std(X_tr_raw[itr]), qd_tr])
                        pr = Ridge(alpha=a).fit(Xs[itr], y_tr[itr]).predict(Xs[ite])
                        mses.append(float(np.mean((y_tr[ite] - pr) ** 2)))
                    if np.mean(mses) < best_mse_r:
                        best_mse_r, best_a_r = np.mean(mses), a
                chosen_params["Ridge_alpha"].append(best_a_r)

                best_a_l, best_mse_l = lasso_grid[0], 1e18
                for a in lasso_grid:
                    mses = []
                    for ik in range(1, 6):
                        itr, ite = inner_f != ik, inner_f == ik
                        Xs = np.hstack([(X_tr_raw - X_tr_raw[itr].mean(0)) / safe_std(X_tr_raw[itr]), qd_tr])
                        pl = Lasso(alpha=a, max_iter=2000).fit(Xs[itr], y_tr[itr]).predict(Xs[ite])
                        mses.append(float(np.mean((y_tr[ite] - pl) ** 2)))
                    if np.mean(mses) < best_mse_l:
                        best_mse_l, best_a_l = np.mean(mses), a
                chosen_params["Lasso_alpha"].append(best_a_l)

                best_cfg, best_mse_g = gbrt_grid[0], 1e18
                X_tr_gb = np.hstack([X_tr_raw, qd_tr])
                for cfg in gbrt_grid:
                    mses = []
                    for ik in range(1, 6):
                        itr, ite = inner_f != ik, inner_f == ik
                        pg = SimpleGBRT(n_estimators=cfg[2], learning_rate=cfg[1], max_depth=cfg[0], random_state=SEED + ik).fit(X_tr_gb[itr], y_tr[itr]).predict(X_tr_gb[ite])
                        mses.append(float(np.mean((y_tr[ite] - pg) ** 2)))
                    if np.mean(mses) < best_mse_g:
                        best_mse_g, best_cfg = np.mean(mses), cfg
                chosen_params["GBRT_cfg"].append(f"d{best_cfg[0]}_lr{best_cfg[1]}_n{best_cfg[2]}")

                mu, sd = Xa[tr_mask].mean(0), safe_std(Xa[tr_mask])
                X_all_s = np.hstack([(Xa - mu) / sd, qd])
                p_r[te_mask] = Ridge(alpha=best_a_r).fit(X_all_s[tr_mask], y[tr_mask]).predict(X_all_s[te_mask])
                p_l[te_mask] = Lasso(alpha=best_a_l, max_iter=2000).fit(X_all_s[tr_mask], y[tr_mask]).predict(X_all_s[te_mask])
                X_all_gb = np.hstack([Xa, qd])
                p_g[te_mask] = SimpleGBRT(n_estimators=best_cfg[2], learning_rate=best_cfg[1], max_depth=best_cfg[0], random_state=SEED + rep * 10 + ok).fit(X_all_gb[tr_mask], y[tr_mask]).predict(X_all_gb[te_mask])

                done += 1
                if done % 5 == 0 or done == total:
                    progress["current_stage"] = f"Stage 2/5: Nested CV ({dname} rep {rep+1}/{R}, fold {ok}/5)"
                    progress["stage_pct"] = round(done / total * 100, 1)
                    progress["overall_pct"] = round(20.0 + (done / total) * 25.0, 1)
                    write_progress(progress)

            rec["Nested_Ridge"].append(calc_metrics(y, p_r, g))
            rec["Nested_Lasso"].append(calc_metrics(y, p_l, g))
            rec["Nested_GBRT"].append(calc_metrics(y, p_g, g))

        models_sum = []
        for nm, vals in rec.items():
            arr = np.array(vals)
            models_sum.append({
                "model": nm,
                "RMSE_mean": round(float(arr[:, 0].mean()), 4),
                "RMSE_sd": round(float(arr[:, 0].std()), 4),
                "RMSE_p2_5": round(float(np.percentile(arr[:, 0], 2.5)), 4),
                "RMSE_p97_5": round(float(np.percentile(arr[:, 0], 97.5)), 4),
                "R2_mean": round(float(arr[:, 2].mean()), 4),
                "r_within_mean": round(float(arr[:, 4].mean()), 4),
            })
        out[dname] = {
            "R_repeats": R,
            "models": models_sum,
            "top_selected_hyperparams": {
                k: pd.Series(v).value_counts().head(3).to_dict() for k, v in chosen_params.items()
            },
        }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    results["stage2_nested_cv"] = out
    save_results(results)
    print(f"[Stage 2 DONE in {out['elapsed_sec']}s] Nested CV (R={R}) saved.", flush=True)


def fast_shapley_shares(X_full, y_full, grp_idx, names):
    yc = y_full - y_full.mean()
    sst = float(np.dot(yc, yc))
    if sst <= 1e-12:
        return {n: 0.0 for n in names}, 0.0
    Xc = X_full - X_full.mean(0)
    cache = {(): 0.0}

    def R(S):
        key = tuple(sorted(S))
        if key not in cache:
            ic = sum([grp_idx[x] for x in key], [])
            Xs = Xc[:, ic]
            beta, _, _, _ = np.linalg.lstsq(Xs, yc, rcond=None)
            res = yc - Xs @ beta
            cache[key] = max(0.0, float(1.0 - np.dot(res, res) / sst))
        return cache[key]

    sh = {}
    n = len(names)
    for gn in names:
        others = [o for o in names if o != gn]
        tot = 0.0
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for S in itertools.combinations(others, k):
                tot += w * (R(S + (gn,)) - R(S))
        sh[gn] = tot
    tr2 = R(tuple(names))
    return ({k: v / tr2 for k, v in sh.items()} if tr2 > 1e-9 else {k: 0.0 for k in sh}), tr2


def stage3_full_refit_bootstrap(df_first, progress, results, B=1000):
    t0 = time.time()
    rng = np.random.default_rng(SEED + 3)
    datasets = {
        "combined": df_first.reset_index(drop=True),
        "INT1319": df_first[df_first.course_code == "INT1319"].reset_index(drop=True),
    }
    lms_groups = {
        "Session Activity": ["n_clicks_session", "n_page_views", "click_rate_per_min", "active_duration_sec"],
        "Revisit & Idle": ["n_questions_revisited", "n_idle_periods_30s", "total_idle_seconds"],
        "Pre-Quiz Content": ["pre_video_views", "pre_slide_views", "pre_forum_events"],
        "Study Regularity": ["pre_active_days", "pre_study_regularity", "pre_total_course_events"],
    }
    sh_names = list(lms_groups.keys())
    all_sh_cols = sum([lms_groups[k] for k in sh_names], [])
    col_i = {c: i for i, c in enumerate(all_sh_cols)}
    grp_idx = {k: [col_i[c] for c in cols] for k, cols in lms_groups.items()}

    out = {}
    total = len(datasets) * B
    done = 0

    for dname, d in datasets.items():
        ids = d["student_id"].unique()
        gi = {s: d.index[d["student_id"] == s].values for s in ids}

        mixed_rec = {f"{v}_{lvl}": [] for v in RQ1_CORE for lvl in ("b", "w")}
        icc_rec = []
        cv_rec = {"RMSE_M0": [], "RMSE_IComp": [], "RMSE_LMS6": [], "dRMSE_IC_LMS6": [], "dRMSE_LMS6_M0": []}
        sh_rec = {k: [] for k in sh_names}
        sh_r2_rec = []
        nonconv = 0
        conv_checkpoints = {}

        for b in range(B):
            pick = rng.choice(ids, size=len(ids), replace=True)
            parts = []
            for k_idx, s in enumerate(pick):
                p = d.iloc[gi[s]].copy()
                p["boot_sid"] = f"b{k_idx}"
                parts.append(p)
            db = pd.concat(parts, ignore_index=True)

            dm = db.copy()
            for v in RQ1_CORE:
                m = dm.groupby("boot_sid")[v].transform("mean")
                bsd = dm.groupby("boot_sid")[v].mean().std()
                w = dm[v] - m
                wsd = w.std()
                dm[v + "_b"] = (m - m.mean()) / (bsd if bsd > 1e-12 else 1.0)
                dm[v + "_w"] = w / (wsd if wsd > 1e-12 else 1.0)
            f = "quiz_score ~ " + " + ".join([v + "_b" for v in RQ1_CORE] + [v + "_w" for v in RQ1_CORE]) + " + C(quiz_id)"
            try:
                mm = smf.mixedlm(f, dm, groups=dm["boot_sid"]).fit(reml=True, maxiter=80)
                m0 = smf.mixedlm("quiz_score ~ 1", dm, groups=dm["boot_sid"]).fit(reml=True, maxiter=80)
                if mm.converged and m0.converged:
                    for v in RQ1_CORE:
                        mixed_rec[v + "_b"].append(float(mm.params[v + "_b"]))
                        mixed_rec[v + "_w"].append(float(mm.params[v + "_w"]))
                    icc_rec.append(float(m0.cov_re.iloc[0, 0] / (m0.cov_re.iloc[0, 0] + m0.scale)))
                else:
                    nonconv += 1
            except Exception:
                nonconv += 1

            yb = db["quiz_score"].values.astype(float)
            gb = db["boot_sid"].values
            qdb = pd.get_dummies(db["quiz_id"], drop_first=True).astype(float).values
            folds = random_group_folds(gb, n_splits=5, rng=rng)
            Xa = db[LMS6].values.astype(float)

            p0, pl6 = np.zeros(len(yb)), np.zeros(len(yb))
            for kf in range(1, 6):
                tr, te = folds != kf, folds == kf
                p0[te] = LinearRegression().fit(qdb[tr], yb[tr]).predict(qdb[te])
                X = np.hstack([(Xa - Xa[tr].mean(0)) / safe_std(Xa[tr]), qdb])
                pl6[te] = LinearRegression().fit(X[tr], yb[tr]).predict(X[te])
            pic = compute_icomp_oof(db, yb, qdb, folds)

            r0 = float(np.sqrt(np.mean((yb - p0) ** 2)))
            ric = float(np.sqrt(np.mean((yb - pic) ** 2)))
            rl6 = float(np.sqrt(np.mean((yb - pl6) ** 2)))
            cv_rec["RMSE_M0"].append(r0)
            cv_rec["RMSE_IComp"].append(ric)
            cv_rec["RMSE_LMS6"].append(rl6)
            cv_rec["dRMSE_IC_LMS6"].append(ric - rl6)
            cv_rec["dRMSE_LMS6_M0"].append(rl6 - r0)

            sh, tr2 = fast_shapley_shares(db[all_sh_cols].values.astype(float), yb, grp_idx, sh_names)
            for k_s in sh_names:
                sh_rec[k_s].append(sh[k_s])
            sh_r2_rec.append(tr2)

            done += 1
            if (b + 1) in (100, 250, 500, 750, 1000):
                arr_d = np.array(cv_rec["dRMSE_IC_LMS6"])
                conv_checkpoints[str(b + 1)] = {
                    "dRMSE_IC_LMS6_mean": round(float(arr_d.mean()), 4),
                    "dRMSE_IC_LMS6_lo": round(float(np.percentile(arr_d, 2.5)), 4),
                    "dRMSE_IC_LMS6_hi": round(float(np.percentile(arr_d, 97.5)), 4),
                    "b_click_rate_w_lo": round(float(np.percentile(mixed_rec["click_rate_per_min_w"], 2.5)), 4) if mixed_rec["click_rate_per_min_w"] else None,
                    "b_click_rate_w_hi": round(float(np.percentile(mixed_rec["click_rate_per_min_w"], 97.5)), 4) if mixed_rec["click_rate_per_min_w"] else None,
                }
            if done % 25 == 0 or done == total:
                progress["current_stage"] = f"Stage 3/5: Full-Refit Bootstrap ({dname} {b+1}/{B})"
                progress["stage_pct"] = round(done / total * 100, 1)
                progress["overall_pct"] = round(45.0 + (done / total) * 35.0, 1)
                write_progress(progress)

        def summ(arr):
            a = np.array(arr)
            return {
                "mean": round(float(a.mean()), 4),
                "sd": round(float(a.std()), 4),
                "p2_5": round(float(np.percentile(a, 2.5)), 4),
                "p97_5": round(float(np.percentile(a, 97.5)), 4),
            }

        out[dname] = {
            "B": B,
            "mixedlm_nonconverged": int(nonconv),
            "icc_refit": summ(icc_rec),
            "mixedlm_refit": {k: summ(v) for k, v in mixed_rec.items()},
            "cv_refit": {k: summ(v) for k, v in cv_rec.items()},
            "shapley_refit": {k: summ(v) for k, v in sh_rec.items()},
            "shapley_total_R2": summ(sh_r2_rec),
            "convergence_trajectory": conv_checkpoints,
        }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    results["stage3_full_refit_bootstrap"] = out
    save_results(results)
    print(f"[Stage 3 DONE in {out['elapsed_sec']}s] Full-Refit Bootstrap (B={B}) saved.", flush=True)


def stage4_permutation_tests(df_first, progress, results, P=1000):
    t0 = time.time()
    rng = np.random.default_rng(SEED + 4)
    datasets = {
        "combined": df_first.reset_index(drop=True),
        "INT1319": df_first[df_first.course_code == "INT1319"].reset_index(drop=True),
    }
    out = {}
    total = len(datasets) * P
    done = 0

    for dname, d in datasets.items():
        y = d["quiz_score"].values.astype(float)
        g = d["student_id"].values
        qd = pd.get_dummies(d["quiz_id"], drop_first=True).astype(float).values
        Xa = d[LMS6].values.astype(float)
        folds = np.zeros(len(y), dtype=int)
        for k, (_, te) in enumerate(GroupKFold(5).split(d, y, g)):
            folds[te] = k + 1

        X_fold_s = {}
        for k in range(1, 6):
            tr = folds != k
            X_fold_s[k] = np.hstack([(Xa - Xa[tr].mean(0)) / safe_std(Xa[tr]), qd])

        def eval_y(yv):
            p0, pl6 = np.zeros(len(yv)), np.zeros(len(yv))
            for k in range(1, 6):
                tr, te = folds != k, folds == k
                p0[te] = LinearRegression().fit(qd[tr], yv[tr]).predict(qd[te])
                pl6[te] = LinearRegression().fit(X_fold_s[k][tr], yv[tr]).predict(X_fold_s[k][te])
            r0, _, _, _, _ = calc_metrics(yv, p0, g)
            rl6, _, r2_l6, _, rw_l6 = calc_metrics(yv, pl6, g)
            return r0 - rl6, r2_l6, rw_l6

        obs_gain, obs_r2, obs_rw = eval_y(y)

        stu_idx = [np.where(g == s)[0] for s in np.unique(g)]
        null_rw_within = []
        null_gain_full = []
        for p_i in range(P):
            yw = y.copy()
            for ix in stu_idx:
                if len(ix) > 1:
                    yw[ix] = rng.permutation(yw[ix])
            _, _, rw_null = eval_y(yw)
            null_rw_within.append(rw_null)

            yf = rng.permutation(y)
            gain_null, _, _ = eval_y(yf)
            null_gain_full.append(gain_null)

            done += 1
            if done % 50 == 0 or done == total:
                progress["current_stage"] = f"Stage 4/5: Cluster Permutation Test ({dname} {p_i+1}/{P})"
                progress["stage_pct"] = round(done / total * 100, 1)
                progress["overall_pct"] = round(80.0 + (done / total) * 15.0, 1)
                write_progress(progress)

        nw = np.array(null_rw_within)
        nf = np.array(null_gain_full)
        out[dname] = {
            "P_permutations": P,
            "obs_within_r_LMS6": round(obs_rw, 4),
            "null_within_r_mean": round(float(nw.mean()), 4),
            "null_within_r_p95": round(float(np.percentile(nw, 95)), 4),
            "exact_p_within_r": round(float((np.sum(nw >= obs_rw) + 1) / (P + 1)), 5),
            "obs_RMSE_reduction_LMS6_vs_M0": round(obs_gain, 4),
            "null_RMSE_reduction_mean": round(float(nf.mean()), 4),
            "null_RMSE_reduction_p95": round(float(np.percentile(nf, 95)), 4),
            "exact_p_RMSE_reduction": round(float((np.sum(nf >= obs_gain) + 1) / (P + 1)), 5),
        }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    results["stage4_permutation_tests"] = out
    save_results(results)
    print(f"[Stage 4 DONE in {out['elapsed_sec']}s] Permutation Tests (P={P}) saved.", flush=True)


def stage5_logo_cv(df_first, progress, results):
    t0 = time.time()
    out = {}
    for code in ["INT1319", "MUL13151"]:
        d = df_first[df_first.course_code == code].reset_index(drop=True)
        y = d["quiz_score"].values.astype(float)
        g = d["student_id"].values
        qids = sorted(d["quiz_id"].unique())
        Xa = d[LMS6].values.astype(float)

        p_logo_lms = np.zeros(len(y))
        p_logo_gbrt = np.zeros(len(y))
        p_logo_mean = np.zeros(len(y))
        per_quiz = []
        for q in qids:
            tr, te = (d["quiz_id"] != q).values, (d["quiz_id"] == q).values
            mu, sd = Xa[tr].mean(0), safe_std(Xa[tr])
            Xs = (Xa - mu) / sd
            p_logo_mean[te] = y[tr].mean()
            p_logo_lms[te] = LinearRegression().fit(Xs[tr], y[tr]).predict(Xs[te])
            p_logo_gbrt[te] = SimpleGBRT(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=SEED).fit(Xa[tr], y[tr]).predict(Xa[te])
            per_quiz.append({
                "held_out_quiz": q,
                "n_test": int(te.sum()),
                "RMSE_mean_baseline": round(float(np.sqrt(np.mean((y[te] - p_logo_mean[te]) ** 2))), 4),
                "RMSE_LMS6_linear": round(float(np.sqrt(np.mean((y[te] - p_logo_lms[te]) ** 2))), 4),
                "RMSE_LMS6_GBRT": round(float(np.sqrt(np.mean((y[te] - p_logo_gbrt[te]) ** 2))), 4),
                "r_LMS6_linear": round(float(np.corrcoef(y[te], p_logo_lms[te])[0, 1]), 4),
            })

        s_folds = np.zeros(len(y), dtype=int)
        for k, (_, te) in enumerate(GroupKFold(5).split(d, y, g)):
            s_folds[te] = k + 1
        p_dbl_lms = np.zeros(len(y))
        p_dbl_gbrt = np.zeros(len(y))
        p_dbl_mean = np.zeros(len(y))
        for q in qids:
            for k in range(1, 6):
                te = (d["quiz_id"].values == q) & (s_folds == k)
                tr = (d["quiz_id"].values != q) & (s_folds != k)
                mu, sd = Xa[tr].mean(0), safe_std(Xa[tr])
                Xs = (Xa - mu) / sd
                p_dbl_mean[te] = y[tr].mean()
                p_dbl_lms[te] = LinearRegression().fit(Xs[tr], y[tr]).predict(Xs[te])
                p_dbl_gbrt[te] = SimpleGBRT(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=SEED + k).fit(Xa[tr], y[tr]).predict(Xa[te])

        def quick_m(pv):
            rmse, mae, r2, rb, rw = calc_metrics(y, pv, g)
            r = float(np.corrcoef(y, pv)[0, 1]) if np.std(pv) > 1e-12 else 0.0
            return {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4), "r": round(r, 4), "r_within": round(rw, 4)}

        out[code] = {
            "n_quizzes": len(qids),
            "logo_unseen_quiz": {
                "Mean_Baseline": quick_m(p_logo_mean),
                "LMS6_Linear": quick_m(p_logo_lms),
                "LMS6_GBRT": quick_m(p_logo_gbrt),
            },
            "double_out_unseen_student_and_quiz": {
                "Mean_Baseline": quick_m(p_dbl_mean),
                "LMS6_Linear": quick_m(p_dbl_lms),
                "LMS6_GBRT": quick_m(p_dbl_gbrt),
            },
            "per_held_out_quiz": per_quiz,
        }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    results["stage5_logo_and_double_out"] = out
    save_results(results)
    progress["current_stage"] = "Completed all 5 Deep Verification stages!"
    progress["stage_pct"] = 100.0
    progress["overall_pct"] = 100.0
    progress["status"] = "COMPLETED"
    write_progress(progress)
    print(f"[Stage 5 DONE in {out['elapsed_sec']}s] LOGO-CV & Double-Out saved.", flush=True)


def main():
    t_all = time.time()
    df_first = pd.read_csv(os.path.join(PROC_DIR, "moodle_first_attempts.csv"))
    progress = {
        "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "current_stage": "Initializing Tier B Deep Verification Suite...",
        "stage_pct": 0.0,
        "overall_pct": 0.0,
    }
    write_progress(progress)
    results = {
        "data_provenance": "100% REAL MOODLE DATA (INT1319 + MUL13151); ZERO simulated data.",
        "started_utc": progress["started_utc"],
    }
    save_results(results)

    stage1_repeated_cv(df_first, progress, results, R=100)
    stage2_nested_cv(df_first, progress, results, R=20)
    stage3_full_refit_bootstrap(df_first, progress, results, B=1000)
    stage4_permutation_tests(df_first, progress, results, P=1000)
    stage5_logo_cv(df_first, progress, results)

    results["total_elapsed_sec"] = round(time.time() - t_all, 1)
    save_results(results)
    print(f"=== ALL 5 DEEP VERIFICATION STAGES COMPLETED in {results['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
