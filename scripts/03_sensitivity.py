"""Sensitivity analyses (S1-S5) for the Moodle quiz models."""
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

from config import OUT_SENS as OUT_DIR, PROC_DIR, ensure_dirs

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
RQ1_CORE = ["n_clicks_session", "n_questions_revisited", "click_rate_per_min", "total_idle_seconds"]


class SimpleGBRT:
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
            t = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf, random_state=self.random_state + m)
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


def eval_subset(df, log_transform=False, extra_control=None):
    d = df.copy().reset_index(drop=True)
    if log_transform:
        for c in LMS6:
            d[c] = np.log1p(np.maximum(d[c].values.astype(float), 0.0))

    y = d["quiz_score"].values.astype(float)
    g = d["student_id"].values
    qd = pd.get_dummies(d["quiz_id"], drop_first=True).astype(float).values
    if extra_control is not None:
        ec = d[[extra_control]].values.astype(float)
        base_fe = np.hstack([qd, ec])
    else:
        base_fe = qd

    folds = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(5).split(d, y, g)):
        folds[te] = k + 1

    oof = {}
    for name, mode in [("M0_QuizOnly", "m0"), ("M_IComposite", "icomp"), ("M1_SessionLMS6", "lms6"), ("M4_GBRT", "gbrt")]:
        p = np.zeros(len(y))
        for k in range(1, 6):
            tr, te = folds != k, folds == k
            if mode == "m0":
                X = base_fe
                p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
            elif mode == "icomp":
                sc = []
                for c in LMS6:
                    vals = d[c].values.astype(float)
                    lo, hi = vals[tr].min(), vals[tr].max()
                    sc.append(np.clip((vals - lo) / (hi - lo if hi > lo else 1.0), 0.0, 1.5))
                sC, sV, sR, sCd, sPh, sSg = sc
                I_val = 0.5 * (1.0 - (sC + sV + sR + sCd) / 4.0) + 0.5 * (sPh + sSg) / 2.0
                Iz = (I_val - I_val[tr].mean()) / (I_val[tr].std() or 1.0)
                X = np.hstack([Iz[:, None], base_fe])
                p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
            elif mode == "lms6":
                Xa = d[LMS6].values.astype(float)
                X = np.hstack([(Xa - Xa[tr].mean(0)) / safe_std(Xa[tr]), base_fe])
                p[te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
            elif mode == "gbrt":
                X = np.hstack([d[LMS6].values.astype(float), base_fe])
                p[te] = SimpleGBRT(random_state=SEED).fit(X[tr], y[tr]).predict(X[te])
        oof[name] = p

    rng = np.random.default_rng(SEED)
    ids = np.unique(g)
    gidx = {s: np.where(g == s)[0] for s in ids}
    boots = [np.concatenate([gidx[s] for s in rng.choice(ids, len(ids))]) for _ in range(500)]

    m_out = {}
    for name, p in oof.items():
        e = y - p
        rmse = float(np.sqrt(np.mean(e ** 2)))
        r2 = float(1.0 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
        tmp = pd.DataFrame({"g": g, "y": y, "p": p})
        yc = tmp["y"] - tmp.groupby("g")["y"].transform("mean")
        pc = tmp["p"] - tmp.groupby("g")["p"].transform("mean")
        rw = float(np.corrcoef(yc, pc)[0, 1]) if (pc.std() > 1e-12 and yc.std() > 1e-12) else 0.0
        m_out[name] = {"RMSE": round(rmse, 4), "R2": round(r2, 4), "r_within": round(rw, 4)}

    d_lms_m0 = [float(np.sqrt(np.mean((y[i] - oof["M1_SessionLMS6"][i]) ** 2)) - np.sqrt(np.mean((y[i] - oof["M0_QuizOnly"][i]) ** 2))) for i in boots]
    d_ic_lms = [float(np.sqrt(np.mean((y[i] - oof["M_IComposite"][i]) ** 2)) - np.sqrt(np.mean((y[i] - oof["M1_SessionLMS6"][i]) ** 2))) for i in boots]

    dm = d.copy()
    for v in RQ1_CORE:
        m = dm.groupby("student_id")[v].transform("mean")
        bsd = dm.groupby("student_id")[v].mean().std()
        w = dm[v] - m
        wsd = w.std()
        dm[v + "_b"] = (m - m.mean()) / (bsd if bsd > 1e-12 else 1.0)
        dm[v + "_w"] = w / (wsd if wsd > 1e-12 else 1.0)
    f = "quiz_score ~ " + " + ".join([v + "_b" for v in RQ1_CORE] + [v + "_w" for v in RQ1_CORE]) + " + C(quiz_id)"
    if extra_control is not None:
        f += f" + {extra_control}"
    mm = smf.mixedlm(f, dm, groups=dm["student_id"]).fit(reml=True)
    m0 = smf.mixedlm("quiz_score ~ 1", dm, groups=dm["student_id"]).fit(reml=True)
    icc = float(m0.cov_re.iloc[0, 0] / (m0.cov_re.iloc[0, 0] + m0.scale))

    slopes = {}
    for v in RQ1_CORE:
        slopes[v] = {
            "b_between": round(float(mm.params[v + "_b"]), 3),
            "p_between": round(float(mm.pvalues[v + "_b"]), 4),
            "b_within": round(float(mm.params[v + "_w"]), 3),
            "p_within": round(float(mm.pvalues[v + "_w"]), 4),
        }
    if extra_control is not None:
        slopes[extra_control] = {
            "b": round(float(mm.params[extra_control]), 3),
            "p": round(float(mm.pvalues[extra_control]), 4),
        }

    return {
        "n_sessions": int(len(d)),
        "n_students": int(d["student_id"].nunique()),
        "score_mean": round(float(y.mean()), 3),
        "score_sd": round(float(y.std()), 3),
        "icc_score": round(icc, 4),
        "models": m_out,
        "dRMSE_LMS6_minus_M0": [round(m_out["M1_SessionLMS6"]["RMSE"] - m_out["M0_QuizOnly"]["RMSE"], 4), round(float(np.percentile(d_lms_m0, 2.5)), 4), round(float(np.percentile(d_lms_m0, 97.5)), 4)],
        "dRMSE_IComp_minus_LMS6": [round(m_out["M_IComposite"]["RMSE"] - m_out["M1_SessionLMS6"]["RMSE"], 4), round(float(np.percentile(d_ic_lms, 2.5)), 4), round(float(np.percentile(d_ic_lms, 97.5)), 4)],
        "rq1_core_slopes": slopes,
    }


def main():
    first = pd.read_csv(os.path.join(PROC_DIR, "moodle_first_attempts.csv"))
    all_df = pd.read_csv(os.path.join(PROC_DIR, "moodle_all_attempts.csv"))
    all_df = all_df[(all_df["consented"] == 1) & (all_df["log_matched"] == 1)].reset_index(drop=True)
    all_df["is_retake"] = (all_df["attempt_number"] > 1).astype(int)

    qcounts = first.groupby(["course_code", "student_id"])["quiz_id"].nunique().reset_index(name="nq")
    comp_int = set(qcounts[(qcounts.course_code == "INT1319") & (qcounts.nq == 8)]["student_id"])
    comp_mul = set(qcounts[(qcounts.course_code == "MUL13151") & (qcounts.nq == 6)]["student_id"])
    completers = first[
        ((first.course_code == "INT1319") & (first.student_id.isin(comp_int))) |
        ((first.course_code == "MUL13151") & (first.student_id.isin(comp_mul)))
    ].copy()

    n_fast_all = int((first["active_duration_sec"] < 60).sum())
    n_fast_int = int(((first["course_code"] == "INT1319") & (first["active_duration_sec"] < 60)).sum())
    n_fast_mul = int(((first["course_code"] == "MUL13151") & (first["active_duration_sec"] < 60)).sum())
    fast_mean_score = round(float(first[first["active_duration_sec"] < 60]["quiz_score"].mean()), 3) if n_fast_all else None
    nonfast_mean_score = round(float(first[first["active_duration_sec"] >= 60]["quiz_score"].mean()), 3)

    checks = []

    def add_check(cid, title, what, reason, df_sub, scope="Combined", log_tr=False, extra_ctrl=None):
        res = eval_subset(df_sub, log_transform=log_tr, extra_control=extra_ctrl)
        checks.append({
            "id": cid,
            "scope": scope,
            "title": title,
            "what": what,
            "reason": reason,
            "result": res,
        })
        return res

    b_comb = add_check(
        "REF_Combined",
        "Mẫu chính chuẩn (Gộp 2 môn, lần đầu)",
        "Toàn bộ phiên làm bài lần đầu có điểm & khớp log trên INT1319 + MUL13151.",
        "Mốc chuẩn đối chiếu cho tất cả các kiểm tra độ nhạy.",
        first, scope="Combined"
    )
    b_int = add_check(
        "REF_INT1319",
        "Mẫu chính INT1319 (Hệ điều hành, lần đầu)",
        "Toàn bộ phiên làm bài lần đầu trên 8 quiz của INT1319.",
        "Môn có cấu trúc 8 quiz tương đồng trực tiếp với thiết kế bản thảo v8 (ICC cao).",
        first[first.course_code == "INT1319"], scope="INT1319"
    )

    s1_comb = add_check(
        "S1_NoFast60_Combined",
        "S1a. Loại phiên nộp vội (< 60 giây) — Gộp 2 môn",
        f"Loại {n_fast_all} phiên có active_duration_sec < 60s (INT1319: {n_fast_int}, MUL13151: {n_fast_mul}; điểm TB nhóm <60s = {fast_mean_score} vs ≥60s = {nonfast_mean_score}).",
        "Kiểm tra xem hiệu năng dự báo mạnh và hệ số âm của click_rate_per_min có phải chỉ do nhóm sinh viên bấm nộp ngay/đoán mò trong dưới 1 phút hay không.",
        first[first["active_duration_sec"] >= 60], scope="Combined"
    )
    s1_int = add_check(
        "S1_NoFast60_INT1319",
        "S1b. Loại phiên nộp vội (< 60 giây) — Riêng INT1319",
        f"Loại {n_fast_int} phiên < 60s trên INT1319 rồi chạy lại MixedLM và 5-fold GroupKFold CV.",
        "Đánh giá độ bền của tín hiệu LMS trên môn kỹ thuật cốt lõi khi đã loại bỏ hoàn toàn các lượt nộp chớp nhoáng.",
        first[(first.course_code == "INT1319") & (first["active_duration_sec"] >= 60)], scope="INT1319"
    )

    s2_comb = add_check(
        "S2_Completers_Combined",
        "S2a. Chỉ nhóm hoàn thành đủ bộ quiz — Gộp 2 môn",
        f"Chỉ giữ {len(comp_int)} SV hoàn thành đủ 8/8 quiz ở INT1319 (528 phiên) và {len(comp_mul)} SV hoàn thành đủ 6/6 quiz ở MUL13151 (696 phiên).",
        "Kiểm tra xem mẫu không cân đối (SV bỏ dở giữa khóa ở INT1319) có làm méo ICC, hệ số MixedLM hay RMSE ngoài mẫu không.",
        completers, scope="Combined"
    )
    s2_int = add_check(
        "S2_Completers_INT1319",
        "S2b. Chỉ nhóm hoàn thành đủ 8/8 quiz — Riêng INT1319",
        f"Chỉ giữ đúng {len(comp_int)} SV hoàn thành trọn 8 quiz trên INT1319 (528 phiên cân đối hoàn toàn).",
        "Đối xứng trực tiếp với tiêu chí 'đủ 8 phiên/SV' trong bản thảo v8, tách khỏi ảnh hưởng của sinh viên bỏ thi giữa chừng.",
        completers[completers.course_code == "INT1319"], scope="INT1319"
    )

    n_long = int((first["wall_duration_sec"] > 3600).sum())
    s3_comb = add_check(
        "S3_NoLongTab_Combined",
        "S3. Loại phiên mở tab > 60 phút (ngắt quãng nhiều giờ/ngày)",
        f"Loại {n_long} phiên có thời gian đồng hồ wall_duration_sec > 3600s (SV mở đề rồi để tab qua nhiều giờ/ngày mới nộp).",
        "Đảm bảo các phiên làm bài bị ngắt quãng dài ngoài hệ thống không làm sai lệch chỉ số thời gian/idle hoặc hiệu năng dự báo.",
        first[first["wall_duration_sec"] <= 3600], scope="Combined"
    )

    s4_comb = add_check(
        "S4_Log1p_Combined",
        "S4. Biến đổi log(1+x) cho 6 biến LMS lệch phải",
        "Áp dụng biến đổi log1p lên cả 6 đặc trưng LMS trước khi chuẩn hóa trên train fold và chạy lại MixedLM + 5-fold CV.",
        "Các biến đếm/thời gian trên log LMS lệch phải mạnh; kiểm tra xem dấu tác động và khoảng cách giữa M1_SessionLMS6 và I_composite có bị chi phối bởi vài ngoại lai lớn không.",
        first, scope="Combined", log_tr=True
    )

    s5_all = add_check(
        "S5_AllAttempts_RetakeCtrl",
        "S5. Toàn bộ 1.974 lượt làm bài (kèm kiểm soát is_retake)",
        f"Giữ cả {int((all_df['is_retake']==1).sum())} lượt thi lại (tổng 1.974 lượt) và thêm biến giả is_retake vào mô hình.",
        "Tránh cáo buộc chọn lọc mẫu (cherry-picking) khi mẫu chính chỉ dùng lần thi đầu; đồng thời định lượng mức tăng điểm khi thi lại.",
        all_df, scope="AllAttempts", extra_ctrl="is_retake"
    )

    report = {
        "source": "Moodle exports (INT1319 & MUL13151)",
        "rapid_submission_audit": {
            "n_fast_lt_60s_combined": n_fast_all,
            "n_fast_lt_60s_INT1319": n_fast_int,
            "n_fast_lt_60s_MUL13151": n_fast_mul,
            "mean_score_lt_60s": fast_mean_score,
            "mean_score_ge_60s": nonfast_mean_score,
        },
        "completers_audit": {
            "INT1319_8of8_students": len(comp_int),
            "MUL13151_6of6_students": len(comp_mul),
            "total_completer_sessions": int(len(completers)),
        },
        "checks": checks,
    }

    with open(os.path.join(OUT_DIR, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("Sensitivity checks complete.")
    print(f"Rapid (<60s): total={n_fast_all} (INT1319={n_fast_int}, MUL13151={n_fast_mul}), mean score={fast_mean_score} vs >=60s mean={nonfast_mean_score}")
    print(f"Completers: INT1319 8/8={len(comp_int)} stu, MUL13151 6/6={len(comp_mul)} stu\n")
    rows = []
    for c in checks:
        r = c["result"]
        rows.append({
            "ID": c["id"],
            "N": r["n_sessions"],
            "Stu": r["n_students"],
            "ICC": r["icc_score"],
            "M0_R2": r["models"]["M0_QuizOnly"]["R2"],
            "IComp_R2": r["models"]["M_IComposite"]["R2"],
            "LMS6_R2": r["models"]["M1_SessionLMS6"]["R2"],
            "GBRT_R2": r["models"]["M4_GBRT"]["R2"],
            "LMS6_RMSE": r["models"]["M1_SessionLMS6"]["RMSE"],
            "dIC_LMS": r["dRMSE_IComp_minus_LMS6"][0],
            "b_clk_w": r["rq1_core_slopes"]["n_clicks_session"]["b_within"],
            "b_rev_w": r["rq1_core_slopes"]["n_questions_revisited"]["b_within"],
            "b_rate_w": r["rq1_core_slopes"]["click_rate_per_min"]["b_within"],
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nRetake slope in S5:", s5_all["rq1_core_slopes"]["is_retake"])


if __name__ == "__main__":
    main()
