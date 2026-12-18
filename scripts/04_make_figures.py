"""Generate 300-dpi figures from results/main/summary.json."""
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_ptit_real"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUT_FIGS as FIG_DIR, OUT_MAIN as RES_DIR, PROC_DIR, ensure_dirs

ensure_dirs()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#0f172a",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE, ORANGE, TEAL, SLATE, GRID = "#2563eb", "#ea580c", "#0d9488", "#334155", "#e2e8f0"


def main():
    R = json.load(open(os.path.join(RES_DIR, "summary.json"), encoding="utf-8"))
    df = pd.read_csv(os.path.join(PROC_DIR, "moodle_first_attempts.csv"))

    labels = {
        "n_clicks_session": "Session clicks",
        "n_questions_revisited": "Questions revisited",
        "click_rate_per_min": "Click rate (/min)",
        "total_idle_seconds": "Idle seconds",
        "pre_video_views": "Pre-quiz video views",
        "pre_slide_views": "Pre-quiz slide views",
        "pre_active_days": "Pre-quiz active days",
    }
    order = list(labels.keys())[::-1]
    ypos = {v: i for i, v in enumerate(order)}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, key, title in [
        (axes[0], "combined", "Combined (INT1319 + MUL13151, N = 1,482)"),
        (axes[1], "INT1319", "INT1319 Operating Systems (N = 727)"),
    ]:
        cdf = pd.DataFrame(R["rq1"][key]["coefficients"])
        for lvl, col, mk, off, name in [
            ("between", ORANGE, "s", 0.16, "Between students (student mean)"),
            ("within", BLUE, "o", -0.16, "Within student (session deviation)"),
        ]:
            sub = cdf[cdf["level"] == lvl]
            yy = [ypos[v] + off for v in sub["var"]]
            ax.hlines(yy, sub["lo"], sub["hi"], color=col, lw=2.0)
            ax.plot(sub["b"], yy, mk, color=col, ms=6.5, mec="white", mew=1.2, label=name)
        ax.axvline(0, color="#94a3b8", lw=1, ls="--")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Quiz points (0–10) per 1 SD predictor, 95% CI")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([labels[v] for v in order], color="#0f172a")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Between- and Within-Student Mixed-Model Associations with Quiz Score", fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "fig1_mixed_effects.png"), dpi=300)
    plt.close(fig)

    mnames = {
        "M0_QuizOnly": "M0: Quiz identity only",
        "M2_PreQuiz6": "M2: Pre-quiz logs (6)",
        "M_IComposite": "Fixed composite I (Eq. 5)",
        "M1_SessionLMS6": "M1: Session LMS (6 raw)",
        "M3_FullLMS_Linear": "M3: Full LMS (linear)",
        "M4_FullLMS_HGB": "M4: Full LMS (GBRT)",
    }
    morder = ["M0_QuizOnly", "M2_PreQuiz6", "M_IComposite", "M1_SessionLMS6", "M3_FullLMS_Linear", "M4_FullLMS_HGB"][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, key, title in [
        (axes[0], "combined", "Combined (N = 1,482, 248 students)"),
        (axes[1], "INT1319", "INT1319 Only (N = 727, 123 students)"),
    ]:
        md = {m["model"]: m for m in R["rq2"][key]["models"]}
        for i, mk in enumerate(morder):
            row = md[mk]
            col = ORANGE if mk == "M_IComposite" else (TEAL if mk == "M4_FullLMS_HGB" else BLUE)
            ax.hlines(i, row["RMSE_lo"], row["RMSE_hi"], color=col, lw=2.2)
            ax.plot(row["RMSE"], i, "o", color=col, ms=7, mec="white", mew=1.3)
            ax.text(row["RMSE_hi"] + 0.04, i, f"{row['RMSE']:.2f} (R²={row['R2']:.2f})", va="center", fontsize=8, color="#0f172a")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Out-of-sample RMSE (0–10 quiz scale), 95% CI")
        ax.set_xlim(1.5, 4.15)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(morder)))
    axes[0].set_yticklabels([mnames[m] for m in morder], color="#0f172a")
    fig.suptitle("Out-of-Sample Prediction Error under Student-Grouped 5-Fold Cross-Validation", fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG_DIR, "fig2_oos_rmse.png"), dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    ax = axes[0]
    sh = R["rq3_shapley"]["combined"]["channels"]
    ch_order = ["Session Activity", "Revisit & Idle", "Study Regularity", "Pre-Quiz Content"][::-1]
    for i, ch in enumerate(ch_order):
        v = sh[ch]
        ax.hlines(i, v["lo"], v["hi"], color=BLUE, lw=2.2)
        ax.plot(v["share"], i, "o", color=BLUE, ms=7, mec="white", mew=1.3)
        ax.text(v["hi"] + 0.02, i, f"{v['share']*100:.1f}%", va="center", fontsize=8.5, color="#0f172a")
    ax.set_yticks(range(len(ch_order)))
    ax.set_yticklabels(ch_order, color="#0f172a")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Share of explained variance (Group Shapley/LMG), 95% CI")
    ax.set_title(f"(a) Channel Shares (Total R² = {R['rq3_shapley']['combined']['total_R2']:.3f})", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    ax = axes[1]
    pr_models = R["prior_baseline"]["combined"]["models"]
    pr_labels = {
        "B0_PriorScore": "B0: Prior mean score",
        "B1_Prior_Plus_PreQuiz": "B1: B0 + Pre-quiz logs",
        "B2_Prior_Plus_PreQuiz_SessionLMS": "B2: B1 + Session LMS",
    }
    pr_rows = pr_models[::-1]
    for i, row in enumerate(pr_rows):
        col = TEAL if "SessionLMS" in row["model"] else SLATE
        ax.hlines(i, row["RMSE_lo"], row["RMSE_hi"], color=col, lw=2.2)
        ax.plot(row["RMSE"], i, "o", color=col, ms=7, mec="white", mew=1.3)
        ax.text(row["RMSE_hi"] + 0.02, i, f"{row['RMSE']:.2f} (R²={row['R2']:.2f})", va="center", fontsize=8, color="#0f172a")
    ax.set_yticks(range(len(pr_rows)))
    ax.set_yticklabels([pr_labels[r["model"]] for r in pr_rows], color="#0f172a")
    ax.set_xlim(1.65, 2.55)
    ax.set_xlabel("Out-of-sample RMSE (0–10 quiz scale), 95% CI")
    ax.set_title(f"(b) Beyond Prior Performance (n = {R['prior_baseline']['combined']['n_sessions']})", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_shapley_prior.png"), dpi=300)
    plt.close(fig)

    qdf = pd.DataFrame(R["quiz_summary"])
    qdf["short"] = qdf["course_code"] + " · " + qdf["quiz_id"].str.replace(r"^(INT1319|MUL13151)_", "", regex=True)
    qdf = qdf.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = [BLUE if c == "INT1319" else ORANGE for c in qdf["course_code"]]
    y_idx = np.arange(len(qdf))
    ax.barh(y_idx, qdf["score_mean"], xerr=qdf["score_sd"], color=colors, alpha=0.85, ecolor="#475569", capsize=3, height=0.68)
    for i, r in qdf.iterrows():
        ax.text(min(r["score_mean"] + r["score_sd"] + 0.15, 10.6), i, f"M={r['score_mean']:.2f} (n={r['n_sessions']})", va="center", fontsize=7.5, color="#0f172a")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(qdf["short"], fontsize=8, color="#0f172a")
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Quiz score (0–10 scale), Mean ± 1 SD")
    ax.set_title("Quiz Score Distributions Across INT1319 (Blue) and MUL13151 (Orange)", fontsize=10, fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_quiz_scores.png"), dpi=300)
    plt.close(fig)

    print("Generated 4 figures (300 dpi) in:", FIG_DIR)


if __name__ == "__main__":
    main()
