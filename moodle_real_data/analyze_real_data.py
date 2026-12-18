"""Summarize the cleaned attempts and evaluate models with disjoint students."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SEED = 20261218
SCORE = "quiz_score_0_10"
HISTORY = "prior_first_graded_quiz_mean_score_0_10"
ACTIVITY_SECONDS = "active_gap_capped_seconds"
RESOURCE_FEATURES = [
    "pre_video_page_view_count",
    "pre_slide_page_view_count",
    "pre_other_page_view_count",
    "pre_forum_view_count",
    "pre_resource_active_day_count",
]
QUIZ_FEATURES = [
    ACTIVITY_SECONDS,
    "page_view_count",
    "page_revisit_count",
    "answer_update_event_count",
    "quiz_event_rate_per_min",
    "idle_gap_seconds_30_to_1800s",
]
SIGNATURE_FEATURES = [
    "active_gap_share_ge_30s",
    "median_event_gap_seconds",
    "event_gap_burstiness",
    "first_answer_update_relative_time",
    "answer_updates_first_half_share",
    "answer_updates_final_fifth_share",
    "sequential_page_transition_share",
    "backward_page_transition_share",
    "nonadjacent_page_transition_share",
    "page_view_after_summary",
    "answer_updates_per_unique_page",
]
HISTORY_SPECS = {
    "quiz_and_prior": [HISTORY],
    "quiz_prior_and_pre_quiz_resource_views": [HISTORY, *RESOURCE_FEATURES],
    "quiz_prior_and_full_session": [HISTORY, *QUIZ_FEATURES],
}
FULL_COHORT_SPECS = {
    "quiz_only": [],
    "quiz_and_pre_quiz_resource_views": RESOURCE_FEATURES,
    "quiz_and_active_time": [ACTIVITY_SECONDS],
    "quiz_and_full_session": QUIZ_FEATURES,
    "quiz_full_session_and_signatures": [*QUIZ_FEATURES, *SIGNATURE_FEATURES],
}


def scores(y, pred):
    errors = y - pred
    variance = np.square(y - y.mean()).sum()
    return {
        "rmse": round(float(np.sqrt(np.mean(np.square(errors)))), 4),
        "mae": round(float(np.mean(np.abs(errors))), 4),
        "r2": round(float(1 - np.square(errors).sum() / variance), 4) if variance else None,
    }


def numerical_features(frame, columns):
    x = frame[columns].to_numpy(dtype=float, copy=True)
    for index, column in enumerate(columns):
        if column not in {HISTORY, "event_gap_burstiness"}:
            x[:, index] = np.log1p(x[:, index])
    return x


def fit_predict(y, numeric, quiz_codes, train, test):
    train_quizzes, test_quizzes = quiz_codes[train], quiz_codes[test]
    means = pd.Series(y[train]).groupby(train_quizzes).mean()
    baseline = means.reindex(test_quizzes).fillna(y[train].mean()).to_numpy()
    if not numeric.shape[1]:
        return baseline

    # Remove the training quiz means before ridge to keep quiz intercepts unpenalized.
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True).fit(numeric[train])
    completed = imputer.transform(numeric)
    scaler = StandardScaler().fit(completed[train])
    features = scaler.transform(completed)
    quiz_features = pd.DataFrame(features[train]).groupby(train_quizzes).mean()
    train_centered = features[train] - quiz_features.reindex(train_quizzes).to_numpy()
    test_means = quiz_features.reindex(test_quizzes).fillna(0).to_numpy()
    train_scores = y[train] - means.reindex(train_quizzes).to_numpy()
    model = Ridge(alpha=5.0, fit_intercept=False).fit(train_centered, train_scores)
    return np.clip(baseline + model.predict(features[test] - test_means), 0, 10)


def student_split(frame):
    groups = frame["student_id"].to_numpy()
    splits = list(GroupKFold(5).split(frame, groups=groups))
    if any(set(groups[train]) & set(groups[test]) for train, test in splits):
        raise ValueError("A student appears on both sides of a fold")
    return splits


def matched_cv(frame, specs):
    y = frame[SCORE].to_numpy()
    quiz_codes = frame["quiz_id"].to_numpy()
    splits = student_split(frame)
    predictions = {}
    for label, columns in specs.items():
        estimate = np.full(len(y), np.nan)
        x = numerical_features(frame, columns)
        for train, test in splits:
            estimate[test] = fit_predict(y, x, quiz_codes, train, test)
        if np.isnan(estimate).any():
            raise ValueError(f"Missing out-of-fold prediction for {label}")
        predictions[label] = estimate
    performance = {label: scores(y, pred) for label, pred in predictions.items()}
    return performance, predictions


def paired_student_bootstrap(frame, baseline, alternative, repetitions=1000):
    rng = np.random.default_rng(SEED)
    y = frame[SCORE].to_numpy()
    squared = pd.DataFrame({
        "student_id": frame["student_id"].to_numpy(),
        "base": np.square(y - baseline),
        "alternative": np.square(y - alternative),
    })
    clusters = squared.groupby("student_id").agg(base=("base", "sum"), alt=("alternative", "sum"), n=("base", "size"))
    base, alt, n = clusters.to_numpy().T
    picked = rng.integers(len(n), size=(repetitions, len(n)))
    size = n[picked].sum(axis=1)
    delta = np.sqrt(base[picked].sum(axis=1) / size) - np.sqrt(alt[picked].sum(axis=1) / size)
    return {
        "rmse_reduction": round(float(np.sqrt(base.sum() / n.sum()) - np.sqrt(alt.sum() / n.sum())), 4),
        "fixed_oof_student_bootstrap_percentile_ci": np.quantile(delta, [0.025, 0.975]).round(4).tolist(),
    }


def unseen_student_and_quiz(frame):
    y = frame[SCORE].to_numpy()
    quiz = frame["quiz_id"].to_numpy()
    x = numerical_features(frame, QUIZ_FEATURES)
    no_quiz = np.zeros(len(y), dtype=int)
    pred = np.full(len(y), np.nan)
    baseline = np.full(len(y), np.nan)
    for train, test in student_split(frame):
        for held_quiz in np.unique(quiz[test]):
            new_quiz_train = train[quiz[train] != held_quiz]
            new_quiz_test = test[quiz[test] == held_quiz]
            pred[new_quiz_test] = fit_predict(y, x, no_quiz, new_quiz_train, new_quiz_test)
            baseline[new_quiz_test] = y[new_quiz_train].mean()
    if np.isnan(pred).any():
        raise ValueError("Missing evaluation for an unseen student and quiz")
    return {"training_mean": scores(y, baseline), "full_session": scores(y, pred)}


def cross_course_transfer(frame):
    y = frame[SCORE].to_numpy()
    x = numerical_features(frame, QUIZ_FEATURES)
    no_quiz = np.zeros(len(y), dtype=int)
    courses = sorted(frame["course_code"].unique())
    by_course = {course: frame["course_code"].eq(course) for course in courses}
    results = {}
    for source in courses:
        train_students = set(frame.loc[by_course[source], "student_id"])
        train = np.flatnonzero(by_course[source])
        for target in courses:
            if source == target:
                continue
            test = np.flatnonzero(by_course[target] & ~frame["student_id"].isin(train_students))
            pred = fit_predict(y, x, no_quiz, train, test)
            results[f"{source}_to_{target}"] = {
                "test_attempt_count": len(test),
                "training_mean": scores(y[test], np.full(len(test), y[train].mean())),
                "full_session": scores(y[test], pred),
            }
    return results


def describe(frame):
    per_student = frame.groupby("student_id").size()
    return {
        "attempts": len(frame),
        "students": len(per_student),
        "quizzes": frame["quiz_id"].nunique(),
        "mean_score": round(float(frame[SCORE].mean()), 4),
        "sd_score": round(float(frame[SCORE].std()), 4),
        "median_score": round(float(frame[SCORE].median()), 4),
        "ceiling_count": int(frame[SCORE].eq(10).sum()),
        "ceiling_proportion": round(float(frame[SCORE].eq(10).mean()), 4),
        "zero_score_count": int(frame[SCORE].eq(0).sum()),
        "active_seconds_median": round(float(frame[ACTIVITY_SECONDS].median()), 1),
        "active_under_60s_count": int(frame[ACTIVITY_SECONDS].lt(60).sum()),
        "wall_over_one_hour_count": int(frame["wall_seconds"].gt(3600).sum()),
        "prior_first_graded_quiz_count_available": int(frame[HISTORY].notna().sum()),
        "single_attempt_students": int(per_student.eq(1).sum()),
    }


def analyze_group(first):
    history = first.dropna(subset=[HISTORY])
    performance, pred = matched_cv(first, FULL_COHORT_SPECS)
    prior_performance, prior_pred = matched_cv(history, HISTORY_SPECS)
    return {
        "descriptive": describe(first),
        "group_cv": performance,
        "paired_differences": {
            "full_session_vs_quiz_only": paired_student_bootstrap(first, pred["quiz_only"], pred["quiz_and_full_session"]),
            "full_session_vs_active_time": paired_student_bootstrap(first, pred["quiz_and_active_time"], pred["quiz_and_full_session"]),
            "signatures_vs_full_session": paired_student_bootstrap(
                first, pred["quiz_and_full_session"], pred["quiz_full_session_and_signatures"],
            ),
        },
        "history_subset_attempts": len(history),
        "history_subset_group_cv": prior_performance,
        "history_full_session_vs_prior": paired_student_bootstrap(
            history, prior_pred["quiz_and_prior"], prior_pred["quiz_prior_and_full_session"],
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    all_attempts = pd.read_csv(args.data / "real_quiz_attempts.csv", encoding="utf-8-sig")
    all_first = all_attempts.loc[all_attempts["is_first_graded_attempt"].eq(1)]
    first = all_first.loc[all_first["submission_type"].eq("student")]
    by_course = {course: part for course, part in first.groupby("course_code")}
    result = {
        "primary_population": "student_submitted_first_graded_attempts_only",
        "all_retained_descriptive": describe(all_attempts),
        "all_first_graded_descriptive": describe(all_first),
        "first_graded_excluded_from_primary_model_due_to_submission_type": len(all_first) - len(first),
        "combined": analyze_group(first),
        "courses": {
            course: {**analyze_group(part), "unseen_student_and_quiz": unseen_student_and_quiz(part)}
            for course, part in by_course.items()
        },
        "cross_course_unseen_students": cross_course_transfer(first),
        "sensitivity_no_short_or_long_first_attempts": {
            scope: {
                "attempts": len(in_range),
                "group_cv": matched_cv(in_range, FULL_COHORT_SPECS)[0],
            }
            for scope, part in {"combined": first, **by_course}.items()
            for in_range in [part.loc[part[ACTIVITY_SECONDS].ge(60) & part["wall_seconds"].le(3600)]]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"combined": result["combined"], "courses": result["courses"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
