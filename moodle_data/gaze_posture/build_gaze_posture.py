"""Build the Moodle Gaze/Posture synthetic tables while retaining full provenance."""

import argparse
import json
from bisect import bisect_left
from pathlib import Path

import pandas as pd

POSTURE_FIELDS = ["P_P1", "P_P2", "P_P3", "P_P4", "P_P5", "P_P6f", "P_P6b"]
ERGONOMIC_POSTURE_FIELDS = ["P_P1", "P_P2", "P_P3", "P_P4", "P_P5"]
GAZE_FIELDS = {
    "G_away": "gaze_away_share",
    "G_down": "gaze_down_share",
    "G_absent": "face_absent_share",
    "G_total": "gaze_away_or_down_share",
}
POSTURE_NAMES = {name: f"posture_{name[2:].lower()}_share" for name in POSTURE_FIELDS}
DROP_SOURCE_KEYS = ["donor_id", "kinematics_donor_id", "click_donor_id", "has_webcam_gp"]
ROUNDING_TOLERANCE = 0.001
DATASET_NAME = "moodle_gp"
STUDENT_COURSE = ["course_code", "student_id"]
ORDER_FLAGS = {
    "source_course_order_differs": "sessions_with_source_course_order_mismatch",
    "source_course_order_repeated": "sessions_with_repeated_source_course_order",
    "overlaps_previous_session": "sessions_overlapping_a_previous_session",
    "attempt_number_differs_from_start_order": "sessions_with_attempt_number_order_mismatch",
    "first_flag_differs_from_attempt_number": "sessions_with_first_flag_mismatch",
    "finish_before_start": "sessions_with_finish_before_start",
    "source_prior_quiz_count_differs": "sessions_with_source_prior_quiz_count_mismatch",
}


def order_sessions(sessions):
    ordered = sessions.rename(columns={"session_order_in_course": "source_session_order_in_course"}).copy()
    ordered["source_start"] = pd.to_datetime(ordered["started_iso"], format="ISO8601", errors="raise")
    ordered["source_finish"] = pd.to_datetime(ordered["completed_iso"], format="ISO8601", errors="raise")
    if ordered[["source_start", "source_finish"]].isna().any().any():
        raise ValueError("A session is missing its source start or completion time")
    ordered = ordered.sort_values([*STUDENT_COURSE, "source_start", "source_finish", "session_key"])

    groups = ordered.groupby(STUDENT_COURSE, sort=False)
    ordered["session_order_in_course"] = groups.cumcount() + 1
    previous_finish = groups["source_finish"].transform(lambda times: times.cummax().shift())
    attempt_by_start = ordered.groupby([*STUDENT_COURSE, "quiz_id"], sort=False).cumcount() + 1
    count_by_time = {}
    for _, group in groups:
        completed = group.sort_values("source_finish")
        end_times = completed["source_finish"].tolist()
        quiz_codes = completed["quiz_id"].tolist()
        for row in group.itertuples():
            earlier_quizzes = set(quiz_codes[:bisect_left(end_times, row.source_start)])
            earlier_quizzes.discard(row.quiz_id)
            count_by_time[row.Index] = len(earlier_quizzes)
    ordered["earlier_other_quiz_count_by_time"] = pd.Series(count_by_time, dtype=int)

    flags = {
        "source_course_order_differs": ordered["source_session_order_in_course"].ne(ordered["session_order_in_course"]),
        "source_course_order_repeated": ordered.duplicated([*STUDENT_COURSE, "source_session_order_in_course"], keep=False),
        "overlaps_previous_session": ordered["source_start"].lt(previous_finish),
        "attempt_number_differs_from_start_order": ordered["attempt_number"].ne(attempt_by_start),
        "first_flag_differs_from_attempt_number": ordered["is_first_attempt"].ne(ordered["attempt_number"].eq(1)),
        "finish_before_start": ordered["source_finish"].lt(ordered["source_start"]),
        "source_prior_quiz_count_differs": ordered["n_prior_quizzes"].ne(ordered["earlier_other_quiz_count_by_time"]),
    }
    for col, flag in flags.items():
        ordered[col] = flag.astype(int)
    return ordered.drop(columns=["source_start", "source_finish"])


def normalize(students, sessions):
    for frame, key in [(students, "student_id"), (sessions, "session_key")]:
        if (not frame[key].is_unique or frame[key].isna().any()
                or not frame["is_synthetic"].eq(1).all()
                or not frame["data_source"].eq("synthetic_cohort_gp").all()):
            raise ValueError(f"Unexpected provenance or duplicate/missing {key}")
    if not set(sessions["student_id"]).issubset(students["student_id"]):
        raise ValueError("Some synthetic sessions lack a synthetic student")
    if sessions.duplicated(["student_id", "quiz_id", "attempt_number"]).any():
        raise ValueError("Synthetic attempt numbers are not unique within student and quiz")

    student_ids = {item: f"sgp_{index:04d}" for index, item in enumerate(sorted(students["student_id"]), 1)}
    session_ids = {item: f"sgx_{index:06d}" for index, item in enumerate(sorted(sessions["session_key"]), 1)}
    students = students.sort_values(STUDENT_COURSE).copy()
    sessions = order_sessions(sessions)

    if "enrolled_courses" in students.columns:
        allowed_courses = {
            sid: set(str(ec).split(";"))
            for sid, ec in zip(students["student_id"], students["enrolled_courses"])
        }
        valid_course = [
            c in allowed_courses.get(sid, set())
            for sid, c in zip(sessions["student_id"], sessions["course_code"])
        ]
        if not all(valid_course):
            raise ValueError("Synthetic student and session course codes disagree")
    else:
        source_course = students.set_index("student_id")["course_code"]
        if not sessions["student_id"].map(source_course).eq(sessions["course_code"]).all():
            raise ValueError("Synthetic student and session course codes disagree")

    all_parts = sessions[POSTURE_FIELDS]
    ergo_parts = sessions[ERGONOMIC_POSTURE_FIELDS]
    posture_missing = all_parts.isna().any(axis=1) | sessions["P_any"].isna()
    posture_outside = (~posture_missing) & (
        sessions["P_any"].lt(ergo_parts.max(axis=1) - ROUNDING_TOLERANCE)
        | sessions["P_any"].gt(ergo_parts.sum(axis=1) + ROUNDING_TOLERANCE)
        | ~sessions["P_any"].between(0, 1)
        | ~all_parts.apply(lambda col: col.between(0, 1)).all(axis=1)
    )
    gaze_valid = sessions[list(GAZE_FIELDS)].apply(lambda col: col.between(0, 1)).all(axis=1)
    gaze_valid &= sessions["G_total"].sub(sessions["G_away"] + sessions["G_down"]).abs().le(ROUNDING_TOLERANCE)
    frame_eligible = sessions["include_main"].eq(1)

    sessions["student_id"] = sessions["student_id"].map(student_ids)
    sessions["session_key"] = sessions["session_key"].map(session_ids)
    sessions["quiz_id"] = "syn_" + sessions["quiz_id"].str.lower()
    sessions["posture_component_or_any_missing"] = posture_missing.astype(int)
    sessions["posture_any_outside_component_bounds"] = posture_outside.astype(int)
    sessions["posture_any_share"] = sessions["P_any"].where(~(posture_outside | posture_missing))
    sessions["eligible_gaze_analysis"] = (gaze_valid & frame_eligible).astype(int)
    sessions["eligible_posture_any_analysis"] = (frame_eligible & sessions["posture_any_share"].notna()).astype(int)
    page_revisits = sessions["n_page_views"] - sessions["n_unique_pages"]
    sessions["synthetic_page_revisits_from_view_counts"] = page_revisits
    sessions["page_revisit_source_mismatch"] = page_revisits.ne(sessions["n_questions_revisited"]).astype(int)
    latent_names = {col: col.replace("true_", "synthetic_truth_", 1) for col in sessions if col.startswith("true_")}
    drop_ses = [c for c in [*DROP_SOURCE_KEYS, "moodle_attempt_id", "quiz_cmid", "consented", "log_matched", "started_iso", "completed_iso"] if c in sessions.columns]
    sessions = sessions.drop(columns=drop_ses).rename(columns={
        **GAZE_FIELDS, **POSTURE_NAMES, **latent_names,
        "student_id": "synthetic_student_id", "session_key": "synthetic_session_id",
        "course_code": "synthetic_course_code", "quiz_id": "synthetic_quiz_code",
        "quiz_score": "synthetic_quiz_score", "quiz_max_score": "synthetic_quiz_max_score",
        "include_main": "source_frame_quality_eligible", "P_any": "posture_any_share_source",
        "n_questions_revisited": "synthetic_page_revisits_source",
    })

    students["student_id"] = students["student_id"].map(student_ids)
    drop_stu = [c for c in DROP_SOURCE_KEYS if c in students.columns]
    students = students.drop(columns=drop_stu).rename(columns={
        **GAZE_FIELDS, **POSTURE_NAMES,
        "student_id": "synthetic_student_id", "course_code": "synthetic_course_code",
        "active": "has_synthetic_sessions", "P_any": "posture_any_share_source",
    })
    grouped = sessions.groupby("synthetic_student_id")
    actual = students["synthetic_student_id"].map(grouped.size()).fillna(0).astype(int)
    first = students["synthetic_student_id"].map(grouped["is_first_attempt"].sum()).fillna(0).astype(int)
    if (not actual.eq(students["n_sessions"]).all() or not first.eq(students["n_first_attempts"]).all()
            or not actual.gt(0).astype(int).eq(students["has_synthetic_sessions"]).all()):
        raise ValueError("Synthetic student rollups disagree with the session table")
    for col in ("eligible_gaze_analysis", "eligible_posture_any_analysis"):
        students[f"{col}_session_count"] = students["synthetic_student_id"].map(grouped[col].sum()).fillna(0).astype(int)
    eligible_gaze = sessions.loc[sessions["eligible_gaze_analysis"].eq(1)]
    eligible_posture = sessions.loc[sessions["eligible_posture_any_analysis"].eq(1)]
    # Recompute student-level Gaze & Posture means strictly on eligible sessions for 100% rollup consistency
    for g_col in GAZE_FIELDS.values():
        g_mean = eligible_gaze.groupby("synthetic_student_id")[g_col].mean()
        students[g_col] = students["synthetic_student_id"].map(g_mean).round(4)
    for p_col in POSTURE_NAMES.values():
        p_mean = eligible_posture.groupby("synthetic_student_id")[p_col].mean()
        students[p_col] = students["synthetic_student_id"].map(p_mean).round(4)
    mean_posture = eligible_posture.groupby("synthetic_student_id")["posture_any_share"].mean()
    students["posture_any_mean_share_in_eligible_sessions"] = students["synthetic_student_id"].map(mean_posture).round(6)
    students["posture_any_share_source"] = students["synthetic_student_id"].map(mean_posture).round(4)
    for frame in (students, sessions):
        frame["dataset_name"] = DATASET_NAME

    qadj = sessions["synthetic_quiz_score"] - sessions.groupby("synthetic_quiz_code")["synthetic_quiz_score"].transform("mean")
    audit = {
        "dataset_name": DATASET_NAME,
        "students": len(students),
        "students_with_sessions": int(actual.gt(0).sum()),
        "students_without_sessions": int(actual.eq(0).sum()),
        "sessions": len(sessions),
        "first_sessions": int(sessions["is_first_attempt"].sum()),
        "retakes": int(sessions["is_first_attempt"].eq(0).sum()),
        "scenario_rho_values": sorted(sessions["scenario_rho"].unique().tolist()),
        "correlations_with_quiz_adjusted_score": {
            "gaze_away_share": round(float(sessions["gaze_away_share"].corr(qadj)), 4),
            "gaze_down_share": round(float(sessions["gaze_down_share"].corr(qadj)), 4),
            "face_absent_share": round(float(sessions["face_absent_share"].corr(qadj)), 4),
            "gaze_away_or_down_share": round(float(sessions["gaze_away_or_down_share"].corr(qadj)), 4),
            "posture_any_share": round(float(sessions["posture_any_share"].corr(qadj)), 4),
        },
        "sessions_with_invalid_gaze_components": int((~gaze_valid).sum()),
        "sessions_without_prior_score": int(sessions["prior_quiz_mean_score"].isna().sum()),
        "sessions_with_missing_posture_component_or_any": int(posture_missing.sum()),
        "complete_sessions_with_posture_any_outside_component_bounds": int(posture_outside.sum()),
        "sessions_failing_source_frame_quality": int((~frame_eligible).sum()),
        "sessions_with_source_revisit_mismatch": int(sessions["page_revisit_source_mismatch"].sum()),
        "session_sort": ["synthetic_course_code", "synthetic_student_id", "session_order_in_course"],
        "source_order_checks": {
            "session_order_in_course": "Ranks source start times within each student and course; completion time and session key break ties.",
            "source_session_order_in_course": "Original value; repeated values may refer to different attempts of the same quiz.",
            "overlaps_previous_session": "The session started before the latest completion time among earlier-started sessions of the same student and course.",
            "earlier_other_quiz_count_by_time": "Distinct other quizzes with at least one completed attempt strictly before the current source start time.",
        },
        "source_order_validation": {name: int(sessions[col].sum()) for col, name in ORDER_FLAGS.items()},
        "students_with_source_course_order_mismatch": sessions.loc[sessions["source_course_order_differs"].eq(1), "synthetic_student_id"].nunique(),
        "students_with_overlapping_sessions": sessions.loc[sessions["overlaps_previous_session"].eq(1), "synthetic_student_id"].nunique(),
        "eligible_gaze_sessions": int(sessions["eligible_gaze_analysis"].sum()),
        "eligible_posture_any_sessions": int(sessions["eligible_posture_any_analysis"].sum()),
        "first_eligible_gaze_sessions": int(sessions.loc[sessions["is_first_attempt"].eq(1), "eligible_gaze_analysis"].sum()),
        "first_eligible_posture_any_sessions": int(sessions.loc[sessions["is_first_attempt"].eq(1), "eligible_posture_any_analysis"].sum()),
        "posture_any_audit_rounding_tolerance": ROUNDING_TOLERANCE,
    }
    return students, sessions, audit


def measurement_review(students, sessions):
    physiology = [*GAZE_FIELDS.values(), *POSTURE_NAMES.values()]
    student_columns = [
        "synthetic_student_id", "synthetic_course_code", "has_synthetic_sessions", "n_sessions",
        "eligible_gaze_analysis_session_count", "eligible_posture_any_analysis_session_count",
        "archetype_code", "scenario_rho",
        *physiology, "posture_any_mean_share_in_eligible_sessions", "is_synthetic",
    ]
    session_columns = [
        "synthetic_session_id", "synthetic_student_id", "synthetic_course_code", "synthetic_quiz_code",
        "session_order_in_course", "source_session_order_in_course", "attempt_number", "is_first_attempt",
        "synthetic_quiz_score", "archetype_code", "scenario_rho",
        *ORDER_FLAGS,
        "classifiable_ratio", "source_frame_quality_eligible", "eligible_gaze_analysis",
        "eligible_posture_any_analysis", *physiology, "posture_any_share",
        "posture_component_or_any_missing", "posture_any_outside_component_bounds", "is_synthetic",
    ]
    review_names = {"gaze_away_or_down_share": "gaze_away_plus_down_share", "is_synthetic": "source_is_synthetic"}
    student_review = students.loc[:, student_columns].rename(columns=review_names)
    session_review = sessions.loc[:, session_columns].rename(columns=review_names)
    for table in (student_review, session_review):
        table["dataset_name"] = DATASET_NAME
        table["source_data_label"] = "synthetic_cohort_gp"
        table["capture_verification"] = "unverified"
    return student_review, session_review


def student_quality_review(students, sessions):
    session_flags = {
        **ORDER_FLAGS,
        "posture_component_or_any_missing": "sessions_with_missing_posture",
        "posture_any_outside_component_bounds": "sessions_with_posture_consistency_issue",
        "page_revisit_source_mismatch": "sessions_with_source_revisit_mismatch",
    }
    counts = sessions.groupby("synthetic_student_id")[list(session_flags)].sum().rename(columns=session_flags)
    base_cols = ["synthetic_student_id", "synthetic_course_code", "n_sessions"]
    quality = students[base_cols].set_index("synthetic_student_id").join(counts).fillna(0)
    for col in [c for c in quality.columns if c != "synthetic_course_code"]:
        quality[col] = quality[col].astype(int)
    quality = quality.reset_index()
    quality["dataset_name"] = DATASET_NAME
    quality["source_data_label"] = "synthetic_cohort_gp"
    quality["capture_verification"] = "unverified"
    return quality.sort_values([
        "sessions_overlapping_a_previous_session", "sessions_with_repeated_source_course_order",
        "sessions_with_source_course_order_mismatch", "synthetic_course_code", "synthetic_student_id",
    ], ascending=[False, False, False, True, True])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--students", type=Path, required=True)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    students, sessions, audit = normalize(pd.read_csv(args.students), pd.read_csv(args.sessions))
    args.output.mkdir(parents=True, exist_ok=True)
    students.to_csv(args.output / "students.csv", index=False, encoding="utf-8-sig")
    sessions.to_csv(args.output / "sessions.csv", index=False, encoding="utf-8-sig")
    student_review, session_review = measurement_review(students, sessions)
    student_review.to_csv(args.output / "students_review.csv", index=False, encoding="utf-8-sig")
    session_review.to_csv(args.output / "sessions_review.csv", index=False, encoding="utf-8-sig")
    student_quality_review(students, sessions).to_csv(
        args.output / "students_quality.csv", index=False, encoding="utf-8-sig"
    )
    audit["webcam_capture_verification"] = "unverified"
    audit["source_data_label"] = "synthetic_cohort_gp"
    (args.output / "quality_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
