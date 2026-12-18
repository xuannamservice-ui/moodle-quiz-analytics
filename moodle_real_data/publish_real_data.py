"""Write the public, coarsened derivative of the controlled Moodle tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_real_data import load_key, pseudonym


def bands(values, edges, labels):
    return pd.cut(values, bins=edges, labels=labels, right=False)


def write_release(dataset, audit_path, public_key_path, output):
    key = load_key(public_key_path)
    attempts = pd.read_csv(dataset / "real_quiz_attempts.csv")
    students = pd.read_csv(dataset / "real_students.csv")
    courses = pd.read_csv(dataset / "real_courses.csv")
    quizzes = pd.read_csv(dataset / "real_quizzes.csv")
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))

    public_attempts = attempts[[
        "attempt_id", "student_id", "course_code", "quiz_id", "is_first_graded_attempt",
        "submission_type", "quiz_score_0_10",
    ]].copy()
    public_attempts["attempt_id"] = attempts["attempt_id"].map(lambda identifier: pseudonym(key, "attempt", identifier))
    public_attempts["student_id"] = attempts["student_id"].map(lambda identifier: pseudonym(key, "student", identifier))
    public_attempts["active_time_band_seconds"] = bands(
        attempts["active_gap_capped_seconds"], [0, 60, 300, np.inf], ["0_59", "60_299", "300_plus"],
    )
    public_attempts["quiz_event_count_band"] = bands(
        attempts["quiz_event_count"], [0, 10, 40, np.inf], ["0_9", "10_39", "40_plus"],
    )
    public_attempts["page_revisit_count_band"] = bands(
        attempts["page_revisit_count"], [0, 1, 5, np.inf], ["0", "1_4", "5_plus"],
    )
    public_attempts["has_pre_quiz_resource_view"] = (
        attempts["pre_resource_view_count"].gt(0).astype("Int64")
        .where(attempts["pre_quiz_observation_window"].eq(1))
    )
    public_attempts["has_prior_first_quiz_grade"] = attempts["prior_first_graded_quiz_count"].gt(0).astype(int)
    public_attempts["has_page_transition"] = attempts["page_view_count"].ge(2).astype(int)

    public_students = students.loc[students["linked_attempt_count"].gt(0), [
        "student_id", "analyzed_course_count", "linked_attempt_count", "first_graded_attempt_count",
    ]].copy()
    public_students["student_id"] = public_students["student_id"].map(lambda identifier: pseudonym(key, "student", identifier))
    coverage = pd.DataFrame.from_dict(audit["student_coverage"], orient="index").rename_axis("scope").reset_index()

    frames = {
        "real_quiz_attempts.csv": public_attempts.sort_values("attempt_id"),
        "real_students.csv": public_students.sort_values("student_id"),
        "real_courses.csv": courses,
        "real_quizzes.csv": quizzes,
        "real_coverage_summary.csv": coverage,
    }
    if (not public_attempts["attempt_id"].is_unique
            or not public_students["student_id"].is_unique
            or set(public_attempts["student_id"]) != set(public_students["student_id"])
            or set(public_attempts["student_id"]) & set(students["student_id"])
            or set(public_attempts["attempt_id"]) & set(attempts["attempt_id"])
            or len(public_attempts) != audit["retained_attempts"]):
        raise ValueError("Public identifiers, relationships or cardinality failed verification")

    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for filename, frame in frames.items():
        destination = output / filename
        frame.to_csv(destination, encoding="utf-8-sig", index=False)
        manifest[filename] = {
            "rows": len(frame),
            "columns": len(frame.columns),
            "sha256_utf8_lf": hashlib.sha256(destination.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--release-key", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_release(args.data, args.audit, args.release_key, args.output)


if __name__ == "__main__":
    main()
