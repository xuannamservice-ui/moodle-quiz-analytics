"""Build the analysis tables from the de-identified Moodle export snapshot."""

import argparse
import csv
import hashlib
import hmac
import json
import re
import secrets
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median, pstdev

import pandas as pd

ATTEMPT_IN_LOG = re.compile(r"attempt with id '(\d+)'")
MODULE_IN_LOG = re.compile(r"course module id '(\d+)'")
PAGE_IN_LOG = re.compile(r"page '(\d+)'")
DURATION_PART = re.compile(r"(\d+)\s+(days?|hours?|mins?|secs?)")
DURATION_FACTOR = {"day": 86400, "hour": 3600, "min": 60, "sec": 1}
STARTED = "Quiz attempt started"
SUBMITTED = "Quiz attempt submitted"
PAGE_VIEWED = "Quiz attempt viewed"
ANSWER_UPDATED = "Quiz attempt updated"
AUTOSAVED = "Quiz attempt auto-saved"
SUMMARY_VIEWED = "Quiz attempt summary viewed"
STUDENT_EVENTS = {
    STARTED, SUBMITTED, PAGE_VIEWED, ANSWER_UPDATED, AUTOSAVED, SUMMARY_VIEWED,
}
MATCH_METHODS = ("start_and_submit_minute", "minutes_and_exact_duration", "scheduled_submit_one_minute_offset")
OPTIONAL_SIGNATURES = {
    "active_gap_share_ge_30s",
    "median_event_gap_seconds",
    "event_gap_burstiness",
    "first_answer_update_relative_time",
    "answer_updates_first_half_share",
    "answer_updates_final_fifth_share",
    "sequential_page_transition_share",
    "backward_page_transition_share",
    "nonadjacent_page_transition_share",
    "answer_updates_per_unique_page",
}


@dataclass(frozen=True)
class QuizEvent:
    time: datetime
    actor: str
    name: str
    page: int | None
    affected: str
    origin: str


@dataclass(frozen=True)
class LogAttempt:
    source_id: str
    start: datetime
    submitted: datetime
    events: tuple
    submission_type: str

    @property
    def wall_seconds(self):
        return int((self.submitted - self.start).total_seconds())


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def single_file(folder, pattern):
    matches = list(folder.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one file for {folder.name}/{pattern}, found {len(matches)}")
    return matches[0]


def person_key(email):
    email = (email or "").strip().lower()
    return email if "@" in email else ""


def grade_time(text):
    text = " ".join((text or "").split())
    if text in ("", "-"):
        return None
    return datetime.strptime(text, "%d %B %Y %I:%M %p")


def minute(time):
    return time.replace(second=0, microsecond=0)


def export_duration(text):
    if not text or text.strip() == "-":
        return None, None
    parts = DURATION_PART.findall(text)
    if not parts:
        return None, None
    units = [(int(count), DURATION_FACTOR[unit.rstrip("s")]) for count, unit in parts]
    return sum(count * factor for count, factor in units), min(factor for _, factor in units)


def load_roster_and_consent(course_dir):
    roster = {}
    for row in csv_rows(single_file(course_dir, "* Grades-*.csv")):
        email = person_key(row["Email address"])
        if email:
            name = " ".join(filter(None, [row["First name"].strip(), row["Last name"].strip()]))
            if name in roster and roster[name] != email:
                raise ValueError(f"Nonunique student display names in {course_dir.name}")
            roster[name] = email

    responses = defaultdict(list)
    for row in csv_rows(single_file(course_dir, "*Consent form-responses.csv")):
        email = person_key(row["Email address"])
        if not email or row["Status"].strip() != "Finished":
            continue
        response = " ".join(row["Response 1"].casefold().split())
        if "không đồng ý" in response:
            responses[email].append(("decline", grade_time(row["Completed"])))
        elif "tôi đồng ý" in response:
            responses[email].append(("agree", grade_time(row["Completed"])))

    enrolled = set(roster.values())
    if not set(responses).issubset(enrolled):
        raise ValueError(f"Consent records outside the roster in {course_dir.name}")
    ever_agreed = {email for email, items in responses.items() if any(kind == "agree" for kind, _ in items)}
    conflicted = {email for email in ever_agreed if any(kind == "decline" for kind, _ in responses[email])}
    consent_since = {}
    for email in ever_agreed:
        dates = [time for kind, time in responses[email] if kind == "agree" and time is not None]
        if dates:
            consent_since[email] = min(dates)
    return roster, ever_agreed, conflicted, consent_since


def load_course_logs(course_dir, roster, quiz_by_module):
    grouped = defaultdict(list)
    resources = defaultdict(list)
    course_actors = set()
    for row in csv_rows(single_file(course_dir, "logs_*.csv")):
        name = row["Event name"]
        actor = roster.get(row["User full name"].strip(), "")
        if actor:
            course_actors.add(actor)
        if row["Component"] == "Quiz" and name in STUDENT_EVENTS:
            description = row["Description"]
            attempt = ATTEMPT_IN_LOG.search(description)
            module = MODULE_IN_LOG.search(description)
            if attempt and module and module[1] in quiz_by_module:
                page = PAGE_IN_LOG.search(description)
                time = datetime.strptime(row["Time"].strip(), "%d/%m/%y, %H:%M:%S")
                grouped[module[1], attempt[1]].append(
                    QuizEvent(time, actor, name, int(page[1]) if page else None,
                              roster.get(row["Affected user"].strip(), ""), row["Origin"].strip().casefold())
                )
        if actor and row["Component"] in {"Page", "Forum"} and name in {"Course module viewed", "Discussion viewed"}:
            time = datetime.strptime(row["Time"].strip(), "%d/%m/%y, %H:%M:%S")
            context = row["Event context"].casefold()
            resource = "forum" if row["Component"] == "Forum" else "other_didactic_page"
            if row["Component"] == "Page" and "[video]" in context:
                resource = "video_page"
            if row["Component"] == "Page" and "[slide]" in context:
                resource = "slide_page"
            resources[actor].append((time, resource))

    by_lifecycle = defaultdict(list)
    scheduled_by_lifecycle = defaultdict(list)
    quiz_actors = {event.actor for events in grouped.values() for event in events if event.actor}
    for (module, attempt), events in grouped.items():
        begins = [event for event in events if event.name == STARTED and event.actor]
        ends = [event for event in events if event.name == SUBMITTED]
        if len(begins) != 1 or len(ends) != 1 or begins[0].time > ends[0].time:
            continue
        begin, end = begins[0], ends[0]
        observed = tuple(sorted(
            (event for event in events if event.actor == begin.actor and begin.time <= event.time <= end.time),
            key=lambda event: event.time,
        ))
        key = quiz_by_module[module]["quiz_id"], begin.actor, minute(begin.time), minute(end.time)
        scheduled = end.actor != begin.actor and end.affected == begin.actor and end.origin == "cli"
        submission_type = "system_scheduled" if scheduled else "student" if end.actor == begin.actor else "other_actor"
        log_attempt = LogAttempt(attempt, begin.time, end.time, observed, submission_type)
        by_lifecycle[key].append(log_attempt)
        if scheduled:
            scheduled_by_lifecycle[key[0], key[1], key[2], key[3] - timedelta(minutes=1)].append(log_attempt)
    return (by_lifecycle, scheduled_by_lifecycle, {person: sorted(events) for person, events in resources.items()},
            course_actors, quiz_actors)


def grade_row(row, course_code, quiz_id):
    grade_header = next(col for col in row if col.startswith("Grade/"))
    maximum = float(grade_header.split("/")[1])
    try:
        score = float(row[grade_header])
    except ValueError:
        score = None
    if score is not None and not 0 <= score <= maximum:
        raise ValueError(f"Grade out of bounds in {quiz_id}")
    duration, duration_precision = export_duration(row["Duration"])
    return {
        "course_code": course_code,
        "quiz_id": quiz_id,
        "source_person": person_key(row["Email address"]),
        "status": row["Status"].strip(),
        "grade_started": grade_time(row["Started"]),
        "grade_completed": grade_time(row["Completed"]),
        "grade_duration": duration,
        "grade_duration_precision": duration_precision,
        "quiz_score_0_10": round(score / maximum * 10, 4) if score is not None else None,
    }


def rounded_grade_duration_matches(row, attempt):
    elapsed_floor = int((row["grade_completed"] - attempt.start).total_seconds())
    displayed = row["grade_duration"]
    return elapsed_floor <= displayed + row["grade_duration_precision"] - 1 and elapsed_floor + 59 >= displayed


def link_grades(grades, by_lifecycle, scheduled_by_lifecycle):
    proposals = defaultdict(list)
    for index, row in enumerate(grades):
        key = row["quiz_id"], row["source_person"], row["grade_started"], row["grade_completed"]
        candidates = by_lifecycle.get(key, ())
        method = MATCH_METHODS[0]
        if len(candidates) > 1 and row["grade_duration"] is not None:
            candidates = [item for item in candidates if item.wall_seconds == row["grade_duration"]]
            method = MATCH_METHODS[1]
        if not by_lifecycle.get(key) and row["grade_duration"] is not None:
            candidates = [item for item in scheduled_by_lifecycle.get(key, ()) if rounded_grade_duration_matches(row, item)]
            method = MATCH_METHODS[2]
        if len(candidates) == 1:
            link = candidates[0]
            proposals[row["quiz_id"], link.source_id].append((index, link, method))
    return {
        items[0][0]: items[0][1:]
        for items in proposals.values()
        if len(items) == 1
    }


def attempt_signature(attempt, pages, gaps):
    updates = [event.time for event in attempt.events if event.name == ANSWER_UPDATED]
    position = [
        (time - attempt.start).total_seconds() / attempt.wall_seconds for time in updates
    ] if attempt.wall_seconds and attempt.submission_type == "student" else []
    active_gaps = [min(gap, 300) for gap in gaps]
    active_seconds = sum(active_gaps)
    gap_average = mean(gaps) if gaps else 0
    gap_sd = pstdev(gaps) if len(gaps) >= 2 else 0
    transitions = [current - previous for previous, current in zip(pages, pages[1:])]
    summary = next((index for index, event in enumerate(attempt.events) if event.name == SUMMARY_VIEWED), None)
    return {
        "active_gap_share_ge_30s": round(sum(cap for gap, cap in zip(gaps, active_gaps) if gap >= 30) / active_seconds, 6)
        if active_seconds else None,
        "median_event_gap_seconds": median(gaps) if gaps else None,
        "event_gap_burstiness": round((gap_sd - gap_average) / (gap_sd + gap_average), 6)
        if len(gaps) >= 2 and gap_sd + gap_average else None,
        "first_answer_update_relative_time": round(position[0], 6) if position else None,
        "answer_updates_first_half_share": round(sum(value < 0.5 for value in position) / len(position), 6)
        if position else None,
        "answer_updates_final_fifth_share": round(sum(value >= 0.8 for value in position) / len(position), 6)
        if position else None,
        "sequential_page_transition_share": round(transitions.count(1) / len(transitions), 6) if transitions else None,
        "backward_page_transition_share": round(sum(value < 0 for value in transitions) / len(transitions), 6)
        if transitions else None,
        "nonadjacent_page_transition_share": round(sum(abs(value) > 1 for value in transitions) / len(transitions), 6)
        if transitions else None,
        "page_view_after_summary": int(summary is not None and any(
            event.name == PAGE_VIEWED for event in attempt.events[summary + 1:]
        )),
        "answer_updates_per_unique_page": round(len(updates) / len(set(pages)), 6) if pages else None,
    }


def in_quiz_features(attempt):
    events = attempt.events
    pages = [event.page for event in events if event.name == PAGE_VIEWED]
    if any(page is None for page in pages):
        raise ValueError("A page-view event lacks a page number")
    gaps = [int((b.time - a.time).total_seconds()) for a, b in zip(events, events[1:])]
    idle = [gap for gap in gaps if 30 <= gap <= 1800]
    active_seconds = sum(min(gap, 300) for gap in gaps)
    return {
        "wall_seconds": attempt.wall_seconds,
        "active_gap_capped_seconds": active_seconds,
        "quiz_event_count": len(events),
        "page_view_count": len(pages),
        "unique_page_count": len(set(pages)),
        "page_revisit_count": len(pages) - len(set(pages)),
        "answer_update_event_count": sum(event.name == ANSWER_UPDATED for event in events),
        "autosave_event_count": sum(event.name == AUTOSAVED for event in events),
        "quiz_event_rate_per_min": round(60 * len(events) / max(active_seconds, 10), 4),
        "idle_gap_count_30_to_1800s": len(idle),
        "idle_gap_seconds_30_to_1800s": sum(idle),
        "gap_count_over_1800s": sum(gap > 1800 for gap in gaps),
        **attempt_signature(attempt, pages, gaps),
    }


def pre_quiz_features(events, consent_since, quiz_start):
    eligible = [(time, resource) for time, resource in events
                if consent_since is not None and consent_since < minute(time) and time < quiz_start]
    counts = Counter(resource for _, resource in eligible)
    days = {time.date() for time, _ in eligible}
    return {
        "pre_quiz_observation_window": int(consent_since is not None and consent_since < minute(quiz_start)),
        "pre_video_page_view_count": counts["video_page"],
        "pre_slide_page_view_count": counts["slide_page"],
        "pre_other_page_view_count": counts["other_didactic_page"],
        "pre_forum_view_count": counts["forum"],
        "pre_resource_view_count": len(eligible),
        "pre_resource_active_day_count": len(days),
    }


def gradebook_reconciliation(grades, course_dir, quizzes):
    titles = {quiz["quiz_id"]: quiz["title"] for quiz in quizzes}
    best = {}
    for row in grades:
        key = row["source_person"], row["quiz_id"]
        best[key] = max(row["quiz_score_0_10"], best.get(key, 0))
    gradebook = {
        person_key(row["Email address"]): row
        for row in csv_rows(single_file(course_dir, "* Grades-*.csv"))
    }
    compared = 0
    mismatch = 0
    for (email, quiz), score in best.items():
        value = gradebook.get(email, {}).get(f"Quiz: {titles[quiz]} (Real)", "")
        try:
            expected = float(value)
        except ValueError:
            continue
        compared += 1
        mismatch += abs(score - expected) > 0.02
    return {"student_quiz_pairs_compared": compared, "student_quiz_pairs_differing": mismatch}


def course_attempts(course_dir, course):
    code = course_dir.name
    roster, ever_agreed, conflicted, consent_since = load_roster_and_consent(course_dir)
    quizzes = [quiz for quiz in course["quizzes"] if quiz["auto_graded"]]
    logs, scheduled, resources, course_actors, quiz_actors = load_course_logs(
        course_dir, roster, {quiz["cmid"]: quiz for quiz in quizzes}
    )
    rows_by_pair = defaultdict(list)
    source_flow = Counter()
    for quiz in course["quizzes"]:
        grade_path = course_dir / f"{code}-{quiz['title']}-grades.csv"
        for row in csv_rows(grade_path):
            if not person_key(row["Email address"]):
                continue
            source_flow["exported_attempts"] += 1
            if row["Status"].strip() != "Finished":
                source_flow["unfinished"] += 1
            elif not quiz["auto_graded"]:
                source_flow["manual_quiz_finished"] += 1
            else:
                grade = grade_row(row, code, quiz["quiz_id"])
                if grade["quiz_score_0_10"] is None:
                    source_flow["no_numeric_grade"] += 1
                else:
                    rows_by_pair[grade["source_person"], grade["quiz_id"]].append(grade)
    grades = [row for group in rows_by_pair.values() for row in group]
    linked = link_grades(grades, logs, scheduled)
    for index, row in enumerate(grades):
        row["link"] = linked.get(index)

    retained = []
    eligibility = Counter()
    link_audit = Counter(method for _, method in linked.values())
    for (person, _), group in rows_by_pair.items():
        # Order by source start minute, then by exact start of every resolved attempt.
        group.sort(key=lambda row: (
            row["grade_started"] or datetime.max,
            row["link"][0].start if row["link"] else datetime.max,
        ))
        start_minute_counts = Counter(row["grade_started"] for row in group)
        unresolved_minutes = {row["grade_started"] for row in group if row["link"] is None}
        exact_starts = [row["link"][0].start for row in group if row["link"]]
        unresolved_order = (
            any(start_minute_counts[time] > 1 for time in unresolved_minutes)
            or len(set(exact_starts)) != len(exact_starts)
        )
        for number, row in enumerate(group, 1):
            if person not in ever_agreed:
                eligibility["excluded_no_affirmative_consent"] += 1
                continue
            if row["link"] is None:
                eligibility["excluded_no_unique_log_match"] += 1
                continue
            if unresolved_order:
                eligibility["excluded_uncertain_first_graded_order"] += 1
                continue
            attempt, method = row["link"]
            retained.append({
                "person": person,
                "course_code": code,
                "quiz_id": row["quiz_id"],
                "source_attempt_id": attempt.source_id,
                "start": attempt.start,
                "submitted": attempt.submitted,
                "graded_attempt_number": number,
                "is_first_graded_attempt": int(number == 1),
                "grade_log_match_method": method,
                "submission_type": attempt.submission_type,
                "quiz_score_0_10": row["quiz_score_0_10"],
                **in_quiz_features(attempt),
                **pre_quiz_features(resources.get(person, ()), consent_since.get(person), attempt.start),
            })
    report = {
        "roster_count": len(set(roster.values())),
        "ever_agreed_student_count": len(ever_agreed),
        "conflicting_student_count": len(conflicted),
        "dated_agreement_count": len(consent_since),
        "graded_attempts": len(grades),
        "graded_attempts_with_affirmative_consent": sum(row["source_person"] in ever_agreed for row in grades),
        "graded_attempts_from_memberships_with_both_response_types": sum(row["source_person"] in conflicted for row in grades),
        "link_diagnostics_before_consent_filter": {
            **{method: link_audit[method] for method in MATCH_METHODS},
            "no_unique_match": len(grades) - len(linked),
        },
        **dict(source_flow),
        **dict(eligibility),
        **gradebook_reconciliation(grades, course_dir, quizzes),
    }
    course_row = {"course_code": code, "course_title": course["course_name"]}
    quiz_rows = [{
        "quiz_id": quiz["quiz_id"].lower(),
        "course_code": code,
        "quiz_title": quiz["title"],
        "quiz_type": quiz["type"],
    } for quiz in quizzes]
    grade_counts = Counter(row["source_person"] for row in grades)
    grade_quizzes = defaultdict(set)
    for person, quiz_id in rows_by_pair:
        grade_quizzes[person].add(quiz_id.lower())
    coverage = [{
        "person": person,
        "course_code": code,
        "has_course_log": int(person in course_actors),
        "has_in_scope_auto_graded_quiz_log": int(person in quiz_actors),
        "auto_graded_quiz_count_in_scope": len(quizzes),
        "graded_quiz_count_in_export": len(grade_quizzes[person]),
        "graded_attempt_count_in_export": grade_counts[person],
    } for person in sorted(ever_agreed)]
    return course_row, quiz_rows, retained, report, set(roster.values()), ever_agreed, coverage


def attach_history(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["person"], row["course_code"]].append(row)
    for group in groups.values():
        previous_by_submit = sorted(group, key=lambda row: row["submitted"])
        times = [row["submitted"] for row in previous_by_submit]
        for order, row in enumerate(sorted(group, key=lambda item: (item["start"], item["quiz_id"])), 1):
            past = previous_by_submit[:bisect_left(times, row["start"])]
            prior_quizzes = [item for item in past if item["is_first_graded_attempt"]]
            row["student_course_attempt_order"] = order
            for label, previous in [("graded_attempt", past), ("first_graded_quiz", prior_quizzes)]:
                row[f"prior_{label}_count"] = len(previous)
                row[f"prior_{label}_mean_score_0_10"] = (
                    round(sum(item["quiz_score_0_10"] for item in previous) / len(previous), 4)
                    if previous else None
                )


def load_key(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(secrets.token_bytes(32))
    except FileExistsError:
        pass
    value = path.read_bytes()
    if len(value) != 32:
        raise ValueError("Expected a 32-byte pseudonym key")
    return value


def pseudonym(key, kind, *source_ids):
    message = "|".join((kind, *source_ids)).encode()
    return f"{kind}_{hmac.new(key, message, hashlib.sha256).hexdigest()[:20]}"


def cleaned_frames(rows, courses, quizzes, coverage, key):
    first_day = min(row["start"].date() for row in rows)
    attach_history(rows)
    records = []
    for row in rows:
        records.append({
            "attempt_id": pseudonym(key, "a", row["course_code"], row["source_attempt_id"]),
            "student_id": pseudonym(key, "s", row["person"]),
            "course_code": row["course_code"],
            "quiz_id": row["quiz_id"].lower(),
            "study_week": (row["start"].date() - first_day).days // 7 + 1,
            **{col: value for col, value in row.items() if col not in {
                "person", "course_code", "quiz_id", "source_attempt_id", "start", "submitted",
            }},
        })
    attempts = pd.DataFrame(records).sort_values(["course_code", "student_id", "student_course_attempt_order"])
    student_courses = pd.DataFrame(coverage)
    source_aliases = student_courses.pop("person")
    student_courses["student_id"] = source_aliases.map(lambda person: pseudonym(key, "s", person))
    student_courses["source_student_code"] = source_aliases.map(
        lambda person: person.split("@", 1)[0].upper() if person.endswith("@anon.local") else ""
    )
    student_courses.insert(0, "student_id", student_courses.pop("student_id"))
    matched = attempts.assign(
        is_student_submission=attempts["submission_type"].eq("student").astype(int),
        has_pre_quiz_resource_view=attempts["pre_resource_view_count"].gt(0).astype(int),
        has_prior_grade=attempts["prior_first_graded_quiz_count"].gt(0).astype(int),
        has_page_transition=attempts["page_view_count"].ge(2).astype(int),
    ).groupby(["student_id", "course_code"], as_index=False).agg(
        linked_quiz_count=("quiz_id", "nunique"),
        linked_attempt_count=("attempt_id", "size"),
        first_graded_attempt_count=("is_first_graded_attempt", "sum"),
        student_submitted_attempt_count=("is_student_submission", "sum"),
        attempts_with_pre_quiz_resource_view=("has_pre_quiz_resource_view", "sum"),
        attempts_with_prior_grade=("has_prior_grade", "sum"),
        attempts_with_page_transition=("has_page_transition", "sum"),
    )
    student_courses = student_courses.merge(matched, on=["student_id", "course_code"], how="left", validate="one_to_one")
    count_columns = [col for col in matched if col not in {"student_id", "course_code"}]
    student_courses[count_columns] = student_courses[count_columns].fillna(0).astype(int)
    student_courses["quiz_count_without_exported_grade"] = (
        student_courses["auto_graded_quiz_count_in_scope"] - student_courses["graded_quiz_count_in_export"]
    )
    student_courses["eligible_course_with_linked_attempt"] = student_courses["linked_attempt_count"].gt(0).astype(int)
    students = student_courses.groupby("student_id", as_index=False).agg(
        eligible_course_count=("course_code", "nunique"),
        analyzed_course_count=("eligible_course_with_linked_attempt", "sum"),
        graded_attempt_count_in_export=("graded_attempt_count_in_export", "sum"),
        linked_attempt_count=("linked_attempt_count", "sum"),
        first_graded_attempt_count=("first_graded_attempt_count", "sum"),
    )
    available = set(attempts["quiz_id"])
    quizzes = pd.DataFrame([quiz for quiz in quizzes if quiz["quiz_id"] in available]).sort_values("quiz_id")
    return attempts, students, pd.DataFrame(courses).sort_values("course_code"), quizzes, student_courses


def validate(attempts, students, courses, quizzes, coverage, course_reports):
    first = attempts.loc[attempts["is_first_graded_attempt"].eq(1)]
    checks = {
        "unique_attempts": attempts["attempt_id"].is_unique,
        "unique_student_dimension": students["student_id"].is_unique,
        "unique_course_dimension": courses["course_code"].is_unique,
        "unique_quiz_dimension": quizzes["quiz_id"].is_unique,
        "one_first_row_per_student_quiz": not first.duplicated(["student_id", "quiz_id"]).any(),
        "first_flag_consistent_with_original_graded_order": attempts["graded_attempt_number"].eq(1).equals(
            attempts["is_first_graded_attempt"].eq(1)
        ),
        "student_and_course_foreign_keys": set(attempts["student_id"]).issubset(students["student_id"])
        and set(attempts["course_code"]) == set(courses["course_code"]),
        "coverage_covers_all_affirmative_course_memberships": (
            not coverage.duplicated(["student_id", "course_code"]).any()
            and set(coverage["student_id"]) == set(students["student_id"])
            and len(coverage) == sum(stats["ever_agreed_student_count"] for stats in course_reports.values())
            and coverage["linked_attempt_count"].sum() == len(attempts)
            and coverage["graded_attempt_count_in_export"].ge(coverage["linked_attempt_count"]).all()
        ),
        "quiz_foreign_keys_include_course": set(zip(attempts["quiz_id"], attempts["course_code"]))
        == set(zip(quizzes["quiz_id"], quizzes["course_code"])),
        "scores_in_range": attempts["quiz_score_0_10"].between(0, 10).all(),
        "activity_within_wall_time": attempts["active_gap_capped_seconds"].le(attempts["wall_seconds"]).all(),
        "page_arithmetic": attempts["page_view_count"].eq(
            attempts["unique_page_count"] + attempts["page_revisit_count"]
        ).all(),
        "no_missing_core_fields": not attempts.drop(columns=[
            "prior_graded_attempt_mean_score_0_10", "prior_first_graded_quiz_mean_score_0_10",
            *OPTIONAL_SIGNATURES,
        ]).isna().any().any(),
        "signature_range_and_structural_missingness": (
            all(attempts[col].dropna().between(0, 1).all() for col in OPTIONAL_SIGNATURES
                if col.endswith("_share") or col.endswith("_share_ge_30s") or col.endswith("_relative_time"))
            and attempts["event_gap_burstiness"].dropna().between(-1, 1).all()
            and attempts["first_answer_update_relative_time"].isna().equals(
                attempts["wall_seconds"].eq(0) | attempts["answer_update_event_count"].eq(0)
                | attempts["submission_type"].ne("student")
            )
            and attempts["sequential_page_transition_share"].isna().equals(attempts["page_view_count"].lt(2))
        ),
        "history_missing_if_and_only_if_count_zero": all(
            attempts[f"prior_{label}_mean_score_0_10"].isna().equals(attempts[f"prior_{label}_count"].eq(0))
            for label in ("graded_attempt", "first_graded_quiz")
        ),
        "all_source_attempts_reconciled": all(
            stats["exported_attempts"] == stats["graded_attempts"] + stats.get("unfinished", 0)
            + stats.get("manual_quiz_finished", 0) + stats.get("no_numeric_grade", 0)
            and stats["graded_attempts"] == stats["retained_attempt_count"]
            + sum(value for name, value in stats.items() if name.startswith("excluded_"))
            for stats in course_reports.values()
        ),
        "gradebook_matches_available_maxima": all(
            stats["student_quiz_pairs_differing"] == 0 for stats in course_reports.values()
        ),
        "retained_rows_have_verified_link": attempts["grade_log_match_method"].isin(MATCH_METHODS).all(),
    }
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Dataset validation failed: {failed}")
    return {label: bool(passed) for label, passed in checks.items()}


def coverage_report(attempts, coverage):
    scopes = {"all_courses": coverage, **dict(tuple(coverage.groupby("course_code")))}
    findings = {}
    for code, scope in scopes.items():
        students = scope.groupby("student_id").agg(
            has_course_log=("has_course_log", "max"),
            has_quiz_log=("has_in_scope_auto_graded_quiz_log", "max"),
            exported_grades=("graded_attempt_count_in_export", "sum"),
            linked_attempts=("linked_attempt_count", "sum"),
            views_before_quiz=("attempts_with_pre_quiz_resource_view", "sum"),
            prior_grades=("attempts_with_prior_grade", "sum"),
            transitions=("attempts_with_page_transition", "sum"),
        )
        linked = students.loc[students["linked_attempts"].gt(0)]
        expected = scope["auto_graded_quiz_count_in_scope"]
        has_grade = scope["graded_attempt_count_in_export"].gt(0)
        without_grade = scope["quiz_count_without_exported_grade"]
        findings[code] = {
            "affirmative_students": len(students),
            "student_course_memberships": len(scope),
            "no_course_log_students": int(students["has_course_log"].eq(0).sum()),
            "no_in_scope_auto_graded_quiz_log_students": int(students["has_quiz_log"].eq(0).sum()),
            "no_numeric_auto_grade_students": int(students["exported_grades"].eq(0).sum()),
            "graded_students_without_linked_attempt": int((students["exported_grades"].gt(0) & students["linked_attempts"].eq(0)).sum()),
            "linked_students": len(linked),
            "no_pre_quiz_resource_view_among_linked_students": int(linked["views_before_quiz"].eq(0).sum()),
            "no_prior_grade_among_linked_students": int(linked["prior_grades"].eq(0).sum()),
            "no_page_transition_among_linked_students": int(linked["transitions"].eq(0).sum()),
            "student_course_memberships_with_all_in_scope_quizzes_graded": int(without_grade.eq(0).sum()),
            "quiz_slots_without_grade_among_graded_memberships": int(without_grade[has_grade].sum()),
            "quiz_slots_in_scope_among_graded_memberships": int(expected[has_grade].sum()),
        }
    anomalies = {}
    for code, frame in {"all_courses": attempts, **dict(tuple(attempts.groupby("course_code")))}.items():
        duration = frame["wall_seconds"]
        scheduled = frame["submission_type"].eq("system_scheduled")
        anomalies[code] = {
            "linked_attempts": len(frame),
            "scheduled_submissions": int(scheduled.sum()),
            "one_minute_offset_scheduled_matches": int(frame["grade_log_match_method"].eq(MATCH_METHODS[2]).sum()),
            "wall_over_one_hour": int(duration.gt(3600).sum()),
            "wall_over_one_day": int(duration.gt(86400).sum()),
            "wall_over_one_week": int(duration.gt(604800).sum()),
            "wall_at_most_ten_seconds": int(duration.le(10).sum()),
            "perfect_score_with_wall_under_ten_seconds": int((duration.lt(10) & frame["quiz_score_0_10"].eq(10)).sum()),
            "active_under_one_minute": int(frame["active_gap_capped_seconds"].lt(60).sum()),
            "no_observed_page_transition": int(frame["page_view_count"].lt(2).sum()),
            "no_prior_first_quiz_score": int(frame["prior_first_graded_quiz_count"].eq(0).sum()),
            "no_pre_quiz_resource_view": int(frame["pre_resource_view_count"].eq(0).sum()),
            "maximum_wall_seconds": int(duration.max()),
        }
    return {"student_coverage": findings, "attempt_anomalies_and_missingness": anomalies}


def review_attempts(attempts):
    wall = attempts["wall_seconds"]
    flags = pd.DataFrame({
        "system_scheduled": attempts["submission_type"].eq("system_scheduled"),
        "wall_over_one_hour": wall.gt(3600),
        "wall_at_most_ten_seconds": wall.le(10),
        "perfect_score_with_wall_under_ten_seconds": wall.lt(10) & attempts["quiz_score_0_10"].eq(10),
    })
    fields = ["attempt_id", "student_id", "course_code", "quiz_id", "wall_seconds", "quiz_score_0_10"]
    return attempts[fields].join(flags).loc[flags.any(axis=1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Private export folder or original Moodle checkout")
    parser.add_argument("--catalog", type=Path, default=Path(__file__).with_name("quiz_catalog.json"))
    parser.add_argument("--output", type=Path, required=True, help="Directory for row-level research tables")
    parser.add_argument("--key-file", type=Path, required=True, help="Private HMAC key stored separately")
    parser.add_argument("--audit", type=Path, required=True, help="Path for aggregate quality-control JSON")
    args = parser.parse_args()
    source = args.source.resolve()
    if (source / "data" / "raw_anonymized").is_dir():
        raw = source / "data" / "raw_anonymized"
    else:
        raw = source
    spec = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    courses, quizzes, rows, coverage = [], [], [], []
    course_reports, roster, ever_agreed = {}, set(), set()
    for code, definition in spec["courses"].items():
        course, course_quizzes, attempts, report, enrolled, agreed, course_coverage = course_attempts(raw / code, definition)
        courses.append(course)
        quizzes.extend(course_quizzes)
        rows.extend(attempts)
        course_reports[code] = report
        roster.update(enrolled)
        ever_agreed.update(agreed)
        coverage.extend(course_coverage)
    frames = cleaned_frames(rows, courses, quizzes, coverage, load_key(args.key_file))
    attempts, students, _, quizzes, student_courses = frames
    first = attempts.loc[attempts["is_first_graded_attempt"].eq(1)]
    for code, stats in course_reports.items():
        course = attempts.loc[attempts["course_code"].eq(code)]
        stats.update(retained_attempt_count=len(course), retained_student_count=course["student_id"].nunique(),
                     retained_first_count=int(course["is_first_graded_attempt"].sum()))
    audit = {
        "roster_unique": len(roster),
        "ever_agreed_unique": len(ever_agreed),
        "retained_students": attempts["student_id"].nunique(),
        "retained_quizzes": len(quizzes),
        "retained_attempts": len(attempts),
        "retained_first_graded_attempts": len(first),
        "retained_retake_attempts": len(attempts) - len(first),
        "structural_missing_fields": {
            col: int(attempts[col].isna().sum()) for col in sorted(OPTIONAL_SIGNATURES | {
                "prior_graded_attempt_mean_score_0_10", "prior_first_graded_quiz_mean_score_0_10",
            })
        },
        "course_flow": course_reports,
        **coverage_report(attempts, student_courses),
        "validation": validate(*frames, course_reports),
        "source_csv_sha256": {
            file.relative_to(raw).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(raw.rglob("*.csv"))
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("quiz_attempts", "students", "courses", "quizzes", "student_coverage"), frames):
        frame.to_csv(args.output / f"real_{name}.csv", index=False, encoding="utf-8-sig")
    review_attempts(attempts).to_csv(args.output / "real_attempt_review.csv", index=False, encoding="utf-8-sig")
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items() if key != "source_csv_sha256"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
