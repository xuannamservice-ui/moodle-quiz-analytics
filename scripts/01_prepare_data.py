"""Prepare pseudonymised session tables and sample flow from raw Moodle CSV exports."""
import csv
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from config import PRIV_DIR, PROC_DIR, ensure_dirs, raw_file

ensure_dirs()

QUIZ_CATALOG = {
    "INT1319": [
        {"cmid": "133", "quiz_id": "INT1319_Q1_chuong1", "title": "1.4. Bài tập chương 1", "type": "practice", "file": "INT1319-1.4. Bài tập chương 1-grades.csv", "auto_graded": True},
        {"cmid": "134", "quiz_id": "INT1319_Q2_chuong2", "title": "2.4. Bài tập cuối chương", "type": "practice", "file": "INT1319-2.4. Bài tập cuối chương-grades.csv", "auto_graded": True},
        {"cmid": "135", "quiz_id": "INT1319_Q3_chuong3", "title": "3.3. Bài tập cuối chương", "type": "practice", "file": "INT1319-3.3. Bài tập cuối chương-grades.csv", "auto_graded": True},
        {"cmid": "95",  "quiz_id": "INT1319_Q4_ontap_ck", "title": "Đề ôn tập cuối khóa", "type": "revision", "file": "INT1319-Đề ôn tập cuối khóa-grades.csv", "auto_graded": True},
        {"cmid": "136", "quiz_id": "INT1319_Q5_ontap_1", "title": "Đề ôn tập số 1", "type": "revision", "file": "INT1319-Đề ôn tập số 1-grades.csv", "auto_graded": True},
        {"cmid": "137", "quiz_id": "INT1319_Q6_ontap_2", "title": "Đề ôn tập số 2", "type": "revision", "file": "INT1319-Đề ôn tập số 2-grades.csv", "auto_graded": True},
        {"cmid": "138", "quiz_id": "INT1319_Q7_thithu_1", "title": "Đề thi thử số 1", "type": "mock_exam", "file": "INT1319-Đề thi thử số 1-grades.csv", "auto_graded": True},
        {"cmid": "139", "quiz_id": "INT1319_Q8_thithu_2", "title": "Đề thi thử số 2", "type": "mock_exam", "file": "INT1319-Đề thi thử số 2-grades.csv", "auto_graded": True},
    ],
    "MUL13151": [
        {"cmid": "102", "quiz_id": "MUL13151_Q1_chuong1", "title": "1.4. Bài tập chương 1", "type": "practice", "file": "MUL13151-1.4. Bài tập chương 1-grades.csv", "auto_graded": True},
        {"cmid": "109", "quiz_id": "MUL13151_Q2_nghiencuu", "title": "Các hoạt động nghiên cứu", "type": "practice", "file": "MUL13151-Các hoạt động nghiên cứu-grades.csv", "auto_graded": True},
        {"cmid": "111", "quiz_id": "MUL13151_Q3_pp_nghiencuu", "title": "[Bài tập] Các phương pháp nghiên cứu người dùng", "type": "practice", "file": "MUL13151-[Bài tập] Các phương pháp nghiên cứu người dùng-grades.csv", "auto_graded": True},
        {"cmid": "113", "quiz_id": "MUL13151_Q4_tuyenbo", "title": "[Bài tập] Tuyên bố vấn đề", "type": "practice", "file": "MUL13151-[Bài tập] Tuyên bố vấn đề-grades.csv", "auto_graded": True},
        {"cmid": "119", "quiz_id": "MUL13151_Q5_flowchart", "title": "Thực hành xây dựng flowchart", "type": "practice", "file": "MUL13151-Thực hành xây dựng flowchart-grades.csv", "auto_graded": True},
        {"cmid": "125", "quiz_id": "MUL13151_Q6_wireframe", "title": "4.2. Bài tập xây dựng Wireframe và tạo Prototype", "type": "manual_essay", "file": "MUL13151-4.2. Bài tập xây dựng Wireframe và tạo Prototype-grades.csv", "auto_graded": False},
        {"cmid": "131", "quiz_id": "MUL13151_Q7_ketthuc", "title": "Bài tập kết thúc khoá học", "type": "final_exam", "file": "MUL13151-Bài tập kết thúc khoá học-grades.csv", "auto_graded": True},
    ],
}

COURSE_FILES = {
    "INT1319": {
        "name": "Hệ điều hành",
        "gradebook": "INT1319 Grades-20261211_0355-comma_separated.csv",
        "consent_resp": "INT1319-Consent form-responses.csv",
        "logs": "logs_INT1319_20261211-1055.csv",
    },
    "MUL13151": {
        "name": "Thiết kế tương tác Đa phương tiện",
        "gradebook": "MUL13151 Grades-20261211_0401-comma_separated.csv",
        "consent_resp": "MUL13151-Consent form-responses.csv",
        "logs": "logs_MUL13151_20261211-1101.csv",
    },
}

RE_UID = re.compile(r"The user with id '(\d+)'")
RE_ATT = re.compile(r"attempt with id '(\d+)'")
RE_CMID = re.compile(r"course module id '(\d+)'")
RE_PAGE = re.compile(r"page '(\d+)'")
RE_ANON_EMAIL = re.compile(r"^s(\d{3})@anon\.local$")


def parse_moodle_quiz_dt(s):
    s = (s or "").strip()
    if not s or s == "-":
        return None
    s = re.sub(r"\s+", " ", s)
    for fmt in ("%d %B %Y %I:%M %p", "%d %b %Y %I:%M %p"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def parse_moodle_log_dt(s):
    s = (s or "").strip()
    return datetime.strptime(s, "%d/%m/%y, %H:%M:%S")


def parse_duration_text(s):
    s = (s or "").strip()
    if not s or s == "-":
        return np.nan
    total = 0
    for val, unit in re.findall(r"(\d+)\s+(day|days|hour|hours|min|mins|sec|secs)", s):
        v = int(val)
        if unit.startswith("day"):
            total += v * 86400
        elif unit.startswith("hour"):
            total += v * 3600
        elif unit.startswith("min"):
            total += v * 60
        elif unit.startswith("sec"):
            total += v
    return float(total) if total > 0 or "0 sec" in s else np.nan


def load_gradebook_students(course_code, fn):
    users = {}
    with open(raw_file(course_code, fn), encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            em = (row.get("Email address") or "").strip().lower()
            if "@" not in em:
                continue
            full = f"{(row.get('First name') or '').strip()} {(row.get('Last name') or '').strip()}".strip()
            users[em] = full
    return users


def load_consent(course_code, fn):
    agreed, declined, inprog = set(), set(), set()
    first_agreed_dt = {}
    with open(raw_file(course_code, fn), encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            em = (row.get("Email address") or "").strip().lower()
            if "@" not in em:
                continue
            resp = (row.get("Response 1") or "").strip()
            dt = parse_moodle_quiz_dt(row.get("Completed")) or parse_moodle_quiz_dt(row.get("Started"))
            if "Tôi đồng ý" in resp:
                agreed.add(em)
                if dt and (em not in first_agreed_dt or dt < first_agreed_dt[em]):
                    first_agreed_dt[em] = dt
            elif "không đồng ý" in resp:
                declined.add(em)
            else:
                inprog.add(em)
    return {
        "agreed": agreed,
        "declined_any": declined,
        "declined_only": declined - agreed,
        "inprog_only": inprog - agreed - declined,
        "first_agreed_dt": first_agreed_dt,
    }


def load_frozen_pseudonyms():
    """Reuse the existing S### codes so they stay stable when the set of exported courses changes."""
    p = os.path.join(PRIV_DIR, "id_mapping.csv")
    if not os.path.exists(p):
        return {}
    key_df = pd.read_csv(p, dtype=str)
    return dict(zip(key_df["email"].str.strip().str.lower(), key_df["student_id"]))


def assign_pseudonyms(emails):
    frozen = load_frozen_pseudonyms()
    out = {}
    for em in emails:
        m = RE_ANON_EMAIL.match(em)
        if m:
            out[em] = f"S{m.group(1)}"
        elif em in frozen:
            out[em] = frozen[em]
    used = {int(v[1:]) for v in out.values()}
    nxt = max(used, default=0) + 1
    for em in emails:
        if em not in out:
            out[em] = f"S{nxt:03d}"
            nxt += 1
    return out


def main():
    all_emails = {}
    course_rosters = {}
    consent_info = {}
    for code, cfg in COURSE_FILES.items():
        roster = load_gradebook_students(code, cfg["gradebook"])
        course_rosters[code] = roster
        consent_info[code] = load_consent(code, cfg["consent_resp"])
        for em, full in roster.items():
            all_emails[em] = full

    sorted_emails = sorted(all_emails.keys())
    email_to_pseudo = assign_pseudonyms(sorted_emails)

    all_sessions = []
    flow_report = {"courses": {}, "combined": {}}
    email_to_moodle_uid = {}

    for code in ["INT1319", "MUL13151"]:
        cfg = COURSE_FILES[code]
        roster = course_rosters[code]
        name_to_email = {full: em for em, full in roster.items()}
        cons = consent_info[code]

        attempt_events = defaultdict(list)
        student_course_events = defaultdict(list)
        total_log_rows = 0
        student_log_rows = 0

        with open(raw_file(code, cfg["logs"]), encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                total_log_rows += 1
                uname = (row.get("User full name") or "").strip()
                em = name_to_email.get(uname)
                if not em:
                    continue
                student_log_rows += 1
                dt = parse_moodle_log_dt(row["Time"])
                desc = row.get("Description") or ""
                ev = row.get("Event name") or ""
                comp = row.get("Component") or ""
                ctx = row.get("Event context") or ""

                m_uid = RE_UID.search(desc)
                if m_uid and em not in email_to_moodle_uid:
                    email_to_moodle_uid[em] = m_uid.group(1)

                student_course_events[em].append((dt, comp, ev, ctx))

                if comp == "Quiz":
                    m_att = RE_ATT.search(desc)
                    m_cmid = RE_CMID.search(desc)
                    if m_att and m_cmid:
                        m_page = RE_PAGE.search(desc)
                        page_no = int(m_page.group(1)) if m_page else None
                        attempt_events[(em, m_cmid.group(1), m_att.group(1))].append((dt, ev, page_no))

        for em in student_course_events:
            student_course_events[em].sort(key=lambda x: x[0])

        attempts_by_student_quiz = defaultdict(list)
        for (em, cmid, att_id), evs in attempt_events.items():
            evs.sort(key=lambda x: x[0])
            core_evs = [e for e in evs if e[1] != "Quiz attempt reviewed"]
            if not core_evs:
                continue
            start_dt = core_evs[0][0]
            end_dt = core_evs[-1][0]
            attempts_by_student_quiz[(em, cmid)].append({
                "attempt_id": att_id,
                "start_dt": start_dt,
                "end_dt": end_dt,
                "events": core_evs,
                "n_reviews": sum(1 for e in evs if e[1] == "Quiz attempt reviewed"),
            })
        for k in attempts_by_student_quiz:
            attempts_by_student_quiz[k].sort(key=lambda x: x["start_dt"])

        c_stats = {
            "course_name": cfg["name"],
            "enrolled_students": len(roster),
            "consented_students": len(cons["agreed"]),
            "declined_only_students": len(cons["declined_only"]),
            "inprog_consent_only": len(cons["inprog_only"]),
            "no_consent_interaction": len(roster) - len(cons["agreed"] | cons["declined_only"] | cons["inprog_only"]),
            "raw_log_rows_total": total_log_rows,
            "raw_log_rows_students": student_log_rows,
            "total_quiz_attempts_exported": 0,
            "finished_attempts": 0,
            "unfinished_attempts": 0,
            "manual_ungraded_attempts": 0,
            "graded_finished_attempts": 0,
            "consented_graded_attempts": 0,
            "log_matched_attempts": 0,
            "quizzes": [],
        }

        course_rows = []
        for qmeta in QUIZ_CATALOG[code]:
            qpath = raw_file(code, qmeta["file"])
            q_total = q_fin = q_graded = q_matched = 0
            raw_by_student = defaultdict(list)
            with open(qpath, encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                gcol = [c for c in reader.fieldnames if c.startswith("Grade/")][0]
                max_score = float(gcol.split("/")[1])
                for row in reader:
                    em = (row.get("Email address") or "").strip().lower()
                    if "@" not in em:
                        continue
                    q_total += 1
                    c_stats["total_quiz_attempts_exported"] += 1
                    status = (row.get("Status") or "").strip()
                    sdt = parse_moodle_quiz_dt(row.get("Started"))
                    cdt = parse_moodle_quiz_dt(row.get("Completed"))
                    dur_sec = parse_duration_text(row.get("Duration"))
                    raw_g = (row.get(gcol) or "").strip()
                    score = None
                    try:
                        score = float(raw_g)
                    except ValueError:
                        score = None
                    raw_by_student[em].append({
                        "status": status,
                        "started_dt": sdt,
                        "completed_dt": cdt,
                        "duration_sec": dur_sec,
                        "score": score,
                        "max_score": max_score,
                        "raw_grade": raw_g,
                    })

            for em, att_list in raw_by_student.items():
                att_list.sort(key=lambda x: x["started_dt"] or datetime(2099, 1, 1))
                log_atts = list(attempts_by_student_quiz.get((em, qmeta["cmid"]), []))
                used_log_idx = set()

                fin_counter = 0
                for att in att_list:
                    if att["status"] != "Finished":
                        c_stats["unfinished_attempts"] += 1
                        continue
                    q_fin += 1
                    c_stats["finished_attempts"] += 1
                    if not qmeta["auto_graded"] or att["score"] is None:
                        c_stats["manual_ungraded_attempts"] += 1
                        continue
                    q_graded += 1
                    c_stats["graded_finished_attempts"] += 1
                    consented = em in cons["agreed"]
                    if consented:
                        c_stats["consented_graded_attempts"] += 1
                    fin_counter += 1

                    best_idx = None
                    best_diff = 1e18
                    if att["started_dt"] is not None:
                        for idx, la in enumerate(log_atts):
                            if idx in used_log_idx:
                                continue
                            diff = abs((la["start_dt"] - att["started_dt"]).total_seconds())
                            if diff < best_diff:
                                best_diff = diff
                                best_idx = idx
                    matched_log = None
                    if best_idx is not None and best_diff <= 180:
                        used_log_idx.add(best_idx)
                        matched_log = log_atts[best_idx]
                        q_matched += 1
                        c_stats["log_matched_attempts"] += 1

                    if matched_log is not None:
                        evs = matched_log["events"]
                        att_id = matched_log["attempt_id"]
                        exact_start = matched_log["start_dt"]
                        exact_end = matched_log["end_dt"]
                        wall_sec = max((exact_end - exact_start).total_seconds(), 1.0)

                        n_clicks = len(evs)
                        view_pages = [p for (_, evn, p) in evs if evn == "Quiz attempt viewed"]
                        n_page_views = len(view_pages)
                        n_unique_pages = len(set(p for p in view_pages if p is not None))
                        seen_p = set()
                        n_revisits = 0
                        for p in view_pages:
                            if p is not None:
                                if p in seen_p:
                                    n_revisits += 1
                                else:
                                    seen_p.add(p)
                        n_updates = sum(1 for (_, evn, _) in evs if evn == "Quiz attempt updated")
                        n_autosaves = sum(1 for (_, evn, _) in evs if evn == "Quiz attempt auto-saved")

                        gaps = [(evs[i][0] - evs[i - 1][0]).total_seconds() for i in range(1, len(evs))]
                        active_sec = sum(min(g, 300.0) for g in gaps) if gaps else min(wall_sec, 60.0)
                        active_sec = max(active_sec, 10.0)
                        within_idles = [g for g in gaps if 30.0 <= g <= 1800.0]
                        long_breaks = [g for g in gaps if g > 1800.0]
                        n_idle_30s = len(within_idles)
                        total_idle_sec = float(sum(within_idles))
                        n_long_breaks = len(long_breaks)
                        click_rate = n_clicks / (active_sec / 60.0)
                        log_matched = True
                    else:
                        att_id = None
                        exact_start = att["started_dt"]
                        exact_end = att["completed_dt"]
                        wall_sec = att["duration_sec"]
                        active_sec = np.nan
                        n_clicks = np.nan
                        n_page_views = np.nan
                        n_unique_pages = np.nan
                        n_revisits = np.nan
                        n_updates = np.nan
                        n_autosaves = np.nan
                        n_idle_30s = np.nan
                        total_idle_sec = np.nan
                        n_long_breaks = np.nan
                        click_rate = np.nan
                        log_matched = False

                    pre_video = pre_slide = pre_page_other = pre_forum = pre_course_all = 0
                    pre_days = set()
                    if exact_start is not None:
                        for (edt, ecomp, eev, ectx) in student_course_events.get(em, []):
                            if edt >= exact_start:
                                break
                            pre_course_all += 1
                            pre_days.add(edt.date())
                            if ecomp == "Page" and eev == "Course module viewed":
                                if "[Video]" in ectx:
                                    pre_video += 1
                                elif "[Slide]" in ectx:
                                    pre_slide += 1
                                else:
                                    pre_page_other += 1
                            elif ecomp == "Forum":
                                pre_forum += 1

                    n_pre_days = len(pre_days)
                    if n_pre_days >= 2:
                        sdays = sorted(pre_days)
                        day_span = (sdays[-1] - sdays[0]).days + 1
                        pre_regularity = n_pre_days / max(day_span, 1)
                    else:
                        pre_regularity = 0.0

                    score_10 = (att["score"] / att["max_score"]) * 10.0
                    course_rows.append({
                        "student_id": email_to_pseudo[em],
                        "course_code": code,
                        "quiz_id": qmeta["quiz_id"],
                        "quiz_cmid": int(qmeta["cmid"]),
                        "quiz_title": qmeta["title"],
                        "quiz_type": qmeta["type"],
                        "moodle_attempt_id": att_id,
                        "attempt_number": fin_counter,
                        "is_first_attempt": int(fin_counter == 1),
                        "consented": int(consented),
                        "log_matched": int(log_matched),
                        "started_iso": exact_start.isoformat() if exact_start else None,
                        "completed_iso": exact_end.isoformat() if exact_end else None,
                        "quiz_score": round(score_10, 4),
                        "quiz_max_score": 10.0,
                        "wall_duration_sec": round(float(wall_sec), 1) if pd.notna(wall_sec) else np.nan,
                        "active_duration_sec": round(float(active_sec), 1) if pd.notna(active_sec) else np.nan,
                        "long_session_flag": int(pd.notna(wall_sec) and wall_sec > 3600),
                        "n_clicks_session": n_clicks,
                        "n_page_views": n_page_views,
                        "n_unique_pages": n_unique_pages,
                        "n_questions_revisited": n_revisits,
                        "n_answer_updates": n_updates,
                        "n_autosaves": n_autosaves,
                        "click_rate_per_min": round(float(click_rate), 4) if pd.notna(click_rate) else np.nan,
                        "n_idle_periods_30s": n_idle_30s,
                        "total_idle_seconds": round(float(total_idle_sec), 1) if pd.notna(total_idle_sec) else np.nan,
                        "n_long_breaks_30m": n_long_breaks,
                        "pre_video_views": pre_video,
                        "pre_slide_views": pre_slide,
                        "pre_page_other_views": pre_page_other,
                        "pre_forum_events": pre_forum,
                        "pre_total_course_events": pre_course_all,
                        "pre_active_days": n_pre_days,
                        "pre_study_regularity": round(pre_regularity, 4),
                    })

            c_stats["quizzes"].append({
                "quiz_id": qmeta["quiz_id"],
                "cmid": qmeta["cmid"],
                "title": qmeta["title"],
                "type": qmeta["type"],
                "auto_graded": qmeta["auto_graded"],
                "attempts_exported": q_total,
                "finished": q_fin,
                "graded_finished": q_graded,
                "log_matched": q_matched,
            })

        cdf = pd.DataFrame(course_rows)
        cdf["started_dt"] = pd.to_datetime(cdf["started_iso"])
        cdf = cdf.sort_values(["student_id", "started_dt", "quiz_cmid"]).reset_index(drop=True)
        cdf["session_order_in_course"] = cdf.groupby("student_id").cumcount() + 1

        prior_means = []
        prior_counts = []
        cdf["completed_dt"] = pd.to_datetime(cdf["completed_iso"])
        for idx, row in cdf.iterrows():
            sid = row["student_id"]
            st = row["started_dt"]
            prev = cdf[(cdf["student_id"] == sid) & (cdf["completed_dt"] < st)]
            if len(prev) > 0:
                prior_means.append(float(prev["quiz_score"].mean()))
                prior_counts.append(int(len(prev)))
            else:
                prior_means.append(np.nan)
                prior_counts.append(0)
        cdf["prior_quiz_mean_score"] = np.round(prior_means, 4)
        cdf["n_prior_quizzes"] = prior_counts
        cdf = cdf.drop(columns=["started_dt", "completed_dt"])

        c_stats["unique_students_with_graded_quiz"] = int(cdf["student_id"].nunique())
        c_stats["first_attempt_sessions"] = int((cdf["is_first_attempt"] == 1).sum())
        c_stats["date_min"] = str(cdf["started_iso"].min())
        c_stats["date_max"] = str(cdf["started_iso"].max())
        c_stats["score_mean"] = round(float(cdf["quiz_score"].mean()), 3)
        c_stats["score_sd"] = round(float(cdf["quiz_score"].std()), 3)
        c_stats["score_min"] = round(float(cdf["quiz_score"].min()), 3)
        c_stats["score_max"] = round(float(cdf["quiz_score"].max()), 3)

        flow_report["courses"][code] = c_stats
        all_sessions.append(cdf)

    full_df = pd.concat(all_sessions, ignore_index=True)
    full_df.insert(0, "session_key", [
        f"{r.course_code}_{r.student_id}_cm{r.quiz_cmid}_att{r.attempt_number}"
        for r in full_df.itertuples()
    ])

    out_csv = os.path.join(PROC_DIR, "moodle_all_attempts.csv")
    full_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    first_df = full_df[(full_df["consented"] == 1) & (full_df["log_matched"] == 1) & (full_df["is_first_attempt"] == 1)].copy()
    first_csv = os.path.join(PROC_DIR, "moodle_first_attempts.csv")
    first_df.to_csv(first_csv, index=False, encoding="utf-8-sig")

    flow_report["combined"] = {
        "active_courses": ["INT1319", "MUL13151"],
        "total_enrolled_unique": len(set(course_rosters["INT1319"]) | set(course_rosters["MUL13151"])),
        "overlap_enrolled_INT1319_MUL13151": len(set(course_rosters["INT1319"]) & set(course_rosters["MUL13151"])),
        "total_consented_unique": len(consent_info["INT1319"]["agreed"] | consent_info["MUL13151"]["agreed"]),
        "total_graded_sessions_all_attempts": int(len(full_df)),
        "total_log_matched_sessions_all_attempts": int((full_df["log_matched"] == 1).sum()),
        "total_first_attempt_matched_sessions": int(len(first_df)),
        "unique_students_in_analytic_sample": int(first_df["student_id"].nunique()),
        "overlap_students_active_both_courses": int(
            len(set(first_df[first_df.course_code == "INT1319"].student_id)
                & set(first_df[first_df.course_code == "MUL13151"].student_id))
        ),
        "sessions_with_prior_score_first_attempts": int(first_df["prior_quiz_mean_score"].notna().sum()),
        "sessions_with_prior_score_all_attempts": int(full_df["prior_quiz_mean_score"].notna().sum()),
    }

    with open(os.path.join(PROC_DIR, "sample_flow.json"), "w", encoding="utf-8") as f:
        json.dump(flow_report, f, indent=2, ensure_ascii=False)

    key_rows = []
    for em in sorted_emails:
        key_rows.append({
            "student_id": email_to_pseudo[em],
            "email": em,
            "moodle_user_id": email_to_moodle_uid.get(em, ""),
            "full_name": all_emails[em],
            "in_INT1319": int(em in course_rosters["INT1319"]),
            "in_MUL13151": int(em in course_rosters["MUL13151"]),
        })
    pd.DataFrame(key_rows).to_csv(
        os.path.join(PRIV_DIR, "id_mapping.csv"),
        index=False, encoding="utf-8-sig"
    )

    print("Data preparation complete.")
    print(json.dumps(flow_report["combined"], indent=2, ensure_ascii=False))
    for code in ["INT1319", "MUL13151"]:
        c = flow_report["courses"][code]
        print(f"\n--- {code} ({c['course_name']}) ---")
        print(f"  Enrolled={c['enrolled_students']}, Consented={c['consented_students']}, ActiveStudents={c['unique_students_with_graded_quiz']}")
        print(f"  GradedFinished={c['graded_finished_attempts']}, LogMatched={c['log_matched_attempts']}, FirstAttempts={c['first_attempt_sessions']}")
        print(f"  DateRange={c['date_min']} -> {c['date_max']} | Score M={c['score_mean']} SD={c['score_sd']} [{c['score_min']}, {c['score_max']}]")


if __name__ == "__main__":
    main()
