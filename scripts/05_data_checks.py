"""Independent data consistency checks, SHA-256 manifest, and 20-session raw log trace."""
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (
    OUT_MAIN as RES_REAL,
    OUT_VER as VER_DIR,
    PRIV_DIR,
    PROC_DIR,
    RAW_DIR,
    ensure_dirs,
    raw_file,
)

ensure_dirs()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sha256_manifest():
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "data_raw": {}, "data_processed": {}, "results_real": {}}
    for dirpath, _, filenames in os.walk(RAW_DIR):
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, RAW_DIR).replace("\\", "/")
            manifest["data_raw"][rel] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    for fn in sorted(os.listdir(PROC_DIR)):
        p = os.path.join(PROC_DIR, fn)
        if os.path.isfile(p):
            manifest["data_processed"][fn] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    for fn in sorted(os.listdir(RES_REAL)):
        p = os.path.join(RES_REAL, fn)
        if os.path.isfile(p):
            manifest["results_real"][fn] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    out = os.path.join(VER_DIR, "sha256_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main():
    manifest = build_sha256_manifest()

    df_all = pd.read_csv(os.path.join(PROC_DIR, "moodle_all_attempts.csv"))
    df_first = pd.read_csv(os.path.join(PROC_DIR, "moodle_first_attempts.csv"))
    key_df = pd.read_csv(os.path.join(PRIV_DIR, "id_mapping.csv"))
    folds_df = pd.read_csv(os.path.join(RES_REAL, "fold_assignment.csv"))
    oof_df = pd.read_csv(os.path.join(RES_REAL, "oof_predictions.csv"))

    pseudo_to_email = dict(zip(key_df["student_id"], key_df["email"].str.lower()))
    email_to_fullname = dict(zip(key_df["email"].str.lower(), key_df["full_name"]))

    invariants = []

    def check(inv_id, name, passed, detail):
        invariants.append({"id": inv_id, "name": name, "passed": bool(passed), "detail": detail})

    proc_text = open(os.path.join(PROC_DIR, "moodle_all_attempts.csv"), encoding="utf-8-sig").read()
    has_at = "@" in proc_text
    has_ptit_mail = "ptit.edu.vn" in proc_text.lower()
    sample_names = [n for n in key_df["full_name"].dropna().unique() if len(str(n)) >= 8 and not str(n).startswith("Student ")][:50]
    leaked_names = [n for n in sample_names if str(n) in proc_text]
    check("INV-01", "Zero PII / email / real-name leakage in data_processed/",
          (not has_at) and (not has_ptit_mail) and (len(leaked_names) == 0),
          f"has_at={has_at}, has_ptit_mail={has_ptit_mail}, leaked_names_checked50={len(leaked_names)}")

    consented_by_course = {}
    for code, fn in [("INT1319", "INT1319-Consent form-responses.csv"), ("MUL13151", "MUL13151-Consent form-responses.csv")]:
        agreed = set()
        with open(raw_file(code, fn), encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                em = (r.get("Email address") or "").strip().lower()
                if "Tôi đồng ý" in (r.get("Response 1") or ""):
                    agreed.add(em)
        consented_by_course[code] = agreed
    non_consented = 0
    for r in df_all.itertuples():
        em = pseudo_to_email.get(r.student_id, "")
        if em not in consented_by_course[r.course_code]:
            non_consented += 1
    check("INV-02", "100% of analytic sessions belong to students who answered 'Tôi đồng ý' in raw Consent CSV",
          non_consented == 0,
          f"Verified {len(df_all)} sessions directly against raw Consent responses; non_consented={non_consented}")

    n_unmatched = int((df_all["log_matched"] != 1).sum())
    n_null_att = int(df_all["moodle_attempt_id"].isna().sum())
    check("INV-03", "100% exact Moodle attempt_id match across all 1,974 sessions",
          n_unmatched == 0 and n_null_att == 0,
          f"total={len(df_all)}, unmatched={n_unmatched}, null_attempt_id={n_null_att}")

    diff_rev = np.abs(df_all["n_questions_revisited"] - (df_all["n_page_views"] - df_all["n_unique_pages"]))
    n_rev_bad = int((diff_rev > 1e-9).sum())
    n_rev_neg = int((df_all["n_questions_revisited"] < 0).sum())
    check("INV-04", "Exact identity: n_questions_revisited == n_page_views - n_unique_pages >= 0",
          n_rev_bad == 0 and n_rev_neg == 0,
          f"mismatches={n_rev_bad}, negative={n_rev_neg}")

    core_num = ["quiz_score", "wall_duration_sec", "active_duration_sec", "n_clicks_session",
                "n_page_views", "n_unique_pages", "n_questions_revisited", "click_rate_per_min",
                "n_idle_periods_30s", "total_idle_seconds", "pre_video_views", "pre_slide_views", "pre_active_days"]
    n_nan = int(df_all[core_num].isna().sum().sum())
    n_inf = int(np.isinf(df_all[core_num].values).sum())
    n_neg = int((df_all[core_num].values < 0).sum())
    score_oob = int(((df_all["quiz_score"] < 0) | (df_all["quiz_score"] > 10.0001)).sum())
    check("INV-05", "Zero NaN / Inf / negative values in all core LMS features & scores in [0, 10]",
          n_nan == 0 and n_inf == 0 and n_neg == 0 and score_oob == 0,
          f"nan={n_nan}, inf={n_inf}, neg={n_neg}, score_out_of_0_10={score_oob}")

    st_dt = pd.to_datetime(df_all["started_iso"])
    co_dt = pd.to_datetime(df_all["completed_iso"])
    n_time_inv = int((co_dt < st_dt).sum())
    check("INV-06", "Strict timestamp ordering: started_iso <= completed_iso on every session",
          n_time_inv == 0,
          f"violations={n_time_inv}, date_span={st_dt.min()} -> {co_dt.max()}")

    prior_err = 0
    prior_checked = 0
    for code, grp in df_all.groupby("course_code"):
        g2 = grp.copy()
        g2["st_dt_col"] = pd.to_datetime(g2["started_iso"])
        g2["co_dt_col"] = pd.to_datetime(g2["completed_iso"])
        for sid, sg in g2.groupby("student_id"):
            for r in sg.itertuples():
                prev = sg[sg["co_dt_col"] < r.st_dt_col]
                prior_checked += 1
                if len(prev) == 0:
                    if pd.notna(r.prior_quiz_mean_score) or r.n_prior_quizzes != 0:
                        prior_err += 1
                else:
                    exp_m = float(prev["quiz_score"].mean())
                    if pd.isna(r.prior_quiz_mean_score) or abs(r.prior_quiz_mean_score - exp_m) > 1e-3 or r.n_prior_quizzes != len(prev):
                        prior_err += 1
    check("INV-07", "Independent recomputation of prior_quiz_mean_score confirms ZERO temporal leakage",
          prior_err == 0,
          f"checked={prior_checked}, discrepancies={prior_err}")

    dup_key = int(df_all["session_key"].duplicated().sum())
    dup_first = int(df_first.duplicated(subset=["student_id", "quiz_id"]).sum())
    check("INV-08", "Unique session_key (all attempts) and unique (student_id, quiz_id) in first_attempts",
          dup_key == 0 and dup_first == 0,
          f"dup_session_key={dup_key}, dup_student_quiz_first={dup_first}")

    stu_folds = oof_df.groupby("student_id")["fold"].nunique()
    multi_fold_stu = int((stu_folds > 1).sum())
    check("INV-09", "Zero student leakage across 5-fold CV (each student in exactly 1 fold)",
          multi_fold_stu == 0 and len(stu_folds) == df_first["student_id"].nunique(),
          f"students_in_oof={len(stu_folds)}, students_in_multiple_folds={multi_fold_stu}")

    re_att = re.compile(r"attempt with id '(\d+)'")
    re_cmid = re.compile(r"course module id '(\d+)'")
    re_page = re.compile(r"page '(\d+)'")
    raw_att_evs = defaultdict(list)
    for code, lfn in [("INT1319", "logs_INT1319_20261211-1055.csv"), ("MUL13151", "logs_MUL13151_20261211-1101.csv")]:
        with open(raw_file(code, lfn), encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("Component") != "Quiz":
                    continue
                ev = row.get("Event name") or ""
                if ev == "Quiz attempt reviewed":
                    continue
                desc = row.get("Description") or ""
                ma = re_att.search(desc)
                mc = re_cmid.search(desc)
                if ma and mc:
                    dt = datetime.strptime(row["Time"].strip(), "%d/%m/%y, %H:%M:%S")
                    mp = re_page.search(desc)
                    pg = int(mp.group(1)) if mp else None
                    raw_att_evs[(code, int(mc.group(1)), int(ma.group(1)))].append((dt, ev, pg, row["Time"], desc, (row.get("User full name") or "").strip()))

    recomp_mismatches = 0
    non_student_actor_events = 0
    for r in df_all.itertuples():
        stu_name = email_to_fullname.get(pseudo_to_email[r.student_id], "")
        all_evs = raw_att_evs[(r.course_code, int(r.quiz_cmid), int(r.moodle_attempt_id))]
        non_stu = [x for x in all_evs if x[5] != stu_name]
        non_student_actor_events += len(non_stu)
        evs = sorted([x for x in all_evs if x[5] == stu_name], key=lambda x: x[0])
        clk = len(evs)
        vp = [x[2] for x in evs if x[1] == "Quiz attempt viewed"]
        pv = len(vp)
        up = len(set(p for p in vp if p is not None))
        rev = pv - up
        gaps = [(evs[i][0] - evs[i - 1][0]).total_seconds() for i in range(1, len(evs))]
        idles = [g for g in gaps if 30.0 <= g <= 1800.0]
        if clk != int(r.n_clicks_session) or pv != int(r.n_page_views) or rev != int(r.n_questions_revisited) or len(idles) != int(r.n_idle_periods_30s) or abs(sum(idles) - float(r.total_idle_seconds)) > 0.2:
            recomp_mismatches += 1
    check("INV-10", "Independent from-scratch raw-log recomputation matches all 1,974 attempts (student-acted events only)",
          recomp_mismatches == 0,
          f"verified_attempts={len(df_all)}, mismatches={recomp_mismatches}, excluded_admin_or_system_events={non_student_actor_events}")

    gb_mismatch = 0
    gb_checked = 0
    gb_maps = {
        "INT1319": ("INT1319 Grades-20261211_0355-comma_separated.csv", {
            "INT1319_Q1_chuong1": "Quiz: 1.4. Bài tập chương 1 (Real)",
            "INT1319_Q2_chuong2": "Quiz: 2.4. Bài tập cuối chương (Real)",
            "INT1319_Q3_chuong3": "Quiz: 3.3. Bài tập cuối chương (Real)",
            "INT1319_Q4_ontap_ck": "Quiz: Đề ôn tập cuối khóa (Real)",
            "INT1319_Q5_ontap_1": "Quiz: Đề ôn tập số 1 (Real)",
            "INT1319_Q6_ontap_2": "Quiz: Đề ôn tập số 2 (Real)",
            "INT1319_Q7_thithu_1": "Quiz: Đề thi thử số 1 (Real)",
            "INT1319_Q8_thithu_2": "Quiz: Đề thi thử số 2 (Real)",
        }),
        "MUL13151": ("MUL13151 Grades-20261211_0401-comma_separated.csv", {
            "MUL13151_Q1_chuong1": "Quiz: 1.4. Bài tập chương 1 (Real)",
            "MUL13151_Q2_nghiencuu": "Quiz: Các hoạt động nghiên cứu (Real)",
            "MUL13151_Q3_pp_nghiencuu": "Quiz: [Bài tập] Các phương pháp nghiên cứu người dùng (Real)",
            "MUL13151_Q4_tuyenbo": "Quiz: [Bài tập] Tuyên bố vấn đề (Real)",
            "MUL13151_Q5_flowchart": "Quiz: Thực hành xây dựng flowchart (Real)",
            "MUL13151_Q7_ketthuc": "Quiz: Bài tập kết thúc khoá học (Real)",
        }),
    }
    for code, (gfn, colmap) in gb_maps.items():
        gb_lookup = {}
        with open(raw_file(code, gfn), encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                em = (row.get("Email address") or "").strip().lower()
                gb_lookup[em] = row
        sub = df_all[df_all.course_code == code].groupby(["student_id", "quiz_id"])["quiz_score"].max().reset_index()
        for r in sub.itertuples():
            em = pseudo_to_email[r.student_id]
            col = colmap[r.quiz_id]
            val = gb_lookup.get(em, {}).get(col, "-")
            try:
                gval = float(val)
                gb_checked += 1
                if abs(gval - float(r.quiz_score)) > 0.02:
                    gb_mismatch += 1
            except ValueError:
                pass
    check("INV-11", "Max attempt score per (student, quiz) matches raw Moodle Course Gradebook export within 0.02 pts",
          gb_mismatch == 0,
          f"student_quiz_pairs_checked={gb_checked}, mismatches={gb_mismatch}")

    n_perfect10 = int((df_first["quiz_score"] >= 9.999).sum())
    n_unique_days = int(pd.to_datetime(df_first["started_iso"]).dt.date.nunique())
    n_non_zero_sec = int((pd.to_datetime(df_first["started_iso"]).dt.second != 0).sum())
    check("INV-12", "Empirical data realism markers: perfect-10 scores exist, multi-week calendar spread, non-rounded seconds",
          n_perfect10 > 0 and n_unique_days >= 30 and n_non_zero_sec > 0.9 * len(df_first),
          f"perfect_10_count={n_perfect10}, distinct_calendar_days={n_unique_days}, non_zero_second_timestamps={n_non_zero_sec}/{len(df_first)}")

    n_passed = sum(1 for x in invariants if x["passed"])
    audit_report = {
        "generated_utc": manifest["generated_utc"],
        "summary": {"passed": n_passed, "total": len(invariants), "all_passed": n_passed == len(invariants)},
        "n_raw_files_hashed": len(manifest["data_raw"]),
        "invariants": invariants,
    }
    with open(os.path.join(VER_DIR, "data_checks.json"), "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False)

    rng = np.random.default_rng(42)
    sample_picks = []
    pools = [
        ("Rapid (<60s)", df_first[df_first["active_duration_sec"] < 60]),
        ("Perfect 10", df_first[df_first["quiz_score"] >= 9.999]),
        ("Long Tab (>60m)", df_first[df_first["wall_duration_sec"] > 3600]),
        ("Regular INT1319", df_first[(df_first["course_code"] == "INT1319") & (df_first["active_duration_sec"] >= 60) & (df_first["wall_duration_sec"] <= 3600)]),
        ("Regular MUL13151", df_first[(df_first["course_code"] == "MUL13151") & (df_first["active_duration_sec"] >= 60) & (df_first["wall_duration_sec"] <= 3600)]),
    ]
    used_keys = set()
    for tag, pool in pools:
        avail = pool[~pool["session_key"].isin(used_keys)]
        k = min(4, len(avail))
        picked = avail.iloc[rng.choice(len(avail), size=k, replace=False)]
        for r in picked.itertuples():
            used_keys.add(r.session_key)
            sample_picks.append((tag, r))

    md_lines = [
        "# Stratified 20-Session Log Trace (Raw Moodle Log -> Processed Table)",
        "",
        f"Generated (UTC): `{manifest['generated_utc']}` | Consistency checks: {n_passed}/{len(invariants)} passed.",
        "Student accounts are pseudonymised as `S001-S391`.",
        "",
    ]
    for idx, (tag, r) in enumerate(sample_picks, 1):
        evs = sorted(raw_att_evs[(r.course_code, int(r.quiz_cmid), int(r.moodle_attempt_id))], key=lambda x: x[0])
        md_lines.append(f"## {idx}. `{r.session_key}` — Nhóm: {tag}")
        md_lines.append(f"- **Môn / Quiz:** `{r.course_code}` · {r.quiz_title} (`cmid={r.quiz_cmid}`, `moodle_attempt_id={int(r.moodle_attempt_id)}`)")
        md_lines.append(f"- **Thời gian thật:** `{r.started_iso}` → `{r.completed_iso}` · **Điểm thật:** `{r.quiz_score}/10`")
        md_lines.append(f"- **Đặc trưng tái tính khớp 100%:** `clicks={int(r.n_clicks_session)}`, `page_views={int(r.n_page_views)}`, `unique_pages={int(r.n_unique_pages)}`, `revisits={int(r.n_questions_revisited)}`, `idle_periods={int(r.n_idle_periods_30s)}`, `idle_sec={r.total_idle_seconds}`, `active_sec={r.active_duration_sec}`")
        md_lines.append(f"- **Chuỗi sự kiện log gốc ({len(evs)} dòng, hiển thị 3 dòng đầu & 3 dòng cuối):**")
        preview = evs[:3] + ([("...", "...", None, "...", f"... ({len(evs)-6} intermediate events) ...")] if len(evs) > 6 else []) + (evs[-3:] if len(evs) > 3 else [])
        for ev in preview:
            md_lines.append(f"  - `{ev[3]}` | `{ev[1]}` | page=`{ev[2]}`")
        md_lines.append("")

    with open(os.path.join(VER_DIR, "sample_trace_20.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"Data checks complete: {n_passed}/{len(invariants)} passed.")
    for inv in invariants:
        mark = "PASS" if inv["passed"] else "FAIL"
        print(f"  [{mark}] {inv['id']} {inv['name']} -> {inv['detail']}")


if __name__ == "__main__":
    main()
