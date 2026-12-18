"""Create pseudonymised copies of the 23 raw Moodle exports in data/raw_anonymized/.

Replaces student/staff names with S001-S391 (or STAFF_01...), replaces email addresses
with s001@anon.local, and removes IP addresses from course log exports while preserving
all timestamps, event descriptions, attempt IDs, grades, and consent responses.
"""
import csv
import os
import re

import pandas as pd

from config import PRIV_DIR, RAW_DIR, ROOT

ANON_RAW_DIR = os.path.join(ROOT, "data", "raw_anonymized")
RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
RE_REAL_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?:ptit\.edu\.vn|example\.com|email\.com|gmail\.com)", re.I)


def main():
    key_df = pd.read_csv(os.path.join(PRIV_DIR, "id_mapping.csv"))
    email_to_sid = dict(zip(key_df["email"].str.strip().str.lower(), key_df["student_id"]))
    name_to_sid = dict(zip(key_df["full_name"].str.strip(), key_df["student_id"]))
    staff_map = {}

    def map_name(name):
        s = (name or "").strip()
        if not s or s == "-":
            return s
        if s in name_to_sid:
            return name_to_sid[s]
        if s not in staff_map:
            staff_map[s] = f"STAFF_{len(staff_map) + 1:02d}"
        return staff_map[s]

    total_files = 0
    for course in ("INT1319", "MUL13151"):
        src_dir = os.path.join(RAW_DIR, course)
        dst_dir = os.path.join(ANON_RAW_DIR, course)
        os.makedirs(dst_dir, exist_ok=True)
        for fn in sorted(os.listdir(src_dir)):
            if not fn.endswith(".csv"):
                continue
            src_p = os.path.join(src_dir, fn)
            dst_p = os.path.join(dst_dir, fn)
            with open(src_p, encoding="utf-8-sig", newline="") as fin:
                reader = csv.DictReader(fin)
                fields = list(reader.fieldnames or [])
                out_fields = [c for c in fields if c != "IP address"]
                with open(dst_p, "w", encoding="utf-8-sig", newline="") as fout:
                    writer = csv.DictWriter(fout, fieldnames=out_fields)
                    writer.writeheader()
                    for row in reader:
                        out = {k: row[k] for k in out_fields}
                        if "Email address" in out:
                            em = (out["Email address"] or "").strip().lower()
                            if em in email_to_sid:
                                sid = email_to_sid[em]
                                out["Email address"] = f"{sid.lower()}@anon.local"
                                if "First name" in out:
                                    out["First name"] = sid
                                if "Last name" in out:
                                    out["Last name"] = ""
                            elif "@" in em:
                                sid = map_name(em)
                                out["Email address"] = f"{sid.lower()}@anon.local"
                                if "First name" in out:
                                    out["First name"] = sid
                                if "Last name" in out:
                                    out["Last name"] = ""
                        if "User full name" in out:
                            out["User full name"] = map_name(out["User full name"])
                        if "Affected user" in out:
                            out["Affected user"] = map_name(out["Affected user"])
                        writer.writerow(out)
            total_files += 1

    real_names = [
        str(n).strip()
        for n in key_df["full_name"].dropna().unique()
        if len(str(n).strip()) >= 6 and not str(n).strip().startswith("Student ")
    ]
    leaks = {"ipv4": 0, "real_email": 0, "real_name": 0}
    for dirpath, _, filenames in os.walk(ANON_RAW_DIR):
        for fn in filenames:
            txt = open(os.path.join(dirpath, fn), encoding="utf-8-sig").read()
            if RE_IPV4.search(txt):
                leaks["ipv4"] += 1
            if RE_REAL_EMAIL.search(txt):
                leaks["real_email"] += 1
            for nm in real_names:
                if nm in txt:
                    leaks["real_name"] += 1
                    print("NAME LEAK:", fn, nm)
                    break

    print(f"Anonymised {total_files} raw CSV files -> {ANON_RAW_DIR}")
    print(f"Staff accounts mapped: {len(staff_map)} | PII scan leaks: {leaks}")
    if any(v > 0 for v in leaks.values()):
        raise SystemExit("PII leak detected; aborting.")


if __name__ == "__main__":
    main()
