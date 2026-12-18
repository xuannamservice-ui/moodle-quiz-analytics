"""Local HTTP server for inspecting Moodle quiz data and analysis outputs."""
import argparse
import csv
import json
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from config import DASH_DIR, OUT_FIGS, OUT_MAIN, OUT_SENS, OUT_VER, PROC_DIR


def load_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


SESSIONS_CACHE = None


def get_sessions():
    global SESSIONS_CACHE
    if SESSIONS_CACHE is None:
        with open(os.path.join(PROC_DIR, "moodle_first_attempts.csv"), encoding="utf-8-sig", newline="") as f:
            SESSIONS_CACHE = list(csv.DictReader(f))
    return SESSIONS_CACHE


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path, content_type):
        if not os.path.exists(path):
            self.send_error(404)
            return
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_file(os.path.join(DASH_DIR, "index.html"), "text/html; charset=utf-8")
            return

        if path == "/api/overview":
            self._send_json({
                "flow": load_json(os.path.join(PROC_DIR, "sample_flow.json")),
                "real_analysis": load_json(os.path.join(OUT_MAIN, "summary.json")),
                "real_sensitivity": load_json(os.path.join(OUT_SENS, "sensitivity.json")),
                "audit_report": load_json(os.path.join(OUT_VER, "data_checks.json")),
                "sha256_manifest": load_json(os.path.join(OUT_VER, "sha256_manifest.json")),
                "deep_progress": load_json(os.path.join(OUT_VER, "resampling_progress.json")),
                "deep_results": load_json(os.path.join(OUT_VER, "resampling_results.json")),
                "figures": sorted([f for f in os.listdir(OUT_FIGS) if f.endswith(".png")]) if os.path.exists(OUT_FIGS) else [],
            })
            return

        if path == "/api/deep_status":
            self._send_json({
                "deep_progress": load_json(os.path.join(OUT_VER, "resampling_progress.json")),
                "deep_results": load_json(os.path.join(OUT_VER, "resampling_results.json")),
            })
            return

        if path == "/api/sessions":
            rows = get_sessions()
            course = qs.get("course", ["ALL"])[0]
            quiz = qs.get("quiz", ["ALL"])[0]
            student = qs.get("student", [""])[0].strip().upper()
            limit = int(qs.get("limit", ["150"])[0])

            filtered = [
                r for r in rows
                if (course == "ALL" or r["course_code"] == course)
                and (quiz == "ALL" or r["quiz_id"] == quiz)
                and (not student or student in r["student_id"].upper())
            ]
            scatter = [
                {
                    "student_id": r["student_id"],
                    "course_code": r["course_code"],
                    "quiz_id": r["quiz_id"],
                    "quiz_score": float(r["quiz_score"]),
                    "n_clicks_session": float(r["n_clicks_session"]),
                    "n_questions_revisited": float(r["n_questions_revisited"]),
                    "click_rate_per_min": float(r["click_rate_per_min"]),
                    "total_idle_seconds": float(r["total_idle_seconds"]),
                    "active_duration_sec": float(r["active_duration_sec"]),
                    "pre_video_views": float(r["pre_video_views"]),
                    "pre_slide_views": float(r["pre_slide_views"]),
                    "pre_active_days": float(r["pre_active_days"]),
                }
                for r in filtered
            ]
            self._send_json({"total_matched": len(filtered), "rows": filtered[:limit], "scatter": scatter})
            return

        if path.startswith("/figures/"):
            self._send_file(os.path.join(OUT_FIGS, os.path.basename(path)), "image/png")
            return

        self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard running at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
