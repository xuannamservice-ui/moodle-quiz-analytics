"""Path configuration for the Moodle quiz analytics scripts."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT, "data")
_RAW_ORIG = os.path.join(DATA_DIR, "raw")
RAW_ANON_DIR = os.path.join(DATA_DIR, "raw_anonymized")
RAW_DIR = _RAW_ORIG if os.path.exists(os.path.join(_RAW_ORIG, "INT1319")) else RAW_ANON_DIR
PROC_DIR = os.path.join(DATA_DIR, "processed")

SCRIPTS_DIR = os.path.join(ROOT, "scripts")

RESULTS_DIR = os.path.join(ROOT, "results")
OUT_MAIN = os.path.join(RESULTS_DIR, "main")
OUT_SENS = os.path.join(RESULTS_DIR, "sensitivity")
OUT_VER = os.path.join(RESULTS_DIR, "verification")
OUT_FIGS = os.path.join(RESULTS_DIR, "figures")

DASH_DIR = os.path.join(ROOT, "dashboard")
PRIV_DIR = os.path.join(ROOT, "private")

COURSE_RAW_DIR = {
    "INT1319": os.path.join(RAW_DIR, "INT1319"),
    "MUL13151": os.path.join(RAW_DIR, "MUL13151"),
}


def raw_file(course_code, filename):
    return os.path.join(COURSE_RAW_DIR[course_code], filename)


def ensure_dirs():
    for d in (PROC_DIR, OUT_MAIN, OUT_SENS, OUT_VER, OUT_FIGS, PRIV_DIR):
        os.makedirs(d, exist_ok=True)
