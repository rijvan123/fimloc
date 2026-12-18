# FIMLoc — Forensic-Integrity-Aware Multimodal Learning Framework for Robust Detection and Evidence
# Localization of Obfuscated and Polymorphic Malware (International Journal of Machine Learning and Cybernetics)
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240,
# Andhra Pradesh, India (rijvan.beg@gmail.com) · Licence: MIT · https://github.com/rijvan123/fimloc
"""S5 job runner: one combined, ordered queue of D1 and D2 jobs; each job runs in its own process (memory returns to the
system after every job); a claim file per job lets several runners share the queue; high-memory (tree) jobs hold a
global lock so only one runs at a time. Usage: python -I s5_runner.py <worker id>"""
import sys, os, json, subprocess, fcntl, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from fimloc import s5lib as S
BASE = os.environ.get("FIMLOC_WORK", "work"); PY = sys.executable
TREES = {"lgbm", "xgb", "late", "stack", "transfer"}
d1 = [json.loads(l) for l in open(f"{BASE}/scripts/jobs_d1.jsonl")]; d2 = [json.loads(l) for l in open(f"{BASE}/scripts/jobs_d2.jsonl")]
main = [("D1", j) for j in d1 if j["protocol"] == "temporal" and not j["tag"].startswith(("sweep_", "temporal_abl_"))]
abl = [("D1", j) for j in d1 if j["tag"].startswith("temporal_abl_")]
other = [("D1", j) for j in d1 if j["protocol"] in ("variant", "masked")]
sweep = [("D1", j) for j in d1 if j["tag"].startswith("sweep_")]
Q = main + [("D2", j) for j in d2 if j["seed"] <= 2] + abl + [("D2", j) for j in d2 if j["seed"] > 2] + other + sweep
os.makedirs(f"{BASE}/results/claims", exist_ok=True)
def lock_nb():
    f = open(f"{BASE}/heavy.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
    except BlockingIOError:
        f.close(); return None


while True:
    pending = 0
    for ds, j in Q:
        out = f"{BASE}/results/{ds}"
        if os.path.exists(f"{out}/res_{j['tag']}.json"):
            continue
        pending += 1
        heavy = j["method"] in TREES; hv = None
        if heavy:
            hv = lock_nb()
            if hv is None:
                continue          # another runner holds the high-memory slot: take a light job instead
        try:
            os.close(os.open(f"{BASE}/results/claims/{j['tag']}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            if hv: hv.close()
            continue
        S.job_gate(7.0 if heavy else 3.0, heavy=False)
        try:
            jf = f"/tmp/job_{j['tag']}.jsonl"; open(jf, "w").write(json.dumps(j) + "\n")
            script = "s5_d1.py" if ds == "D1" else "s5_d2.py"
            with open(f"{BASE}/logs/runner_{ds}.log", "a") as lg:
                subprocess.run([PY, "-I", f"{BASE}/scripts/{script}", f"{BASE}/code", f"{BASE}/cache", out, jf], stdout=lg, stderr=subprocess.DEVNULL,
                               env={**os.environ, "FIMLOC_NOGATE": "1"})
            if not os.path.exists(f"{out}/res_{j['tag']}.json"):
                os.remove(f"{BASE}/results/claims/{j['tag']}"); print("failed", j["tag"], flush=True); time.sleep(30)
        finally:
            if hv: hv.close()
        break                     # restart the scan from the top after every job (priority order)
    if pending == 0:
        break
    time.sleep(5)
