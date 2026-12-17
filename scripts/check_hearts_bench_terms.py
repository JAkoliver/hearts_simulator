"""Check the terms Bruno Tourwé agreed to for publishing our ports of his bots.

Terms (third_party/hearts_bench_ports/README.md, "Permission and terms"):
1. The ports stay in third_party/hearts_bench_ports/ with his MIT licence
   file unchanged.
2. The ports README links his repository and gives the pinned commit, the
   file map, the deadline difference and the fidelity check.
3. NOTICE.md credits him.
4. Every doc that names the bots calls them our ports, links his
   repository, says they are not affiliated with or endorsed by him, that
   any bugs are ours, and that results are our measurements.
5. Every doc that names search-bot says its figures are not directly
   comparable with his (our port has no 900 ms deadline).

Run before merging mixed-field-ports and before every push:
    python scripts/check_hearts_bench_terms.py
Exit 0 = all terms hold; exit 1 = a list of what is missing.
"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORTS = ROOT / "third_party" / "hearts_bench_ports"
REPO_URL = "github.com/brunotourwe/hearts-bench-findings"
COMMIT = "67b285e"
# md5 of LICENSE in hearts-bench-findings at 67b285e (LF line endings).
LICENSE_MD5 = "e20165b6cef2ef408a3396e72e1ade8c"

# Docs about his real bench (we ran his code, not our ports), already public.
EXEMPT_DOCS = {
    "docs/external_moon_check_bruno_bench.md",
    "equity_data/bruno_bench/PLAN.md",
}
# Port files that are not his code: V8/fdlibm maths, build glue.
NOT_HIS_CODE = {"v8math.py", "CMakeLists.txt"}

BOTS = re.compile(r"rules-bot|search-bot|moon-attacker", re.I)
DOC_PHRASES = {
    "calls them our ports": r"our ports? of",
    "links his repository": re.escape(REPO_URL),
    "says not affiliated or endorsed": r"not affiliated with or endorsed by",
    "says any bugs are ours": r"bugs are ours|error in the port is ours",
    "says results are our measurements": r"our measurements",
}
SEARCH_PHRASE = r"not directly comparable"


def norm(text):
    return re.sub(r"\s+", " ", text)


def read(path):
    return path.read_text(encoding="utf-8")


def tracked_md():
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return sorted(set(out.split()))


def main():
    fails = []
    if not PORTS.is_dir():
        print("ports folder absent; checking docs only")
    else:
        lic = (PORTS / "LICENSE").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.md5(lic).hexdigest() != LICENSE_MD5:
            fails.append("term 1: LICENSE differs from his file at " + COMMIT)
        readme = norm(read(PORTS / "README.md"))
        for what, pat in {
            "links his repository": re.escape(REPO_URL),
            "pins the commit": COMMIT,
            "has the file map": r"\| port \| original",
            "states the deadline difference": r"deadline is not ported",
            "has the fidelity check": r"Fidelity check",
            "says not affiliated or endorsed": r"Not affiliated with or endorsed by",
            "has the comparability note": SEARCH_PHRASE,
            "records his permission": r"issuecomment-7775020383",
        }.items():
            if not re.search(pat, readme, re.I):
                fails.append(f"term 2: ports README no longer {what}")
        for f in sorted(PORTS.rglob("*")):
            if (f.suffix in {".py", ".cpp"} and f.name not in NOT_HIS_CODE
                    and "build" not in f.parts and "__pycache__" not in f.parts):
                head = norm(read(f)[:1500])
                if "Bruno Tourwé" not in head or "MIT" not in head:
                    fails.append(f"term 1: {f.relative_to(ROOT).as_posix()} "
                                 "header lacks his credit or MIT")

    notice = norm(read(ROOT / "NOTICE.md"))
    if not ("third_party/hearts_bench_ports" in notice
            and "Bruno Tourwé" in notice and "MIT" in notice):
        fails.append("term 3: NOTICE.md entry for the ports is missing")

    for rel in tracked_md():
        if rel in EXEMPT_DOCS or rel.startswith("third_party/hearts_bench_ports/"):
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        text = norm(read(p))
        if not BOTS.search(text):
            continue
        for what, pat in DOC_PHRASES.items():
            if not re.search(pat, text, re.I):
                fails.append(f"term 4: {rel} names the bots but never {what}")
        if re.search(r"search-bot", text, re.I) and not re.search(SEARCH_PHRASE, text, re.I):
            fails.append(f"term 5: {rel} names search-bot without the "
                         "'not directly comparable' note")

    if fails:
        print("HEARTS-BENCH TERMS: FAIL")
        for f in fails:
            print("  -", f)
        return 1
    print("HEARTS-BENCH TERMS: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
