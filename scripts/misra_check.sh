#!/usr/bin/env bash
# MISRA C:2012 check (cppcheck addon) over the whole tree.
#
# Usage: scripts/misra_check.sh [build-dir-with-compile_commands.json]
# Default build dir: build-pi (regenerated with
# -DCMAKE_EXPORT_COMPILE_COMMANDS=ON if missing). A host build dir
# works too, as long as all targets you care about were configured.
#
# Output: test-out/misra/report.xml (raw cppcheck XML) and
# test-out/misra/summary.txt (counts by rule, detcore vs app split).
# Requires cppcheck >= 2.7 with the MISRA addon:
#   Debian/Ubuntu: apt install cppcheck
#   macOS:         brew install cppcheck
#
# Exit code is always 0 (findings are reported, not gated); wire a
# threshold check in CI on top of summary.txt if desired, e.g. fail
# when the detcore count is non-zero.
set -uo pipefail

cd "$(dirname "$0")/.."
BUILD_DIR="${1:-build-pi}"
OUT="test-out/misra"
mkdir -p "$OUT"

if ! command -v cppcheck >/dev/null 2>&1; then
    echo "error: cppcheck not found - install it (apt install cppcheck / brew install cppcheck)" >&2
    exit 1
fi

if [ ! -f "$BUILD_DIR/compile_commands.json" ]; then
    echo "generating $BUILD_DIR/compile_commands.json ..." >&2
    cmake -S . -B "$BUILD_DIR" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >/dev/null || {
        echo "error: cmake configure failed" >&2
        exit 1
    }
fi

ADDON="$(find /usr/lib /usr/local/lib /opt/homebrew -name misra.py -path '*cppcheck*' 2>/dev/null | head -n 1)"
if [ -z "$ADDON" ]; then
    ADDON="misra"
fi

cppcheck --project="$BUILD_DIR/compile_commands.json" \
    --addon="$ADDON" \
    --enable=all \
    --inline-suppr \
    --suppress=missingIncludeSystem \
    --suppress=missingInclude \
    --xml-version=2 \
    --output-file="$OUT/report.xml" \
    2>"$OUT/cppcheck.log"

python3 - "$OUT/report.xml" > "$OUT/summary.txt" <<'PYEOF'
import sys
import xml.etree.ElementTree as ET
from collections import Counter

path = sys.argv[1]
errs = ET.parse(path).getroot().findall(".//error")
misra = [e for e in errs if (e.get("id") or "").startswith("misra-c2012")]
other = [e for e in errs if not (e.get("id") or "").startswith("misra")]

def loc(e):
    l = e.find("location")
    if l is None:
        return "?", "?"
    return l.get("file"), l.get("line")

DETCORE = ("image.c", "motion.c", "tracker.c",
           "nanodet_decode.c", "yolo26_decode.c")

def is_detcore(e):
    f, _ = loc(e)
    return any(f.endswith("/" + d) for d in DETCORE)

print(f"MISRA C:2012 findings: {len(misra)} "
      f"(detcore: {sum(1 for e in misra if is_detcore(e))}, "
      f"app/boundary: {sum(1 for e in misra if not is_detcore(e))})")
print(f"Other cppcheck findings: {len(other)}")
print()
print("By rule (total | detcore | app):")
for rule, total in Counter(e.get("id") for e in misra).most_common():
    dc = sum(1 for e in misra if e.get("id") == rule and is_detcore(e))
    print(f"  {rule:22s} {total:4d} | {dc:4d} | {total - dc:4d}")
print()
print("By file:")
def short(f):
    parts = f.split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else f
for name, n in Counter(short(loc(e)[0]) for e in misra).most_common():
    print(f"  {n:5d}  {name}")
PYEOF

echo "report: $OUT/report.xml"
echo "summary: $OUT/summary.txt"
cat "$OUT/summary.txt"
