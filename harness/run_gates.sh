#!/usr/bin/env bash
# Run the machine graders. Green atom-by-atom as you fill src/.
# Usage:  ./run_gates.sh            # all gates
#         ./run_gates.sh -k mask    # one probe
set -e
# Was a hardcoded micromamba interpreter on the author's machine. Any python3 with torch works;
# set BOOTCAMP_PY to pin your own.
PY="${BOOTCAMP_PY:-python3}"
cd "$(dirname "$0")"
exec "$PY" -m pytest -v "$@"
