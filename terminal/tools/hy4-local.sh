#!/bin/sh
# Build strata-hy4 from engine/ (in ../build-hy4, configured earlier with -DSTRATA_BUILD_HY4=ON) and install it as the
# versionless local component <components>/shapes/hy4/engine/linux-x86_64-hip-local, pinned. Re-run after every pull/rebase.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="$ROOT/build-hy4"
COMP="${STRATA_COMPONENTS:-$HOME/.local/share/strata/components}/shapes/hy4"
NAME=linux-x86_64-hip-local
cmake "$BUILD" >/dev/null                      # re-configure: picks up new sources and the project VERSION
cmake --build "$BUILD" --target strata-hy4 -j "$(nproc)"
DEST="$COMP/engine/$NAME"
mkdir -p "$DEST"
if [ -z "$(ls -A "$DEST")" ]; then             # first time: the ROCm runtime libs from the newest hip component
  SRC=$(ls -d "$COMP"/engine/*-linux-x86_64-hip-* | grep -v "/$NAME\$" | sort -V | tail -1)
  cp -a "$SRC"/. "$DEST"/
  rm -f "$DEST"/strata-hy4.bak
fi
cp "$BUILD/strata-hy4" "$DEST/strata-hy4"
exec "$ROOT/terminal/.venv/bin/python" - "$DEST" "$COMP" "$NAME" "$ROOT" <<'EOF'
import hashlib, json, re, subprocess, sys
from pathlib import Path
dest, comp, name, root = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
ver = re.search(r'#define HY4_VERSION "([\d.]+)"', (root / "engine/src/hy4flash/run/hy4_main.hip.cpp").read_text()).group(1)
rev = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
(dest / "BUILD.json").write_text(json.dumps({"version": ver, "source": f"local: engine/ @ {rev}", "variant": "local",
                                             "shape": "hy4", "archs": ["gfx1100"]}))
man = dest / "engine-component.json"
m = json.loads(man.read_text())
def h(p):
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): d.update(b)
    return d.hexdigest()
m.update(version=ver, build_id=f"local:{rev}", local=True, signature=None, notes=f"built on this computer from engine/ @ {rev}; not signed by Strata")
m["files"] = [{"path": p.name, "sha256": h(p), "bytes": p.stat().st_size} for p in sorted(dest.iterdir())
              if p.is_file() and p.name != man.name and not p.name.endswith(".bak")]
man.write_text(json.dumps(m, indent=1))
st = comp / ".updates/state.json"
s = json.loads(st.read_text()) if st.exists() else {}
s.setdefault("engine", {})["pinned"] = name
st.write_text(json.dumps(s, indent=1))
print(f"strata-hy4 {ver} ({rev}) installed as {dest.name}, pinned")
EOF
