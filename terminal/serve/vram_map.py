"""The Monitor's map of the GPU: what the engine's own process holds in VRAM, read from the DRM clients' fdinfo
(Linux; amdgpu's `drm-memory-vram`, xe / i915's `drm-total-vram0`).  The engine's INFO vram_*_mib lines say what its
startup steps took; this says what the process holds now, so the server can tell the engine's runtime overhead
(own - the parts) from other programs (used - own)."""
from __future__ import annotations

import glob
import os

_UNITS = {"": 1, "B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}
_KEYS = ("drm-memory-vram", "drm-total-vram0", "drm-total-local0")


def _bytes(v: str) -> int | None:
    f = v.split()
    if not f or not f[0].isdigit():
        return None
    return int(f[0]) * _UNITS.get(f[1] if len(f) > 1 else "", 1)


def own_vram_bytes(pid: int | None, proc: str = "/proc") -> int | None:
    """The VRAM the process `pid` holds over its DRM clients (one per client id, however many descriptors share it);
    None when nothing is readable (another OS, no DRM client, no permission)."""
    if not pid:
        return None
    seen: dict[str, int] = {}
    for f in glob.glob(os.path.join(proc, str(int(pid)), "fdinfo", "*")):
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        fields = {}
        for line in text.splitlines():
            k, _, v = line.partition(":")
            fields[k.strip()] = v.strip()
        cid = fields.get("drm-client-id")
        if cid is None:
            continue
        for k in _KEYS:
            if k in fields and (b := _bytes(fields[k])) is not None:
                key = f"{fields.get('drm-pdev', '')}/{cid}"
                seen[key] = max(seen.get(key, 0), b)
                break
    return sum(seen.values()) if seen else None
