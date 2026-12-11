"""Tune the engine's hardware-dependent settings on this PC (setup's --calibrate).

Three settings depend on the machine more than on the model, and the defaults are right for the PC they were
measured on (a Ryzen 5 7600 + RTX 5070 on PCIe 5):
  --pcie-frac     the share of the experts missing from VRAM that are copied over PCIe and run on the GPU instead of
                  on the CPU.  A fast PCIe link and a slow CPU want more; a laptop's x8 link or a fast CPU want less.
  --spec-min-p    how sure the draft layer must be to extend a verify window by another guess.  A slower CPU pays more
                  per extra window row (more experts per window), so it wants a higher floor.
  --pool-workers  the CPU threads that compute experts.  Every physical core is not always best: on hybrid CPUs the
                  efficiency cores can make the whole window wait for them.
  --adapt-every / --adapt-swaps / --adapt-decay
                  how the VRAM expert tier follows the conversation: how often, how many experts it swaps in, how fast
                  its use counts fade.  A PC whose CPU reads the missed experts slowly (DDR3, ~24 GB/s) gains from
                  swapping more: 160 swaps every window measured +7.9% over the default tier on a Xeon E5-2673 v3 (DDR3) with an
                  RTX 4060 Ti on PCIe 3.0 x8 (Q2_0; with the swaps taking effect a window later, #764).
  --prefill-pipe  a layer split only: the prompt chunks that keep the stages reading at once.  The best chunk count
                  depends on b/a, the fixed cost of a chunk over that of a token, which differs by an order of
                  magnitude between rigs (about 700 tokens on four GP100 dies, 5000 on two RTX 3090 Ti) and costs
                  when it is wrong (a fixed 1024 read 22-36% slower on two RTX 4090) - so it is measured here, once,
                  as the prompt read speed of fresh prompts, rather than guessed or learned while the PC serves.
  STRATA_SH_STREAM (AMD only)
                  the shared expert on its own stream.  Off by default on HIP (#816: an RX 6800 on Windows and 4x R9700
                  decode 12-45% faster without it), but the same card family on another PC goes the other way (#1272:
                  2x RX 6900 XT on Linux, 6-11% faster with it), so it is measured here, per PC, and written into the
                  config's "env" only when it wins.  The output is identical either way (same token ids).

The first two and the prompt chunks are measured through one engine (per-request `strata_tune` keys); the worker
count, the adaptive tier and the shared-expert stream need a restart per value.  Those are decode speed: the prompt
path streams every expert whatever they say.

Qwen3.6-A3B, Inkling-2 and Hy4-Flash (strata-hy4: CPU threads via HY4_CPU_THREADS, DFly2 on/off, the prompt chunk)
have engines of their own with none of these settings; each has its own section below (measure_q36 / _inkling / _hy4).

A setting is kept only when it beats the default by more than MIN_GAIN in an interleaved re-measurement - the
adaptive expert tier and the OS make single measurements noisy by a few percent.

    python tools/calibrate.py strata-q2_0.json        # measure and print; setup.py --calibrate also saves it
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import contextlib
import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

MIN_GAIN = 0.03                    # a setting must beat the default by this much to be kept
PCIE_FRACS = (0.0, 0.2, 0.35, 0.55, 0.75, 0.9, 1.0)   # 1.0: every miss over PCIe, the CPU pool gets no expert
SPEC_MIN_PS = (0.3, 0.5, 0.7)
SWEEP_ROUNDS = 3                   # how many times the sweep visits each value (see `sweep`)
# the adaptive tier's candidates (every, swaps, decay) against the engine's own (None): swapping more and remembering
# longer, the rest of the set as the engine has it
# HIP: the shared-expert stream fork, off (the HIP default) against on; an engine environment variable, not an argument
SH_STREAM = "STRATA_SH_STREAM"
ADAPT_CANDIDATES = (None, ("1", "80", "0.97"), ("1", "160", "0.97"))
ADAPT_FLAGS = ("--adapt-every", "--adapt-swaps", "--adapt-decay")
MAX_NEW = 128
# the expert tier follows a text over some windows: 128-token answers end before it shows (on a Xeon E5-2673 v3 with
# DDR3, every 1 / 160 / 0.97 measured +0.7% with 128 tokens and +7.9% with 512-token answers), so its step uses these
TIER_MAX_NEW = 512
# --prefill-pipe's values: 0 the buffers' chunks (the engine default), 1 their count evened out, then b/a in tokens
PIPE_VALUES = (0, 1, 768, 1536, 3072, 6144)
PIPE_TOKENS = (2048, 8192)        # fresh prompts read per value (their text: the install's docs/*.md)
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List twelve European capitals with one sentence about each.",
)


class CalibrationCancelled(RuntimeError):
    """An operator requested a stop; no partial sample may enter the report."""


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise CalibrationCancelled("calibration cancelled")


def _progress(callback, stage: str, completed: int, total: int):
    if callback is not None:
        callback(stage, completed, total)


def chat_ids(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      parse_special=True)


def arg_value(args: list[str], flag: str) -> str | None:
    return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None


def with_arg(args: list[str], flag: str, value: str | None) -> list[str]:
    """`args` with `flag value` set (replaced if present), or removed when value is None."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 2]
    if value is not None:
        out += [flag, value]
    return out


def worker_candidates(default: int, extra=()) -> list[int]:
    """The engine's own count, and fewer: two thirds, a half and a quarter (at least 2), plus `extra` (the P-cores
    minus one on a hybrid CPU, one socket's cores minus one on a 2-socket PC), without repeats.  Bench #780 #815
    #707 #674: 4 beat 15 by 28.7% on 8P + 16E; 17-18 beat 35 by ~20% on 2-socket Xeons."""
    c = [default]
    for w in (round(default * 2 / 3), round(default / 2), round(default / 4), *extra):
        if 2 <= w < default and w not in c:
            c.append(w)
    return c


def host_worker_extras() -> list[int]:
    """P-cores - 1 (hybrid CPU) and one socket's cores - 1 (several sockets) of this PC: more counts to try."""
    try:
        import setup
        out = []
        cores, sockets = setup.cpu_cores(), setup.cpu_sockets()
        if cores:
            out.append(cores[0] - 1)
        if sockets and sockets[0] >= 2:
            out.append(sockets[1] - 1)
        return out
    except Exception:
        return []


def doc_prompt(tok):
    """`make(i, n)`: a fresh prompt of about n tokens - the same stretch of the docs' text for every i, after a header
    that differs for every i, so no read reuses an earlier one's cache and the reads differ only in their chunks (where
    experts are streamed, the read speed depends on the text: a different stretch per read measured the text)."""
    text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((ROOT / "docs" if (ROOT / "docs").is_dir() else ROOT.parent / "docs").glob("*.md")))
    body = tok.encode(text, parse_special=False) or [0]
    tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", parse_special=True)

    def make(i: int, n: int) -> list[int]:
        head = tok.encode(f"<|im_start|>user\n[calibration read {i}] Summarize:\n", parse_special=True)
        return head + (body * (n // len(body) + 1))[:n] + tail
    return make


def measure_pipe(eng, make, say=print) -> tuple[float, dict]:
    """--prefill-pipe on one running engine (a layer split): the prompt read speed of fresh prompts per value, then the
    best against the default (0) in SWEEP_ROUNDS paired rounds (back to back, the order alternating).  It is kept only
    when it is faster in every round and by more than MIN_GAIN in the median: on two RTX 3090 Ti one read can be 20%
    off, and a b/a too small for the rig reads 19-24% slower there.  One pass over the values, not `sweep`'s rounds:
    every value reads the same text (`doc_prompt`), and on four GP100 dies one pass already takes about 4 minutes."""
    reads = [0]

    def rate(v: float) -> float:
        ms = toks = 0.0
        for n in PIPE_TOKENS:
            reads[0] += 1
            sampling = {"temperature": 0, "strata_checkpoint": False, "strata_tune": {"prefill_pipe": v}}
            for _ in eng.generate(make(reads[0], n), 1, sampling, threading.Event()):
                pass
            last = eng.last or {}
            ms += float(last.get("prompt_ms") or 0.0)
            toks += float(last.get("prompt_read") or (last.get("prompt_tokens") or 0) - (last.get("reused") or 0))
        return toks / (ms / 1000.0) if ms > 0 and toks > 0 else 0.0

    rate(0)                                            # the first long read after a start faults the weights in
    by_value = {}
    for v in PIPE_VALUES:
        by_value[v] = [rate(v)]
        say(f"    prompt chunks {'off' if v == 0 else 'evened out' if v == 1 else f'b/a {v}'}: {by_value[v][0]:.0f} tok/s")
    best = max(by_value, key=lambda k: by_value[k][0])
    confirm = {0: [], best: []}
    chosen = 0
    if best != 0:
        for r in range(SWEEP_ROUNDS):
            for k in ((0, best) if r % 2 == 0 else (best, 0)):
                confirm[k].append(rate(k))
        gains = [c / d - 1.0 for d, c in zip(confirm[0], confirm[best]) if d > 0]
        if len(gains) == SWEEP_ROUNDS and min(gains) > 0.0 and statistics.median(gains) > MIN_GAIN:
            chosen = best
    return chosen, {"pipe_sweep": {str(k): v for k, v in by_value.items()},
                    "pipe_confirm": {str(k): v for k, v in confirm.items()}}


def pick(measured: dict, default_key, min_gain: float = MIN_GAIN):
    """The key with the best median tok/s, or `default_key` unless the best beats it by more than min_gain."""
    med = {k: statistics.median(v) for k, v in measured.items() if v}
    if not med or default_key not in med:
        return default_key
    best = max(med, key=med.get)
    return best if med[best] > med[default_key] * (1.0 + min_gain) else default_key


class Session:
    """One running engine: measure decode tok/s for a setting (the median of the prompts' rates)."""

    def __init__(self, engine, ids_list, cancel_event=None):
        self.engine = engine
        self.ids_list = ids_list
        self.cancel_event = cancel_event

    def rate(self, tune: dict | None = None, max_new: int | None = None) -> float:
        rates = []
        for ids in self.ids_list:
            _check_cancel(self.cancel_event)
            sampling = {"temperature": 0}
            if tune:
                sampling["strata_tune"] = tune
            n = sum(1 for t in self.engine.generate(ids, max_new or MAX_NEW, sampling,
                                                   self.cancel_event or threading.Event())
                    if t is not None)
            _check_cancel(self.cancel_event)
            ms = (self.engine.last or {}).get("decode_ms") or 0.0
            if n > 8 and ms > 0:
                rates.append(n / (ms / 1000.0))
        return statistics.median(rates) if rates else 0.0

    def warm_up(self, rounds: int = 2):
        for _ in range(rounds):
            self.rate()


def _resolve_exe(value: str | None, cfg: dict, *, resolve_relative: bool = False) -> str | None:
    if not isinstance(value, str) or not value:
        return value
    from strata_control import engine_component
    if engine_component.is_reference(value):
        return engine_component.expand(value, cfg)
    if not resolve_relative or os.path.isabs(value) or value.startswith(("/", "\\")):
        return value
    return os.path.abspath(os.path.join(cfg.get("cwd") or ".", value))


def run(cfg: dict, say=print, start_engine=None, *, progress=None, cancel_event=None) -> dict:
    """Measure on the engine `cfg` describes; returns {"settings": {flag: value}, "report": {...}}.
    `start_engine(args)` returns a started engine (serve.server.StrataEngine or a stand-in in tests).
    A supplied factory manages its own auxiliary resources."""
    exe = _resolve_exe(cfg.get("exe"), cfg)
    with contextlib.ExitStack() as resources:
        if start_engine is None and str(cfg.get("exe") or "").startswith("component:"):
            # "component:strata-inkling" etc.: the engine package for this PC, resolved as the server resolves it.
            # Unresolved, the start fails with WinError 2 and engine_args() drops the drafter and the image reader.
            from serve.server import with_component_engine
            cfg = with_component_engine(cfg)
        if start_engine is None:
            from serve.server import StrataEngine, Vision, child_env, vision_env
            env = child_env(cfg)
            if cfg.get("vision"):
                vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                            if k in ("mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                        for k, v in cfg["vision"].items()}
                if "exe" in vcfg:
                    vcfg["exe"] = _resolve_exe(vcfg["exe"], cfg, resolve_relative=True)
                if vcfg.get("elastic") is True and cfg.get("vram_elastic") is not True:
                    vcfg["elastic"] = False     # as serving: without "vram_elastic" the encoder starts with the model
                log = resources.enter_context(open(cfg["log"], "a", encoding="utf-8")) if cfg.get("log") else None
                vision = Vision(vcfg, log=log, env=vision_env(cfg, env))
                resources.callback(vision.shutdown)

            def start_engine(args, env=None):
                e = child_env(cfg)
                e.update(env or {})
                return StrataEngine(exe, args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=e)
        import strata_tokenizer as ST
        tpath = Path(cfg["tokenizer"])
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        toks = [None] * len(vocab)
        for t, i in vocab.items():
            toks[i] = t
        try:                                   # the pack's pre-tokenizer and special ids, as the server reads them
            tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tcfg = {}
        tok = ST.Tokenizer(toks, (tpath / "merges.txt").read_text(encoding="utf-8").split("\n"),
                           json.loads((tpath / "token_type.json").read_text()),
                           tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)
        if is_inkling(cfg.get("arch")):
            ink_ids, ink_make = ink_prompts(tpath, tok)
            return measure_inkling(engine_args(cfg), ink_ids, start_engine, say, ink_make,
                                   progress=progress, cancel_event=cancel_event)
        if is_hy4(cfg):
            from serve import hy4_kind
            args = engine_args(cfg)
            drafter = arg_value(args, "--draft") not in (None, "off") or \
                (hy4_kind.probe(cfg.get("exe"), args, cfg) or {}).get("drafter") == "dfly2"
            hy4_ids, hy4_make = ink_prompts(tpath, tok)     # the pack's own chat template, as for Inkling
            return measure_hy4(args, hy4_ids, start_engine, say, host_worker_extras(), hy4_make,
                               drafter=drafter, log=cfg.get("log"), progress=progress, cancel_event=cancel_event)
        ids_list = [chat_ids(tok, p) for p in PROMPTS]
        args = engine_args(cfg, exe=exe)
        if cfg.get("arch") == "qwen35moe":
            return measure_q36(args, ids_list, start_engine, say, host_worker_extras(), doc_prompt(tok),
                               log=cfg.get("log"), progress=progress, cancel_event=cancel_event)
        if progress is None and cancel_event is None:
            return measure(args, ids_list, start_engine, say, host_worker_extras(), doc_prompt(tok),
                           hip=cfg.get("backend") == "hip", attn_pair=cfg.get("arch") in ATTN_PAIR_ARCHES)
        return measure(args, ids_list, start_engine, say, host_worker_extras(), doc_prompt(tok),
                       hip=cfg.get("backend") == "hip", attn_pair=cfg.get("arch") in ATTN_PAIR_ARCHES,
                       progress=progress, cancel_event=cancel_event)


def engine_args(cfg: dict, exe: str | None = None) -> list[str]:
    """The arguments the server starts this config's engine with (serve.server.engine_args), so the tuning measures
    the engine as it runs.  #447: this used to read any "gpu" list as a layer split and add --layer-split auto, which
    broke a one-card config with a helper card for the expert tier ("gpu": [0] + --expert-cache-device1: the engine
    refuses a split that leaves no card without a stage), missed the "0,2" spelling, and ignored split_skip_if_fits.
    #5720: with the engine program, as the server passes it: the drafter pack follows the program (a selector-Q4 pack
    only for one that reads it), so without it the sweep engines started with another pack than the server's."""
    from serve.server import engine_args as server_args
    return server_args(cfg, exe if exe is not None else _resolve_exe(cfg.get("exe"), cfg))


def engine_error(log: str | None, since: int = 0) -> str | None:
    """#447: the engine's own reason for a failed start - the last line of its log written after byte `since` that is
    its own ("strata ..." or "ERR ..."), else the last line there; None without a log or a new line."""
    if not log:
        return None
    try:
        with open(log, "rb") as f:
            f.seek(since)
            lines = [x.strip() for x in f.read()[-16384:].decode("utf-8", "replace").splitlines() if x.strip()]
    except OSError:
        return None
    return next((x for x in reversed(lines) if x.startswith(("strata", "ERR"))), lines[-1] if lines else None)


def sweep(s, values: list, base_tune: dict, key: str, label: str, say,
          progress=None, stage: str | None = None) -> dict:
    """Every value, `SWEEP_ROUNDS` times, one round visiting all of them and every other round in reverse order.

    A single rate per value cannot order neighbours.  #1332 has 0.75 to 0.95 inside each other's noise at 72.7,
    69.0, 71.0 and 71.9, and that box moved 8-28% between engine starts at an unchanged setting; a 5080/Xeon box
    reports +9.57 tok/s between two blocks at an unchanged setting (p = 0.00004), larger than the effect being
    hunted.  Rotating the values inside one engine start puts that drift on every value the same number of times,
    and the median over the rounds keeps a single bad sample from deciding.  The caller takes the winner from the
    medians, so every value keeps the same chance the others had.
    """
    out = {v: [] for v in values}
    if stage is not None:
        _progress(progress, stage, 0, len(values) * SWEEP_ROUNDS)
    completed = 0
    for r in range(SWEEP_ROUNDS):
        for v in (values if r % 2 == 0 else values[::-1]):
            out[v].append(s.rate({**base_tune, key: v}))
            completed += 1
            if stage is not None:
                _progress(progress, stage, completed, len(values) * SWEEP_ROUNDS)
        say(f"    round {r + 1}/{SWEEP_ROUNDS} {label}: " +
            "  ".join(f"{v:g} {out[v][-1]:.1f}" for v in values))
    med = {v: statistics.median(out[v]) for v in values}
    say(f"    {label}, median of {SWEEP_ROUNDS}: " +
        ", ".join(f"{v:g}: {med[v]:.1f} ({min(out[v]):.1f}-{max(out[v]):.1f})" for v in values) +
        f" -> best {max(med, key=lambda k: med[k]):g}")
    return out


def measure(base_args: list[str], ids_list, start_engine, say=print, extra_workers=(), long_prompt=None, hip: bool = False,
            attn_pair: bool = False, *, progress=None, cancel_event=None) -> dict:
    t0 = time.time()
    report: dict = {}
    _check_cancel(cancel_event)
    _progress(progress, "loading", 0, 1)
    say("  Loading the model for the measurements ...")
    base_args = apply(base_args, {})                   # the product defaults: what the measurements must beat
    eng = start_engine(base_args)
    try:
        info = dict(getattr(eng, "info", {}) or {})
        d_pcie = float(info.get("pcie_frac", 0.55))
        d_minp = float(info.get("spec_min_p", 0.5))
        d_workers = int(info.get("pool_workers", 0)) or None
        s = Session(eng, ids_list, cancel_event)
        s.warm_up()
        _progress(progress, "loading", 1, 1)
        # 0. a layer split's prompt chunks (prompt read speed; independent of the decode settings below)
        pipe = 0
        # the engine's own count of prompt stages where it reports one (a split can leave one, e.g.
        # --split-skip-if-fits), else the flag
        stages = info.get("prefill_stages")
        split = stages > 1 if isinstance(stages, int) else "--layer-split" in base_args
        if long_prompt is not None and split:
            say("  Measuring the prompt chunks of the layer split ...")
            pipe, rep_pipe = measure_pipe(eng, long_prompt, say)
            report.update(rep_pipe)
        # 1. the PCIe share, at the default draft floor
        by_pcie = sweep(s, sorted(set(PCIE_FRACS) | {round(d_pcie, 2)}), {"spec_min_p": d_minp}, "pcie_frac",
                        "PCIe share", say, progress, "pcie_share")
        best_pcie = max(by_pcie, key=lambda k: statistics.median(by_pcie[k]))
        # 2. the draft floor, at that share
        by_minp = sweep(s, sorted(set(SPEC_MIN_PS) | {round(d_minp, 2)}), {"pcie_frac": best_pcie}, "spec_min_p",
                        "draft floor", say, progress, "draft_floor")
        best_minp = max(by_minp, key=lambda k: statistics.median(by_minp[k]))
        # 3. the winner against what the engine does on its own, interleaved, the same number of rounds.  The baseline is the engine with NO
        # pcie_frac override (None: its own auto-tuner), not `d_pcie`: that is only the start-up share, which the tuner moves (0.15 -> 0.55 on
        # a 7900 XT) once the server serves.  Comparing against it let a winner equal to the start-up value look like "no change", so nothing was
        # pinned and the server still ran the tuner's slower share.
        dflt, cand = (None, round(d_minp, 2)), (best_pcie, best_minp)
        confirm = {dflt: [], cand: []}
        confirm_total = SWEEP_ROUNDS * 2
        _progress(progress, "confirmation", 0, confirm_total)
        for _ in range(SWEEP_ROUNDS):
            for k in (dflt, cand):
                tune = {"spec_min_p": k[1]}
                if k[0] is not None:
                    tune["pcie_frac"] = k[0]
                confirm[k].append(s.rate(tune))
                _progress(progress, "confirmation", sum(map(len, confirm.values())), confirm_total)
        chosen = pick(confirm, dflt)
        report.update(default={"pcie_frac": "auto", "pcie_frac_start": round(d_pcie, 2), "spec_min_p": dflt[1], "pool_workers": d_workers},
                      pcie_sweep={str(k): v for k, v in by_pcie.items()},
                      min_p_sweep={str(k): v for k, v in by_minp.items()},
                      confirm={f"{'auto' if k[0] is None else k[0]}/{k[1]}": v for k, v in confirm.items()})
    finally:
        close(eng)
    settings = {}
    if pipe:
        settings["--prefill-pipe"] = str(int(pipe))
    if chosen != dflt:
        settings["--pcie-frac"] = f"{chosen[0]:.2f}"
        settings["--spec-min-p"] = f"{chosen[1]:.2f}"
    base_rate = statistics.median(confirm[chosen]) if confirm.get(chosen) else None
    # 4. fewer CPU workers (a restart each), with the chosen settings.  #1337's rule covers a death during a
    # measurement too: an engine that exits mid-rate is that candidate losing; the measurements so far stay.
    if d_workers and len(worker_candidates(d_workers, extra_workers)) > 1:
        tuned = with_arg(base_args, "--spec-min-p", f"{chosen[1]:.2f}")
        if chosen[0] is not None:                      # None: the engine's own share (nothing beat it), left to its auto-tuner
            tuned = with_arg(tuned, "--pcie-frac", f"{chosen[0]:.2f}")
        by_workers = {}
        workers = worker_candidates(d_workers, extra_workers)
        _progress(progress, "cpu_workers", 0, len(workers))
        for index, w in enumerate(workers, 1):
            _check_cancel(cancel_event)
            say(f"  Measuring with {w} CPU workers (restarts the engine) ...")
            measure_candidate(start_engine, with_arg(tuned, "--pool-workers", None if w == d_workers else str(w)),
                              f"{w} workers", say, report, by_workers, w, ids_list, cancel_event=cancel_event)
            _progress(progress, "cpu_workers", index, len(workers))
        report["workers"] = {str(k): v for k, v in by_workers.items()}
        w_best = pick(by_workers, d_workers) if by_workers else d_workers
        if w_best != d_workers:
            settings["--pool-workers"] = str(w_best)
            base_rate = statistics.median(by_workers[w_best])
        elif by_workers.get(d_workers):
            base_rate = statistics.median(by_workers[d_workers])
    else:
        _progress(progress, "cpu_workers", 1, 1)
    # 5. the adaptive expert tier (a restart each), with everything chosen so far.  A candidate whose engine dies
    # during its own measurement is dropped like a failed start (#1337); the other candidates and every earlier
    # result survive.
    tuned = apply(base_args, settings)
    by_adapt = {}
    _progress(progress, "expert_tier", 0, len(ADAPT_CANDIDATES))
    for index, cand in enumerate(ADAPT_CANDIDATES, 1):
        _check_cancel(cancel_event)
        key = "default" if cand is None else "/".join(cand)
        args = tuned
        for flag, v in zip(ADAPT_FLAGS, cand or (None,) * len(ADAPT_FLAGS)):
            args = with_arg(args, flag, v)
        say(f"  Measuring the expert tier {'(the engine default)' if cand is None else 'every ' + cand[0] + ', ' + cand[1] + ' swaps, decay ' + cand[2]} (restarts the engine) ...")
        measure_candidate(start_engine, args, "the expert tier " + key, say, report, by_adapt, key, ids_list,
                          TIER_MAX_NEW, cancel_event=cancel_event)
        _progress(progress, "expert_tier", index, len(ADAPT_CANDIDATES))
    a_best = pick(by_adapt, "default") if by_adapt else "default"
    report["adapt"] = by_adapt
    if a_best != "default":
        for flag, v in zip(ADAPT_FLAGS, a_best.split("/")):
            settings[flag] = v
        base_rate = statistics.median(by_adapt[a_best])
    elif by_adapt.get("default"):
        base_rate = statistics.median(by_adapt["default"])
    # 6. HIP: the shared-expert stream fork (a restart each), with everything chosen so far.  Both values are set
    # explicitly, so a value the config carried before does not decide the baseline.
    env = {}
    tuned = apply(base_args, settings)
    if hip and fork_is_unsafe(tuned):
        # #3895: one Windows RX 6000 PC faulted the engine on the first request with the fork and KV streaming together. The fork is off by
        # default on AMD, so skipping the measurement changes nothing; whoever wants it sets the variable by hand.
        say("  Not measuring the shared expert on its own stream: on Windows with KV streaming (--kv-resident) it made the engine fail on the first "
            f"request on one PC (#3895). To try it anyway, put {SH_STREAM}=1 in the config's env.")
        report["sh_stream_skipped"] = "windows with --kv-resident"
    elif hip:
        by_fork = {}
        for v in ("0", "1"):
            _check_cancel(cancel_event)
            say(f"  Measuring the shared expert {'on its own stream' if v == '1' else 'on the main stream (the AMD default)'}"
                " (restarts the engine) ...")
            measure_candidate(lambda a: start_engine(a, {SH_STREAM: v}), tuned, f"{SH_STREAM}={v}", say, report,
                              by_fork, v, ids_list, cancel_event=cancel_event)
        report["sh_stream"] = by_fork
        if pick(by_fork, "0") == "1":
            env[SH_STREAM] = "1"
            base_rate = statistics.median(by_fork["1"])
        elif by_fork.get("0"):
            base_rate = statistics.median(by_fork["0"])
    # 7. the attention pair (engines that read it; a restart each), with everything chosen so far.  Its variables are written
    # to "env" whichever wins, so the config states the choice.
    if attn_pair:
        pair, pair_rate = measure_attn_pair(apply(base_args, settings), start_engine, env, ids_list, say, report, cancel_event)
        env.update(pair)
        if pair_rate:
            base_rate = pair_rate
    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(base_rate, 1) if base_rate else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": env, "report": report}


# ---- Qwen3.6-35B-A3B (arch qwen35moe): its own engine path (src/qwen35) has none of the settings above.  It takes
# --mtp N (a number of drafts), --pool-workers (the CPU threads for the experts that are not in VRAM) and --prefill
# (the prompt chunk, which also decides how much VRAM is left for the expert slots), and learns its expert tier by itself.
# Each value needs a restart (the hybrid fill alone takes ~45 s), so the three are tuned one after the other, each against
# the winner of the one before: about 11 starts, 15-20 minutes.
Q36_FLAGS = ("--mtp", "--pool-workers", "--prefill", "--chunk")
Q36_MTP = (0, 1, 2, 3)
Q36_CHUNKS = ("auto", "512", "1024")
Q36_READ_TOKENS = 4096
Q36_MIN_READ = 0.7                 # a chunk that reads prompts slower than this share of the current one is not kept


def is_q36(args: list[str], settings: dict | None = None) -> bool:
    """A Qwen3.6-A3B config: its --mtp is a number of drafts, Flash-Next's is the draft layer's folder."""
    v = arg_value(args, "--mtp") or (settings or {}).get("--mtp")
    return bool(v) and str(v).isdigit()


def read_rate(eng, make, reads: list, n: int = Q36_READ_TOKENS) -> float:
    """Prompt tokens per second of two fresh n-token prompts (after one that faults the weights in)."""
    ms = toks = 0.0
    for k in range(3):
        reads[0] += 1
        for _ in eng.generate(make(reads[0], n), 1, {"temperature": 0, "strata_checkpoint": False}, threading.Event()):
            pass
        last = eng.last or {}
        if k:
            ms += float(last.get("prompt_ms") or 0.0)
            toks += float(last.get("prompt_read") or (last.get("prompt_tokens") or 0) - (last.get("reused") or 0))
    return toks / (ms / 1000.0) if ms > 0 and toks > 0 else 0.0


def engine_threads(log: str | None, since: int) -> int | None:
    """The CPU threads the engine started with, from its own log line ("... rows on 8 CPU threads ...")."""
    if not log:
        return None
    try:
        with open(log, "rb") as f:
            f.seek(since)
            found = re.findall(r"rows on (\d+) CPU threads", f.read().decode("utf-8", "replace"))
    except OSError:
        return None
    return int(found[-1]) if found else None


def q36_workers(default: int, extra=()) -> list[int]:
    """The engine's own thread count, fewer (two thirds, a half), one and a half times as many (the A3B's CPU share is
    bigger than Flash-Next's, so the default can be low), plus the hybrid-CPU extras, at most 5 and no more than the PC has."""
    top = os.cpu_count() or default
    out = [default]
    for w in (round(default * 2 / 3), round(default / 2), round(default * 1.5), *extra):
        if 2 <= w <= top and w not in out:
            out.append(w)
    return out[:5]


def measure_q36(base_args: list[str], ids_list, start_engine, say=print, extra_workers=(), long_prompt=None, *,
                log: str | None = None, progress=None, cancel_event=None) -> dict:
    t0 = time.time()
    report: dict = {}
    settings: dict = {}
    since = os.path.getsize(log) if log and os.path.exists(log) else 0
    cur_args = list(base_args)
    reads = [0]

    def try_value(args, what, with_read=False):
        """A restart and two decode rates (and the prompt read speed): None when the engine does not start or dies."""
        e = restart(start_engine, args, what, say, report)
        if e is None:
            return None
        try:
            s = Session(e, ids_list, cancel_event)
            s.warm_up(1)
            out = {"rates": [s.rate(), s.rate()]}
            drafts = (e.last or {}).get("drafts_offered")
            if drafts is not None:
                out["drafts"] = [drafts, (e.last or {}).get("drafts_accepted")]
            if with_read and long_prompt is not None:
                out["read"] = read_rate(e, long_prompt, reads)
            say(f"    {what}: {statistics.median(out['rates']):.1f} tok/s" +
                (f", prompt read {out['read']:.0f} tok/s" if out.get("read") else ""))
            return out
        except CalibrationCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the engine died mid-measurement: this candidate loses (#1337)
            say(f"    the engine died while measuring {what}: {first_line(exc)} - this candidate is dropped")
            report.setdefault("failed_starts", {})[what] = first_line(exc)
            return None
        finally:
            close(e)

    def stage(name, flag, values, cur, label, with_read=False, cur_result=None):
        """Every value against the current setting (restart each; the current one's measurement is reused when the
        stage before made it).  Returns (value kept, its measurement)."""
        nonlocal cur_args
        got = {}
        _progress(progress, name, 0, len(values))
        for i, v in enumerate(values, 1):
            _check_cancel(cancel_event)
            say(f"  Measuring {label(v)} (restarts the engine) ...")
            if v == cur and cur_result is not None:
                got[v] = cur_result
                say(f"    {label(v)}: {statistics.median(cur_result['rates']):.1f} tok/s (as measured)")
            else:
                r = try_value(with_arg(cur_args, flag, str(v)) if v != cur else cur_args, label(v), with_read)
                if r:
                    got[v] = r
            _progress(progress, name, i, len(values))
        report[name] = {str(k): v for k, v in got.items()}
        med = {k: statistics.median(r["rates"]) for k, r in got.items()}
        eligible = got
        if with_read and got.get(cur, {}).get("read"):
            floor = Q36_MIN_READ * got[cur]["read"]
            eligible = {k: r for k, r in got.items() if k == cur or r.get("read", 0.0) >= floor}
            for k in got.keys() - eligible.keys():
                say(f"    {label(k)} reads prompts at {got[k].get('read', 0.0):.0f} against {got[cur]['read']:.0f} tok/s: "
                    "not considered")
        best = pick({k: r["rates"] for k, r in eligible.items()}, cur) if cur in got else cur
        if best != cur:
            cur_args = with_arg(cur_args, flag, str(best))
            settings[flag] = str(best)
        return best, got.get(best), med

    # 1. the number of MTP drafts (0: none).  The file's own MTP block must be in the GGUF, or every value ties.
    mtp_cur = int(arg_value(cur_args, "--mtp") or 0)
    mtp_vals = sorted(set(Q36_MTP) | {mtp_cur})
    mtp, res, _ = stage("mtp_drafts", "--mtp", mtp_vals, mtp_cur, lambda v: f"{v} MTP drafts")
    if res and res.get("drafts") is not None and not res["drafts"][0] and mtp:
        say("    the engine offered no drafts at all: this file may have no MTP block, so --mtp changes nothing")
        report["mtp_note"] = "no drafts offered"
    # 2. the CPU threads, with the draft count chosen.  The engine's own count is on its log line; without it (every
    # expert in VRAM) there is no CPU share to tune.
    d_workers = int(arg_value(cur_args, "--pool-workers") or 0) or engine_threads(log, since)
    if d_workers:
        cands = q36_workers(d_workers, extra_workers)
        workers, res, _ = stage("cpu_workers", "--pool-workers", cands, d_workers, lambda v: f"{v} CPU threads",
                                cur_result=res)
        report["default_workers"] = d_workers
    else:
        _progress(progress, "cpu_workers", 1, 1)
        say("  No CPU threads in the engine's log (every expert fits in VRAM?): not tuning --pool-workers.")
    # 3. the prompt chunk.  Decode speed alone would always pick the small one (it leaves the most VRAM for expert
    # slots), so the prompt read speed is measured too and a chunk that halves it is not kept.
    flag = "--chunk" if "--chunk" in cur_args and "--prefill" not in cur_args else "--prefill"
    chunk_cur = arg_value(cur_args, flag) or "auto"
    chunk_vals = list(dict.fromkeys([chunk_cur, *Q36_CHUNKS]))
    _, res, _ = stage("prompt_chunk", flag, chunk_vals, chunk_cur, lambda v: f"prompt chunk {v}", with_read=True)
    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(statistics.median(res["rates"]), 1) if res else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": {}, "report": report}


# ---- Inkling-2 (arch inkling2*): its own engine (src/inkling2) has none of the Flash-Next settings either.  Two of its
# flags are worth measuring: --draft (dspark drafting on, or off) by decode speed, and --chunk (the prompt chunk,
# 512 by default) by prompt read speed.  --threads / --cpu-threads only matter when experts run on the CPU, and the
# expert split (--vram-experts-gb / --ram-experts-gb) is setup's fit, not a speed setting.  One restart per value.
INK_ARCHES = ("inkling2_loop", "inkling2", "inkling2_loop_text")
INK_CHUNKS = (256, 512, 1024, 2048)
INK_CHUNK_DEFAULT = 512


def is_inkling(arch: str | None) -> bool:
    return arch in INK_ARCHES


def ink_prompts(tpath: Path, tok):
    """Inkling's chat format (<|message_model|> ..., not <|im_start|>): the decode prompts and a `make(i, n)` for fresh
    n-token reads, both rendered with the pack's own chat template as the server renders them."""
    from serve.frontend import ChatTemplate
    tpl = ChatTemplate(tpath / "chat_template.jinja")

    def ids(text: str) -> list[int]:
        return tok.encode(tpl.render([{"role": "user", "content": text}]), parse_special=True)

    mark = "STRATACALBODY"
    head_s, tail_s = tpl.render([{"role": "user", "content": f"[calibration read @] Summarize:\n{mark}"}]).split(mark)
    text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(
        (ROOT / "docs" if (ROOT / "docs").is_dir() else ROOT.parent / "docs").glob("*.md")))
    body = tok.encode(text, parse_special=False) or [0]
    tail = tok.encode(tail_s, parse_special=True)

    def make(i: int, n: int) -> list[int]:
        head = tok.encode(head_s.replace("@", str(i)), parse_special=True)
        return head + (body * (n // len(body) + 1))[:n] + tail
    return [ids(p) for p in PROMPTS], make


def measure_inkling(base_args: list[str], ids_list, start_engine, say=print, long_prompt=None, *,
                    progress=None, cancel_event=None) -> dict:
    t0 = time.time()
    report: dict = {}
    settings: dict = {}
    cur_args = list(base_args)
    reads = [0]

    def try_value(args, what, with_read):
        e = restart(start_engine, args, what, say, report)
        if e is None:
            return None
        try:
            s = Session(e, ids_list, cancel_event)
            s.warm_up(1)
            out = {"rates": [s.rate(), s.rate()]}
            last = e.last or {}
            if last.get("drafts_offered") is not None:
                out["drafts"] = [last.get("drafts_offered"), last.get("drafts_accepted")]
            if with_read and long_prompt is not None:
                out["read"] = read_rate(e, long_prompt, reads)
            say(f"    {what}: {statistics.median(out['rates']):.1f} tok/s" +
                (f", prompt read {out['read']:.0f} tok/s" if out.get("read") else ""))
            return out
        except CalibrationCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the engine died mid-measurement: this candidate loses (#1337)
            say(f"    the engine died while measuring {what}: {first_line(exc)} - this candidate is dropped")
            report.setdefault("failed_starts", {})[what] = first_line(exc)
            return None
        finally:
            close(e)

    def run_stage(name, flag, values, cur, label, with_read, cur_result=None):
        got = {}
        _progress(progress, name, 0, len(values))
        for i, v in enumerate(values, 1):
            _check_cancel(cancel_event)
            if v == cur and cur_result is not None:
                got[v] = cur_result
            else:
                say(f"  Measuring {label(v)} (restarts the engine) ...")
                r = try_value(with_arg(cur_args, flag, str(v)) if v != cur else cur_args, label(v), with_read)
                if r:
                    got[v] = r
            _progress(progress, name, i, len(values))
        report[name] = {str(k): r for k, r in got.items()}
        return got

    # 1. drafting: the config's mode (auto / dspark) against off, by decode speed
    draft_cur = arg_value(cur_args, "--draft") or "auto"
    got = run_stage("drafting", "--draft", list(dict.fromkeys([draft_cur, "off"])), draft_cur,
                    lambda v: f"drafting {v}", with_read=False)
    draft = pick({k: r["rates"] for k, r in got.items()}, draft_cur) if draft_cur in got else draft_cur
    if draft != draft_cur:
        cur_args = with_arg(cur_args, "--draft", draft)
        settings["--draft"] = draft
    res = got.get(draft)
    # 2. the prompt chunk, by prompt read speed; a chunk that costs decode speed (VRAM taken from the experts) loses
    chunk_cur = int(arg_value(cur_args, "--chunk") or INK_CHUNK_DEFAULT)
    got = run_stage("prompt_chunk", "--chunk", sorted({chunk_cur, *INK_CHUNKS}), chunk_cur,
                    lambda v: f"prompt chunk {v}", with_read=True)
    base = got.get(chunk_cur)
    if base and base.get("read"):
        dec0 = statistics.median(base["rates"])
        ok = {k: r for k, r in got.items()
              if r.get("read") and statistics.median(r["rates"]) >= dec0 * (1.0 - MIN_GAIN)}
        best = max(ok, key=lambda k: ok[k]["read"])
        if best != chunk_cur and ok[best]["read"] > base["read"] * (1.0 + MIN_GAIN):
            settings["--chunk"] = str(best)
            res = ok[best]
            say(f"    prompt chunk {best} reads {ok[best]['read']:.0f} against {base['read']:.0f} tok/s: kept")
        else:
            res = base
    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(statistics.median(res["rates"]), 1) if res else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": {}, "report": report}


# ---- Hy4-Flash (arch hy4flash, the strata-hy4 program, serve/hy4_kind.py): another engine with none of the Flash-Next
# settings - it refuses a flag it does not know, so nothing from DEFAULTS may reach it.  Three settings are worth measuring,
# each with a restart:
#   HY4_CPU_THREADS  the CPU expert pool (an environment variable: the engine has no thread flag).  Its own count is half
#                    the logical CPUs (minus some on big ones), which assumes SMT: on a Core Ultra 265K (20 cores, no SMT)
#                    that is 10, and 13 decoded ~2x faster than 10 while 18 lost a third and 20 half.
#   --draft          DFly2 drafting (dfly2) against none (off), by decode speed.
#   --chunk          the prompt chunk (0 / absent: the engine plans it from the card).  A smaller one leaves VRAM to the
#                    expert slots (decode), a bigger one reads prompts faster, so both are measured, as for the A3B.
# Not measured: the PCIe/CPU miss split (the engine measures it itself at every start; fixed shares measured slower),
# --spec-k and the VRAM expert cache's swaps/decay (inside the noise between starts, ~10% on the 265K).  That noise is
# also why a stage's winner is measured again against the stage's current value (another start each) before it is kept.
HY4_THREADS = "HY4_CPU_THREADS"
HY4_CHUNKS = ("1024", "2048", "4096")
HY4_MAX_NEW = 384                  # DFly2 backs off and probes over a reply: 128-token answers end before it settles


def is_hy4(cfg: dict | None) -> bool:
    try:
        from serve import hy4_kind
        return hy4_kind.is_hy4(cfg)
    except ImportError:
        return isinstance(cfg, dict) and cfg.get("arch") == "hy4flash"


def log_find(log: str | None, since: int, pattern: str) -> str | None:
    """The first group of the last match of `pattern` in the engine log after byte `since`; None without one."""
    if not log:
        return None
    try:
        with open(log, "rb") as f:
            f.seek(since)
            found = re.findall(pattern, f.read().decode("utf-8", "replace"))
    except OSError:
        return None
    return found[-1] if found else None


def hy4_threads(default: int, extra=()) -> list[int]:
    """The thread counts to try: the current count, a third and a half more (the engine's own count is low on a CPU
    without SMT), two thirds of it, plus the hybrid-CPU extras; at most 5, none above the PC's CPUs."""
    top = os.cpu_count() or default
    out = [default]
    for w in (round(default * 4 / 3), round(default * 1.5), round(default * 2 / 3), *extra):
        if 2 <= w <= top and w not in out:
            out.append(w)
    return out[:5]


def measure_hy4(base_args: list[str], ids_list, start_engine, say=print, extra_workers=(), long_prompt=None, *,
                drafter: bool = True, log: str | None = None, progress=None, cancel_event=None) -> dict:
    t0 = time.time()
    report: dict = {}
    settings: dict = {}
    env_out: dict = {}
    cur_args, cur_env = list(base_args), {}
    reads = [0]

    def try_value(args, env, what, with_read=False):
        """A restart, two decode rates (and the prompt read speed); None when the engine does not start or dies."""
        try:
            since = os.path.getsize(log) if log and os.path.exists(log) else 0
        except OSError:
            since = 0
        e = restart((lambda a: start_engine(a, dict(env))) if env else start_engine, args, what, say, report)
        if e is None:
            return None
        try:
            s = Session(e, ids_list, cancel_event)
            s.warm_up(1)
            out = {"rates": [s.rate(max_new=HY4_MAX_NEW), s.rate(max_new=HY4_MAX_NEW)]}
            if with_read and long_prompt is not None:
                out["read"] = read_rate(e, long_prompt, reads)
            threads = log_find(log, since, r"\[cpuexp\] (\d+) pool threads")
            chunk = log_find(log, since, r"\[plan\][^\n]*? chunk (\d+)")
            if threads:
                out["threads"] = int(threads)
            if chunk:
                out["chunk"] = int(chunk)
            say(f"    {what}: {statistics.median(out['rates']):.1f} tok/s" +
                (f", prompt read {out['read']:.0f} tok/s" if out.get("read") else ""))
            return out
        except CalibrationCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the engine died mid-measurement: this candidate loses (#1337)
            say(f"    the engine died while measuring {what}: {first_line(exc)} - this candidate is dropped")
            report.setdefault("failed_starts", {})[what] = first_line(exc)
            return None
        finally:
            close(e)

    def stage(name, values, cur, label, setting, with_read=False, cur_result=None, choose=None):
        """Every value against the current one (a restart each; the current one's measurement is reused when given),
        then the winner and the current value once more each.  `setting(v)` gives (args, env) for a value; `choose(got)`
        picks from the measurements (default: decode speed).  Returns (value kept, its measurement)."""
        choose = choose or (lambda g: pick({k: r["rates"] for k, r in g.items()}, cur))
        got = {}
        total = len(values)
        _progress(progress, name, 0, total)
        for i, v in enumerate(values, 1):
            _check_cancel(cancel_event)
            if v == cur and cur_result is not None:
                got[v] = cur_result
                say(f"    {label(v)}: {statistics.median(cur_result['rates']):.1f} tok/s (as measured)")
            else:
                say(f"  Measuring {label(v)} (restarts the engine) ...")
                r = try_value(*setting(v), label(v), with_read)
                if r:
                    got[v] = r
            _progress(progress, name, i, total)
        best = choose(got) if cur in got else cur
        if best != cur:                         # a second start of both: one start can be ~10% off
            for v in (cur, best):
                _check_cancel(cancel_event)
                say(f"  Measuring {label(v)} again (restarts the engine) ...")
                r = try_value(*setting(v), label(v) + " (again)", with_read)
                if r is None:
                    continue
                got[v] = {**got[v], "rates": got[v]["rates"] + r["rates"]}
                if r.get("read") and got[v].get("read"):
                    got[v]["read"] = (got[v]["read"] + r["read"]) / 2
            best = choose(got)
        report[name] = {str(k): v for k, v in got.items()}
        return best, got.get(best)

    # 0. the config as it is: the baseline, and the engine's own thread count and prompt chunk from its log
    _progress(progress, "loading", 0, 1)
    say("  Loading the model for the measurements ...")
    res = try_value(cur_args, cur_env, "the config's settings", with_read=True)
    _progress(progress, "loading", 1, 1)
    if res is None:
        raise RuntimeError("the engine did not start with the config's settings: " +
                           str((report.get("failed_starts") or {}).get("the config's settings", "")))
    # 1. the CPU threads (no CPU pool, every expert in VRAM: nothing to tune)
    d_threads = res.get("threads")
    if d_threads:
        report["default_threads"] = d_threads
        threads, r = stage("cpu_workers", hy4_threads(d_threads, extra_workers), d_threads,
                           lambda v: f"{v} CPU threads", lambda v: (cur_args, {**cur_env, HY4_THREADS: str(v)}),
                           with_read=True, cur_result=res)
        cur_env[HY4_THREADS] = env_out[HY4_THREADS] = str(threads)     # always written: a calibration's value stays
        res = r or res
    else:
        _progress(progress, "cpu_workers", 1, 1)
        say("  No CPU expert pool in the engine's log (every expert in VRAM?): not tuning the CPU threads.")
    # 2. DFly2 drafting against none
    draft_cur = arg_value(cur_args, "--draft") or "off"
    if drafter or draft_cur != "off":
        vals = list(dict.fromkeys([draft_cur, "dfly2", "off"]))
        draft, r = stage("drafting", vals, draft_cur, lambda v: f"drafting {v}",
                         lambda v: (with_arg(cur_args, "--draft", v), cur_env), with_read=True, cur_result=res)
        if draft != draft_cur:
            cur_args = with_arg(cur_args, "--draft", draft)
            settings["--draft"] = draft
        res = r or res
    else:
        _progress(progress, "drafting", 1, 1)
        say("  This engine has no drafter (DFly2): not measuring drafting.")
    # 3. the prompt chunk: the fastest decode among the chunks that keep Q36_MIN_READ of the current prompt read speed;
    # with no decode winner, the fastest prompt read among those within MIN_GAIN of the current decode speed
    chunk_cur = arg_value(cur_args, "--chunk") or "auto"
    planned = str(res.get("chunk") or "") if chunk_cur == "auto" else ""
    chunk_vals = [chunk_cur] + (["auto"] if chunk_cur != "auto" else []) + \
        [c for c in HY4_CHUNKS if c not in (chunk_cur, planned)]

    def choose_chunk(got):
        base = got[chunk_cur]
        floor = Q36_MIN_READ * base.get("read", 0.0)
        ok = {k: r for k, r in got.items() if k == chunk_cur or r.get("read", 0.0) >= floor}
        for k in got.keys() - ok.keys():
            say(f"    prompt chunk {k} reads prompts at {got[k].get('read', 0.0):.0f} against {base.get('read', 0.0):.0f}"
                " tok/s: not considered")
        best = pick({k: r["rates"] for k, r in ok.items()}, chunk_cur)
        if best != chunk_cur or not base.get("read"):
            return best
        dec0 = statistics.median(base["rates"])
        near = {k: r for k, r in ok.items() if r.get("read") and statistics.median(r["rates"]) >= dec0 * (1.0 - MIN_GAIN)}
        fast = max(near, key=lambda k: near[k]["read"])
        return fast if near[fast]["read"] > base["read"] * (1.0 + MIN_GAIN) else chunk_cur

    chunk, r = stage("prompt_chunk", chunk_vals, chunk_cur,
                     lambda v: f"prompt chunk {v}" + (f" (the engine's plan: {planned})" if v == "auto" and planned else ""),
                     lambda v: (with_arg(cur_args, "--chunk", None if v == "auto" else v), cur_env),
                     with_read=True, cur_result=res, choose=choose_chunk)
    if chunk != chunk_cur:
        settings["--chunk"] = chunk
        res = r or res
    report["seconds"] = round(time.time() - t0)
    report["tok_s"] = round(statistics.median(res["rates"]), 1) if res else None
    _check_cancel(cancel_event)
    return {"settings": settings, "env": env_out, "report": report}


# ---- The attention pair: two engine environment variables, read at start, so a restart each.  They are one choice, not two checks:
# ATTN_PAIR_PRE75 (lane-cell off, PRE75 on) against ATTN_PAIR_DEFAULT (lane-cell on, PRE75 off).  Only the engines that read them
# (ATTN_PAIR_ARCHES); the winner is written to the config's "env" either way, so the choice is explicit.
ATTN_PAIR_ARCHES = ("qwen4exp_q4_lite",)
ATTN_PAIR_DEFAULT = {"STRATA_ATTN_LANECELL": "1", "STRATA_ATTN_PRE75": "0", "STRATA_ATTN_PRE75_SLOTS": "0"}
ATTN_PAIR_PRE75 = {"STRATA_ATTN_LANECELL": "0", "STRATA_ATTN_PRE75": "1", "STRATA_ATTN_PRE75_SLOTS": "1"}
ATTN_PAIR_KEYS = tuple(ATTN_PAIR_DEFAULT)
ATTN_PAIR_ROUNDS = 2               # starts per candidate, alternating order (each start gives two rates)


def measure_attn_pair(tuned: list[str], start_engine, env: dict, ids_list, say, report, cancel_event=None):
    """Returns (the pair's variables to write, the winner's median decode rate or None).  The PRE75 pair is kept only when
    it beats the default by more than MIN_GAIN in the medians (pick)."""
    cands = {"default": ATTN_PAIR_DEFAULT, "pre75": ATTN_PAIR_PRE75}
    by: dict = {k: [] for k in cands}
    for r in range(ATTN_PAIR_ROUNDS):
        for k in (("default", "pre75") if r % 2 == 0 else ("pre75", "default")):
            _check_cancel(cancel_event)
            say(f"  Measuring the attention pair {k} (restarts the engine) ...")
            got: dict = {}
            measure_candidate(lambda a, p=cands[k]: start_engine(a, {**env, **p}), tuned, f"attention pair {k}", say, report,
                              got, k, ids_list, cancel_event=cancel_event)
            by[k] += got.get(k, [])
    report["attn_pair"] = {k: v for k, v in by.items()}
    chosen = pick(by, "default")
    return cands[chosen], (statistics.median(by[chosen]) if by[chosen] else None)


def first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__

def fork_is_unsafe(args) -> bool:
    """The shared-expert fork (STRATA_SH_STREAM) with KV streaming on Windows: the one combination that has made an engine fail on its first
    request (#3895, an RX 6900 XT). Not measured there; a person can still set the variable."""
    return sys.platform == "win32" and arg_value(args, "--kv-resident") is not None


def restart(start_engine, args, what, say, report):
    """#1337: a later step's engine start that fails is a candidate that loses, not a failed run: what the earlier
    steps measured (and the settings they chose) must survive it.  Returns the engine, or None after saying why and
    noting it in report["failed_starts"].  (The first start, for steps 1-3, is not covered: with no engine there is
    nothing measured.)"""
    try:
        return start_engine(args)
    except Exception as e:  # noqa: BLE001 - whatever the start raised (RuntimeError, EngineDied, OSError ...)
        why = first_line(e)
        say(f"    the engine did not start for {what}: {why} - this candidate is dropped, the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
        return None


def measure_candidate(start_engine, args, what, say, report, by: dict, key, ids_list, max_new: int | None = None,
                      cancel_event=None):
    """One restart-and-measure candidate (#1337): a start that fails and an engine that exits mid-measurement are
    both that candidate losing - `by[key]` gets its two rates, or report["failed_starts"] its reason.  Everything
    measured earlier and the other candidates survive.  An operator cancel is not a candidate death: it raises."""
    e = restart(start_engine, args, what, say, report)
    if e is None:
        return
    try:
        s = Session(e, ids_list, cancel_event)
        s.warm_up(1)
        by[key] = [s.rate(max_new=max_new), s.rate(max_new=max_new)]
        say(f"    {what}: {statistics.median(by[key]):.1f} tok/s")
    except CalibrationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - the engine died mid-measurement: this candidate loses (#1337)
        why = first_line(exc)
        say(f"    the engine died while measuring {what}: {why} - this candidate is dropped, "
            "the earlier results are kept")
        report.setdefault("failed_starts", {})[what] = why
    finally:
        close(e)


def close(eng):
    proc = getattr(eng, "proc", None)
    if proc is None:
        return
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        proc.wait(60)
    except Exception:
        proc.kill()


DEFAULTS = {"--pcie-frac": None, "--spec-min-p": "0.5", "--pool-workers": None,   # None: the engine's own choice
            "--adapt-every": None, "--adapt-swaps": None, "--adapt-decay": None, "--prefill-pipe": None}


def apply(args: list[str], settings: dict, arch: str | None = None) -> list[str]:
    """`args` with the calibrated settings; a setting the calibration did not change goes back to the product
    default (setup's --spec-min-p 0.5, the engine's own PCIe share and worker count), so an older calibration's
    values never linger.  A Qwen3.6-A3B config (--mtp N) is tuned against its own current values, so only the settings
    the calibration changed are written and nothing else is added or reset."""
    out = list(args)
    if arch == "hy4flash":                            # Hy4-Flash: only what was measured; chunk "auto" is no flag
        for flag, v in settings.items():
            out = with_arg(out, flag, None if (flag == "--chunk" and v == "auto") else v)
        return out
    if is_q36(out, settings) or is_inkling(arch):     # Inkling: likewise, only what was measured (no Flash-Next flags)
        for flag, v in settings.items():
            out = with_arg(out, flag, v)
        return out
    for flag, default in DEFAULTS.items():
        out = with_arg(out, flag, settings.get(flag, default))
    return out


ENV_KEYS = (SH_STREAM, HY4_THREADS, *ATTN_PAIR_KEYS)


def apply_env(env: dict | None, calibrated: dict | None) -> dict:
    """The config's "env" with a calibration's engine variables: the ones it chose are set, the others in ENV_KEYS are
    removed (back to the engine's default), so an older calibration's choice never lingers."""
    out = {k: v for k, v in (env or {}).items() if k not in ENV_KEYS}
    out.update(calibrated or {})
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: calibrate.py <strata-*.json>")
    res = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")))
    print(json.dumps(res, indent=1))
