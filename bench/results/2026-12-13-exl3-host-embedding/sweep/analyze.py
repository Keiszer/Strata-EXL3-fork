#!/usr/bin/env python3
"""Summarise the decode sweep: per cell medians over non-degenerate reps, with the
repetition guard that the first sweep needed.

An arm is DEGENERATE when its 512-token output has fewer than 20% distinct tokens or an
adjacent span of 8+ tokens repeated back to back.  Such an arm is listed but excluded from
the medians: on a repeated token the drafter is trivially right, so its throughput measures
degeneracy, not the setting under test.

usage: analyze.py <logdir>
"""
from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

RATE = re.compile(r"^decode\s+(\d+) tokens in ([0-9.]+) ms\s*->\s*([0-9.]+) tok/s", re.M)
SPEC = re.compile(r"^speculation\s+(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) \(([0-9.]+)\), "
                  r"([0-9.]+) tokens per round", re.M)
OUT = re.compile(r"^output\s*:\s*(.*)$", re.M)
HIST = re.compile(r"T(\d+):(\d+)")
MINS = 0.20          # distinct-token floor
REPEAT = 8           # adjacent-repeat span that fails an arm


def longest_repeat(ids: list[int]) -> int:
    best = 0
    for span in (REPEAT, 6, 4, 3, 2):
        for i in range(len(ids) - 2 * span):
            if ids[i:i + span] == ids[i + span:i + 2 * span]:
                return span
    return best


def parse(path: Path) -> dict | None:
    text = path.read_text(errors="replace")
    rate, spec = RATE.search(text), SPEC.search(text)
    if not rate or not spec:
        return None
    ids = [int(x) for x in (OUT.search(text).group(1).split() if OUT.search(text) else [])]
    distinct = len(set(ids)) / len(ids) if ids else 0.0
    repeat = longest_repeat(ids)
    window = HIST.findall(text[text.find("window sizes"):] if "window sizes" in text else "")
    mean_window = (sum(int(k) * int(v) for k, v in window) / sum(int(v) for _, v in window)) if window else 0.0
    return {
        "tokens": int(rate.group(1)),
        "ms": float(rate.group(2)),
        "tok_s": float(rate.group(3)),
        "rounds": int(spec.group(1)),
        "accepted": int(spec.group(3)),
        "offered": int(spec.group(4)),
        "tokens_per_round": float(spec.group(6)),
        "distinct": distinct,
        "repeat": repeat,
        "mean_window": mean_window,
        "degenerate": distinct < MINS or repeat >= REPEAT,
    }


def cell_of(name: str) -> tuple[str, str, str]:
    stem = name[:-4]
    prompt, depths, rep = stem.rsplit("-s", 1)[0], stem.rsplit("-s", 1)[1], ""
    spec, rest = depths.split("-c", 1)
    conf, rep = rest.rsplit("-r", 1)
    return prompt, spec, conf


def main() -> int:
    logdir = Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
    cells: dict[tuple[str, str, str], list[dict]] = {}
    for path in sorted(logdir.glob("*-s*-c*-r*.log")):
        row = parse(path)
        if row is None:
            print(f"! unparsed: {path.name}")
            continue
        cells.setdefault(cell_of(path.name), []).append(row)

    print("# Decode sweep: spec depth x draft confidence, structured prompts\n")
    print(f"Guard: a rep is dropped when distinct < {int(MINS*100)}% or an adjacent {REPEAT}-token span repeats.\n")
    print("| prompt | spec | conf | reps | dropped | **tok/s (median)** | tokens/round | window | accept% | distinct% |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    best: dict[str, tuple[float, str, str]] = {}
    for (prompt, spec, conf), rows in sorted(cells.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), float(kv[0][2]))):
        good = [r for r in rows if not r["degenerate"]]
        drop = len(rows) - len(good)
        if not good:
            print(f"| {prompt} | {spec} | {conf} | {len(rows)} | {drop} | — | — | — | — | — |")
            continue
        rate = st.median(r["tok_s"] for r in good)
        print(f"| {prompt} | {spec} | {conf} | {len(rows)} | {drop} | **{rate:.1f}** | "
              f"{st.median(r['tokens_per_round'] for r in good):.2f} | "
              f"{st.median(r['mean_window'] for r in good):.2f} | "
              f"{100*sum(r['accepted'] for r in good)/max(1,sum(r['offered'] for r in good)):.1f} | "
              f"{100*st.median(r['distinct'] for r in good):.1f} |")
        if prompt not in best or rate > best[prompt][0]:
            best[prompt] = (rate, spec, conf)

    print("\n## Best cell per prompt (healthy reps only)\n")
    print("| prompt | spec | conf | tok/s |")
    print("| --- | ---: | ---: | ---: |")
    for prompt, (rate, spec, conf) in best.items():
        print(f"| {prompt} | {spec} | {conf} | {rate:.1f} |")

    dropped = sum(1 for rows in cells.values() for r in rows if r["degenerate"])
    total = sum(len(rows) for rows in cells.values())
    print(f"\n{dropped} of {total} reps dropped by the guard.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
