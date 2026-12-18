"""FlashInfer's managed autotune store (0.7.6.post1, `flashinfer/autotune_cache.py`): the
winners one deployment tuned, and a pinned store built from several deployments.

The store is `<root>/v2/<environment hash>/entries/<operation hash>.json`, one file per
tuned operation: `{"key": str(key_fields), "runner": ..., "tactic": ..., "key_fields":
...}`, where `key_fields` is `(op, runner class, nearest profile shapes, extras)` encoded
with `{"__tuple__": [...]}` and `{"__dtype__": ...}`. The CuTe-DSL experts tune one entry
per token bucket and Frost one per exact batch size, each keyed by the first input's rows.

A pinned store holds, for every operation, the tactic most deployments chose. Copied into
a fresh deployment's autotune directory, every lookup hits it, so FlashInfer profiles
nothing; the worker extension then compiles each bucket's tactic before graph capture.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

FROST = "moe_frost_low_latency"
CUTEDSL = "run_moe_sm90"


def _plain(v):
    if isinstance(v, dict):
        if "__tuple__" in v:
            return [_plain(i) for i in v["__tuple__"]]
        if "__dtype__" in v:
            return "dtype:" + v["__dtype__"]
        return {k: _plain(i) for k, i in v.items()}
    if isinstance(v, list):
        return [_plain(i) for i in v]
    return v


def kind(op):
    if op.startswith(FROST):
        return "frost"
    return "cutedsl" if CUTEDSL in op else "other"


def entry_row(path, entry):
    """One stored winner. Entries without structural key fields keep only the raw key."""
    fields = _plain(entry.get("key_fields"))
    op = runner = tokens = profile = None
    if isinstance(fields, list) and len(fields) >= 3:
        op, runner, profile = fields[0], fields[1], fields[2]
        first = profile[0] if profile else None
        if isinstance(first, list) and first and isinstance(first[0], int):
            tokens = first[0]
    return dict(env=path.parent.parent.name, file=path.stem, op=op, kind=kind(op or ""),
                runner=runner or entry.get("runner"), tokens=tokens, tactic=entry.get("tactic"),
                profile=profile, key=entry.get("key"))


def entries(root):
    """Every winner in a store, sorted by operation then batch size."""
    rows = []
    for path in sorted(Path(root).glob("v2/*/entries/*.json")):
        rows.append(entry_row(path, json.loads(path.read_text())))
    return sorted(rows, key=lambda r: (r["kind"], str(r["op"]), r["tokens"] or 0, r["file"]))


def table(rows):
    """Compact view for the deployment record: tactic per kind and batch size."""
    return [dict(kind=r["kind"], op=r["op"], tokens=r["tokens"], tactic=r["tactic"],
                 file=r["file"], env=r["env"]) for r in rows]


def snapshot(root, dest):
    """Copies a deployment's store out of its temporary directory."""
    src = Path(root) / "v2"
    if src.is_dir():
        shutil.copytree(src, Path(dest) / "v2", dirs_exist_ok=True)


def _tactic_id(tactic):
    return json.dumps(tactic, sort_keys=True)


def build(sources, dest):
    """Writes a store whose every entry is the tactic most sources chose for it.

    Ties go to the earliest source. Each written file is a source's file verbatim, so its
    key, structural fields and profiling policy stay consistent with the tactic."""
    votes, files, manifests = {}, {}, {}
    for src in sources:
        for path in sorted(Path(src).glob("v2/*/entries/*.json")):
            env = path.parent.parent.name
            manifests.setdefault(env, path.parent.parent / "manifest.json")
            text = path.read_text()
            tid = _tactic_id(json.loads(text).get("tactic"))
            votes.setdefault((env, path.stem), Counter())[tid] += 1
            files.setdefault((env, path.stem, tid), text)
    if not votes:
        raise ValueError(f"No autotune entries under {list(map(str, sources))}")
    dest = Path(dest)
    chosen = []
    for (env, stem), count in sorted(votes.items()):
        order = [tid for (e, s, tid) in files if (e, s) == (env, stem)]
        best = max(count.values())
        tid = next(t for t in order if count[t] == best)
        out = dest / "v2" / env / "entries" / f"{stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(files[env, stem, tid])
        row = entry_row(out, json.loads(out.read_text()))
        chosen.append(dict(table([row])[0], votes=best, sources=sum(count.values()),
                           alternatives=len(count)))
    for env, manifest in manifests.items():
        if manifest.exists():
            shutil.copy2(manifest, dest / "v2" / env / "manifest.json")
    (dest / "pinned.json").write_text(json.dumps(chosen, indent=1, sort_keys=True) + "\n")
    return chosen


def verify(pinned, deployed):
    """Problems if a deployment did not serve exactly the pinned winners: a changed
    tactic, a missing entry, or an entry it tuned itself (a lookup that missed)."""
    want = {(r["env"], r["file"]): r["tactic"] for r in entries(pinned)}
    got = {(r["env"], r["file"]): r for r in entries(deployed)}
    problems = []
    for key, tactic in want.items():
        if key not in got:
            problems.append(f"missing {key}")
        elif _tactic_id(got[key]["tactic"]) != _tactic_id(tactic):
            problems.append(f"changed {key}: {got[key]['tactic']} != {tactic}")
    for key in sorted(set(got) - set(want)):
        r = got[key]
        problems.append(f"tuned {r['op']} tokens={r['tokens']} -> {r['tactic']}")
    return problems


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, nargs="+", required=True,
                   help="store snapshots, or directories of them")
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()

    def order(d):
        head = d.name.split("_")[0]
        return (int(head) if head.isdigit() else float("inf"), d.name)

    sources = []
    for s in a.sources:
        sources += [s] if (s / "v2").is_dir() else sorted(
            (d for d in s.iterdir() if d.is_dir()), key=order)
    rows = build(sources, a.dest)
    split = Counter((r["kind"], r["alternatives"] > 1) for r in rows)
    print("pinned", len(rows), "entries from", len(sources), "stores", dict(split), flush=True)
    for r in rows:
        if r["kind"] != "other":
            print(" ", r["kind"], r["tokens"], r["tactic"], f"{r['votes']}/{r['sources']}",
                  flush=True)
