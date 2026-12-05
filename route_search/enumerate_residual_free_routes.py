"""Finite residual-free route enumeration and structural audit.

Python >=3.9; standard library only. This is NOT a training program.

Grammar: ordered stages; each stage is a multiset of nonempty serial
branches; each block label appears exactly twice globally. Adjacent
single-branch stages are contracted. Branch permutations and global
renaming of exchangeable block labels are quotiented out.

The quotient is a topology/architecture-family equivalence, not equality
for one fixed assignment of independently initialized block parameters.
Duplicate identical branches are retained, and branch means have no extra
normalization/nonlinearity. General nested series-parallel graphs and
arbitrary directed acyclic graphs are outside this grammar.
"""
import argparse
import hashlib
import itertools
import json
import time
from collections import Counter
from pathlib import Path


def enumerate_cells(n):
    alphabet = tuple(range(n))
    # First-appearance ordering removes redundant flattened labelings.
    words = sorted(w for w in set(itertools.permutations(alphabet * 2))
                   if tuple(dict.fromkeys(w)) == alphabet)
    candidates = set()
    # 0: continue branch, 1: start parallel branch, 2: next serial stage.
    for w in words:
        for boundaries in itertools.product(range(3), repeat=2 * n - 1):
            start = 0
            branches = []
            cells = []
            for i, boundary in enumerate(boundaries, 1):
                if boundary:
                    branches.append(w[start:i])
                    start = i
                    if boundary == 2:
                        cells.append(tuple(sorted(branches)))
                        branches = []
            branches.append(w[start:])
            cells.append(tuple(sorted(branches)))
            if any(len(a) == len(b) == 1 for a, b in zip(cells, cells[1:])):
                continue
            candidates.add(tuple(cells))
    relabelings = list(itertools.permutations(alphabet))
    canonical = set()
    while candidates:
        topology = candidates.pop()
        orbit = {tuple(tuple(sorted(tuple(p[i] for i in branch)
                                    for branch in stage))
                       for stage in topology)
                 for p in relabelings}
        candidates.difference_update(orbit)
        canonical.add(min(orbit))
    return sorted(canonical)


def has_revisit(topology):
    """Whether at least one input-output path repeats a physical block."""
    seen = set()
    for stage in topology:
        if any(len(set(branch)) < len(branch) for branch in stage):
            return True
        used = {i for branch in stage for i in branch}
        if seen & used:
            return True
        seen.update(used)
    return False


def explicit_path_audit(topology):
    """Independent path enumeration used to check the cheap diagnostics."""
    paths = [tuple(i for branch in choice for i in branch)
             for choice in itertools.product(*topology)]
    return {
        "has_path_revisit": any(len(path) != len(set(path)) for path in paths),
        "min_serial_depth": min(map(len, paths)),
        "max_serial_depth": max(map(len, paths)),
        "paths": len(paths),
    }


def record(n, topology):
    counts = Counter(i for stage in topology for branch in stage for i in branch)
    assert counts == Counter({i: 2 for i in range(n)})
    assert all(stage and all(branch for branch in stage) for stage in topology)
    assert not any(len(a) == len(b) == 1 for a, b in zip(topology, topology[1:]))
    stages = [["".join(chr(65 + i) for i in branch) for branch in stage]
              for stage in topology]
    key = json.dumps(stages, separators=(",", ":"))
    row = {
        "id": f"M{n}-" + hashlib.sha256(key.encode()).hexdigest()[:20],
        "physical_blocks": n,
        "block_calls": 2 * n,
        "stages": stages,
        "stage_count": len(stages),
        "max_serial_depth": sum(max(map(len, stage)) for stage in topology),
        "min_serial_depth": sum(min(map(len, stage)) for stage in topology),
        "max_parallel_branches": max(map(len, topology)),
        "parallel_stages": sum(len(stage) > 1 for stage in topology),
        "has_path_revisit": has_revisit(topology),
        "duplicate_branch": any(len(set(stage)) < len(stage) for stage in topology),
        "fusion": "mean",
    }
    independent = explicit_path_audit(topology)
    for name in ("has_path_revisit", "min_serial_depth", "max_serial_depth"):
        assert row[name] == independent[name], (row, independent)
    return row


def brute_force_labeled(n):
    """Independent small-n exhaustive labeling, boundary and quotient check.

    Unlike the production enumerator this begins with ALL balanced words,
    then normalizes stage contractions and every global relabeling.
    """
    all_words = set(itertools.permutations(tuple(range(n)) * 2))
    relabelings = tuple(itertools.permutations(range(n)))
    output = set()
    for word in all_words:
        for cuts in itertools.product(range(3), repeat=2 * n - 1):
            stages = [[[]]]
            for index, label in enumerate(word):
                stages[-1][-1].append(label)
                if index < len(cuts):
                    if cuts[index] == 1:
                        stages[-1].append([])
                    elif cuts[index] == 2:
                        stages.append([[]])
            contracted = []
            for stage in stages:
                if len(stage) == 1 and contracted and len(contracted[-1]) == 1:
                    contracted[-1][0].extend(stage[0])
                else:
                    contracted.append(stage)
            representatives = [tuple(tuple(sorted(tuple(p[i] for i in branch)
                                                 for branch in stage))
                                     for stage in contracted)
                               for p in relabelings]
            output.add(min(representatives))
    return sorted(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("residual_free_routes_19714.jsonl"))
    parser.add_argument("--audit-output", type=Path, default=Path("enumeration_audit.json"))
    args = parser.parse_args()
    expected = {2: (28, 23), 3: (617, 587), 4: (19069, 18837)}
    ids = set()
    audit = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for n in expected:
            start = time.monotonic()
            topologies = enumerate_cells(n)
            if n <= 3:
                assert topologies == brute_force_labeled(n)
            rows = [record(n, topology) for topology in topologies]
            recurrent = sum(row["has_path_revisit"] for row in rows)
            assert (len(rows), recurrent) == expected[n]
            for row in rows:
                assert row["id"] not in ids
                ids.add(row["id"])
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            audit[n] = {
                "topologies": len(rows), "path_revisit": recurrent,
                "no_path_revisit": len(rows) - recurrent,
                "duplicate_branch": sum(row["duplicate_branch"] for row in rows),
                "stage_count": dict(sorted(Counter(row["stage_count"] for row in rows).items())),
                "independent_small_n_check": n <= 3,
                "explicit_all_path_diagnostics_checked": True,
                "seconds": time.monotonic() - start,
            }
            print(json.dumps({"n": n, **audit[n]}), flush=True)
    assert len(ids) == 19714
    audit["total"] = len(ids)
    audit["manifest_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Total:", len(ids), "SHA256:", audit["manifest_sha256"], flush=True)


if __name__ == "__main__":
    main()
