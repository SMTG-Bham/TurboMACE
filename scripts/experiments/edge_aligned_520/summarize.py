"""Read workloads.py JSON lines and print two balanced rounds per workload."""
import collections
import json
import statistics
import sys


def summarize(stream):
    arms = collections.defaultdict(list)
    for line in stream:
        row = json.loads(line)
        if "mode" in row:
            arms[(row["test"], row["n"], row["mode"])].append(row)
        else:
            for k in ("drift", "score", "max_force_error", "max_force_spread"):
                row.pop(k, None)
            print(json.dumps(row))
    assert len(arms) == 13
    print()
    print("| Test | Atoms | Arm | Wall µs, runs 1 / 2 | Time saved | Atom-steps/s | Torch peak MiB | RSS MiB | GPU used MiB |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (name, n, mode), rows in arms.items():
        assert len(rows) == 2
        base = statistics.mean(r["wall_us"] for r in arms[name, n, 0])
        wall = statistics.mean(r["wall_us"] for r in rows)
        speed = n * rows[0]["steps"] * 1e6 / wall
        a, b = [r["wall_us"] for r in rows]
        alloc = max(r["torch_peak_bytes"] for r in rows) / 2**20
        rss = max(r["rss_kib"] for r in rows) / 1024
        used = max(r["device_used_bytes"] for r in rows) / 2**20
        print(f"| {name} | {n} | {mode} | {a:.2f} / {b:.2f} | {100 * (1 - wall / base):+.2f}% | "
              f"{speed:,.0f} | {alloc:.1f} | {rss:.0f} | {used:.1f} |")


if __name__ == "__main__":
    summarize(sys.stdin)
