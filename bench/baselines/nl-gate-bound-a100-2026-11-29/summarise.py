"""Mean CUDA-event ms of nl_gate / linear / total over calls 3-7 of a TM_PROFILE log (profile_gate.py)."""
import re, sys
for f in sys.argv[1:]:
    txt = open(f).read()
    n = re.search(r"atoms (\d+) precision (\w+)", txt)
    calls = re.split(r"=== call (\d+)\n", txt)[1:]
    acc = {}
    k = 0
    for i in range(0, len(calls), 2):
        if int(calls[i]) < 3:
            continue
        k += 1
        for name in ("fwd nl_gate", "bwd nl_gate", "fwd linear", "bwd linear"):
            m = re.search(rf"cuda {name}\s+([\d.]+) ms", calls[i + 1])
            acc[name] = acc.get(name, 0) + (float(m.group(1)) if m else 0)
        tot = [float(x) for x in re.findall(r"cuda TOTAL\s+([\d.]+) ms", calls[i + 1]) if float(x) > 0]
        acc["total"] = acc.get("total", 0) + tot[-1]
    a = {key: v / k for key, v in acc.items()}
    print(f"{n.group(2)} {int(n.group(1)):6d} atoms: fwd nl_gate {a['fwd nl_gate']:.3f}  bwd nl_gate {a['bwd nl_gate']:.3f}  "
          f"fwd linear {a['fwd linear']:.3f}  bwd linear {a['bwd linear']:.3f}  device total {a['total']:.3f} ms  "
          f"fwd gate share {100 * a['fwd nl_gate'] / a['total']:.1f}%")
