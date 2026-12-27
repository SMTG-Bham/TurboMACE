"""Optional Linux amdgpu samples outside HIP benchmark workers' timing windows.

Busy counters are point observations on a physical device. Zero samples
cannot rule out activity between observations or guarantee exclusive use.
"""

from pathlib import Path
import re
import sys
import time

MARKER = "TM_BENCH_HIP_IDLE_SAMPLES"
PCI_DEVICES = Path("/sys/bus/pci/devices")
BUS_ID = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
SAMPLES = 4
INTERVAL = .25


def _sample(directory):
    # Give the previous kernels time to leave the driver's activity window.
    time.sleep(INTERVAL)
    value = (directory / "gpu_busy_percent").read_text().strip()
    if not re.fullmatch(r"[0-9]{1,3}", value) or int(value) > 100:
        raise ValueError(f"invalid gpu_busy_percent at {directory}: {value!r}")
    return int(value)


def bracket(device, run):
    """Run a single isolated worker only after checking the GPU it will actually use."""
    if not sys.platform.startswith("linux"):
        raise ValueError("HIP idle samples require Linux amdgpu sysfs")
    match = re.fullmatch(r"hip(?::([0-9]+))?", device)
    if not match:
        raise ValueError("idle samples require a HIP device")

    from turbomace._hip_backend import load_backend

    backend = load_backend()
    if not hasattr(backend, "pci_bus_id"):
        raise ValueError("rebuild the HIP extension to resolve PCI bus IDs")
    index = int(match[1] or 0)
    address = backend.pci_bus_id(index).lower()
    if not BUS_ID.fullmatch(address):
        raise ValueError(f"invalid HIP PCI address {address!r}")
    directory = PCI_DEVICES / address
    if (directory / "vendor").read_text().strip().lower() != "0x1002":
        raise ValueError(f"expected an AMD device at {address}")
    record = dict(index=index, pci_bus_id=address, interval_s=INTERVAL, source="amdgpu/gpu_busy_percent")
    result = {}
    for key in ("before", "after"):
        samples = [_sample(directory) for _ in range(SAMPLES)]
        record[key] = samples
        if any(samples):
            result.update(status="error", error=f"GPU busy {key} HIP benchmark at {address}: {samples}%")
            break
        if key == "before":
            result = run()
            if result["status"] != "success":
                break
    result["hip_idle_samples"] = record
    return result


def valid(record, device):
    """Require positive evidence for both windows, even when comparing saved reports."""
    if not isinstance(record, dict) or not re.fullmatch(r"hip(?::[0-9]+)?", device):
        return False
    address = record.get("pci_bus_id")
    return (isinstance(address, str) and BUS_ID.fullmatch(address) is not None
            and type(record.get("index")) is int and record["index"] == int(device.partition(":")[2] or 0)
            and record.get("source") == "amdgpu/gpu_busy_percent" and record.get("interval_s") == INTERVAL
            and all(isinstance(record.get(key), list) and len(record[key]) == SAMPLES
                    and all(type(value) is int and value == 0 for value in record[key])
                    for key in ("before", "after")))
