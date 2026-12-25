"""Sample NVIDIA devices into the active training Trial's Trackio run."""

from __future__ import annotations

import csv
import importlib
import math
import subprocess
import threading
import time
import warnings
from collections.abc import Iterator
from typing import Any

GPM_METRICS = {
    2: "sm_utilization_percent",
    3: "sm_occupancy_percent",
    5: "tensor_core_utilization_percent",
    10: "dram_bandwidth_utilization_percent",
    20: "pcie_tx_mib_per_sec",
    21: "pcie_rx_mib_per_sec",
    60: "nvlink_rx_mib_per_sec",
    61: "nvlink_tx_mib_per_sec",
}


def _query(*arguments: str) -> str:
    return subprocess.run(
        ["nvidia-smi", *arguments], capture_output=True, text=True, timeout=8, check=True,
    ).stdout


def _device_rows(output: str) -> Iterator[tuple[int, list[str]]]:
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if row and row[0].strip().isascii() and row[0].strip().isdigit():
            yield int(row[0]), row


def _number(value: str) -> float | None:
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) and result >= 0 else None


def _total_flos(state: Any) -> float | None:
    count = getattr(state, "total_flos", None)
    return count if isinstance(count, (int, float)) and math.isfinite(count) and count >= 0 else None


def _readings() -> dict[str, float]:
    output = _query(
        "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,"
        "power.draw,temperature.gpu,clocks.current.sm",
        "--format=csv,noheader,nounits",
    )
    readings: dict[str, float] = {}
    for index, row in _device_rows(output):
        if len(row) != 8:
            continue
        gpu, memory_activity, used, total, power, temperature, sm_clock = map(_number, row[1:])
        prefix = f"gpu/{index}"
        if gpu is not None and gpu <= 100:
            readings[f"{prefix}/utilization_percent"] = gpu
        if memory_activity is not None and memory_activity <= 100:
            readings[f"{prefix}/memory_activity_percent"] = memory_activity
        if used is not None and total is not None and 0 < total and used <= total:
            readings[f"{prefix}/vram_used_percent"] = 100 * used / total
            readings[f"{prefix}/vram_used_mib"] = used
            readings[f"{prefix}/vram_total_mib"] = total
        for name, value in (("power_watts", power), ("temperature_celsius", temperature), ("sm_clock_mhz", sm_clock)):
            if value is not None:
                readings[f"{prefix}/{name}"] = value
    return readings


def _gpm_readings(stopped: threading.Event) -> dict[str, float]:
    try:
        nvml = importlib.import_module("pynvml")
    except ImportError:
        try:
            nvml = importlib.import_module("vllm.third_party.pynvml")
        except ImportError:
            return {}
    try:
        nvml.nvmlInit()
    except (AttributeError, OSError, nvml.NVMLError):
        return {}
    samples: list[tuple[int, Any, Any, Any]] = []
    allocated: list[Any] = []
    readings: dict[str, float] = {}
    try:
        for index in range(nvml.nvmlDeviceGetCount()):
            try:
                device = nvml.nvmlDeviceGetHandleByIndex(index)
                if not nvml.nvmlGpmQueryDeviceSupport(device).isSupportedDevice:
                    continue
                first = nvml.nvmlGpmSampleAlloc()
                allocated.append(first)
                second = nvml.nvmlGpmSampleAlloc()
                allocated.append(second)
                nvml.nvmlGpmSampleGet(device, first)
                samples.append((index, device, first, second))
            except nvml.NVMLError:
                continue
        if not samples or stopped.wait(1):
            return readings
        for index, device, first, second in samples:
            try:
                nvml.nvmlGpmSampleGet(device, second)
                query = nvml.c_nvmlGpmMetricsGet_t()
                query.version = nvml.NVML_GPM_METRICS_GET_VERSION
                query.numMetrics = len(GPM_METRICS)
                query.sample1, query.sample2 = first, second
                for slot, metric in enumerate(GPM_METRICS):
                    query.metrics[slot].metricId = metric
                result = nvml.nvmlGpmMetricsGet(query)
                for metric in result.metrics[:result.numMetrics]:
                    name = GPM_METRICS.get(metric.metricId)
                    value = metric.value
                    if (name and metric.nvmlReturn == nvml.NVML_SUCCESS and math.isfinite(value)
                            and value >= 0 and (not name.endswith("_percent") or value <= 100)):
                        readings[f"gpu/{index}/{name}"] = value
            except nvml.NVMLError:
                continue
    except (AttributeError, nvml.NVMLError):
        pass
    finally:
        for sample in allocated:
            try:
                nvml.nvmlGpmSampleFree(sample)
            except nvml.NVMLError:
                pass
        try:
            nvml.nvmlShutdown()
        except nvml.NVMLError:
            pass
    return readings


def _sm_readings() -> dict[str, float]:
    output = _query("dmon", "-s", "u", "-c", "2", "-d", "1", "--gpm-metrics", "2", "--format", "csv,nounit")
    column = next((
        index
        for row in csv.reader(output.splitlines())
        if row and row[0].lstrip().startswith("#")
        for index, cell in enumerate(row)
        if cell.strip().lower().replace(" ", "").replace("_", "") == "smutil"
    ), None)
    if column is None:
        return {}
    readings: dict[str, float] = {}
    for index, row in _device_rows(output):
        if column < len(row):
            value = _number(row[column])
            if value is not None and value <= 100:
                readings[f"gpu/{index}/sm_utilization_percent"] = value
    return readings


def _warn(message: str) -> None:
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    except RuntimeWarning:
        pass


def sample_gpus(run: Any, stopped: threading.Event, *, interval: float = 5) -> None:
    sm_seen = gpu_seen = False
    try:
        while not stopped.wait(interval):
            readings: dict[str, float]
            try:
                readings = _readings()
            except (OSError, subprocess.SubprocessError):
                readings = {}
            gpm = _gpm_readings(stopped)
            if not stopped.is_set() and not any(key.endswith("/sm_utilization_percent") for key in gpm):
                try:
                    gpm.update(_sm_readings())
                except (OSError, subprocess.SubprocessError):
                    pass
            gpu_seen |= bool(readings)
            sm_seen |= any(key.endswith("/sm_utilization_percent") for key in gpm)
            if not stopped.is_set() and (readings or gpm):
                run.log_system(readings | gpm)
    except Exception:
        _warn("Trackio GPU sample delivery interrupted")
    finally:
        if not gpu_seen:
            _warn("Trackio collected no NVIDIA GPU utilization readings")
        elif not sm_seen:
            _warn("Trackio collected no NVIDIA GPM SM utilization readings")


def attach(trainer: Any) -> threading.Event:
    callback_base = importlib.import_module("transformers").TrainerCallback
    stopped = threading.Event()

    class GpuSystemMetrics(callback_base):
        run: Any = None
        step_started: float | None = None
        previous_start: float | None = None
        step_interval: float | None = None
        flos_at_last_log: float | None = None
        optimizer_seconds_since_log = 0.0
        disabled = False

        def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if not state.is_world_process_zero or self.disabled:
                return
            try:
                if self.run is None:
                    run = importlib.import_module("trackio").context_vars.current_run.get()
                    if run is None:
                        return
                    threading.Thread(target=sample_gpus, args=(run, stopped), daemon=True).start()
                    self.run = run
                    self.flos_at_last_log = _total_flos(state)
                now = time.monotonic()
                self.step_interval = now - self.previous_start if self.previous_start is not None else None
                self.step_started = self.previous_start = now
            except Exception:
                self.disabled = True
                _warn("Trackio GPU sampling could not start")

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if self.step_started is not None:
                elapsed = time.monotonic() - self.step_started
                self.step_started = None
                self.optimizer_seconds_since_log += elapsed
                readings = {"training/optimizer_step_seconds": elapsed}
                if self.step_interval is not None:
                    readings["training/step_interval_seconds"] = self.step_interval
                self._report(readings)

        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
            if not state.is_world_process_zero or self.run is None or self.disabled or not logs or "loss" not in logs:
                return
            total_flos = _total_flos(state)
            previous_flos = self.flos_at_last_log
            elapsed = self.optimizer_seconds_since_log
            self.flos_at_last_log = total_flos
            self.optimizer_seconds_since_log = 0.0
            if previous_flos is not None and total_flos is not None and total_flos > previous_flos and elapsed > 0:
                throughput = (total_flos - previous_flos) / 1e12 / elapsed
                if math.isfinite(throughput):
                    self._report({"training/estimated_tflops": throughput})

        def _report(self, readings: dict[str, float]) -> None:
            try:
                self.run.log_system(readings)
            except Exception:
                self.disabled = True
                _warn("Trackio training performance delivery interrupted")

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            stopped.set()

    trainer.add_callback(GpuSystemMetrics())
    return stopped
