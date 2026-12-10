"""Run the DoMore-v1-PCa prognosis pipeline for multiple patients."""

import argparse
import asyncio
from contextlib import suppress
import csv
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

if __package__:
    from .run_domore_prognosis import ROOT, StageError, log_status
    from .summarize_prognosis import combine_patient_reports
else:
    from run_domore_prognosis import ROOT, StageError, log_status
    from summarize_prognosis import combine_patient_reports


class BatchInterrupted(Exception):
    def __init__(self, signum):
        super().__init__(f"interrupted by {signum.name}")
        self.returncode = 128 + signum


def load_patients(input_list):
    patients = {}
    with input_list.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)) or not {"patient_id", "scan_location"} <= set(fields):
            raise ValueError("expected columns patient_id and scan_location")
        for row in rows:
            patient_id = row["patient_id"]
            scan_location = row["scan_location"]
            if None in row:
                raise ValueError(f"line {rows.line_num}: more fields than column headers")
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", patient_id or ""):
                raise ValueError(f"line {rows.line_num}: patient_id must be a filename-safe identifier")
            if not (scan_location or "").strip():
                raise ValueError(f"line {rows.line_num}: scan_location is required")
            slide = Path(scan_location).expanduser().absolute()
            if not slide.is_file():
                raise ValueError(f"line {rows.line_num}: slide file not found: {slide}")
            patients.setdefault(patient_id, []).append(str(slide))
    if not patients:
        raise ValueError("no slides listed")
    return patients


def validate_gpus(gpus):
    if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        raise ValueError("GPUS must list distinct non-negative host GPU indices")
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, check=True, timeout=5)
        available = {int(index) for index in result.stdout.splitlines() if index.strip()}
    except (OSError, subprocess.SubprocessError, ValueError):
        return
    missing = sorted(set(gpus) - available)
    if missing:
        raise ValueError(f"Configured host GPU indices not found: {', '.join(map(str, missing))}")


def patient_command(args, patient_id, slides, gpu):
    command = [sys.executable, "-B", "scripts/run_domore_prognosis.py", "--input", *slides,
               "--unit-key", patient_id, "--output", args.output_root / patient_id,
               "--gpu", str(gpu), "--batch-size", str(args.batch_size)]
    if args.segmentation_fast_merge:
        command.append("--segmentation-fast-merge")
    if args.keep_segmentation_artifacts:
        command.append("--keep-segmentation-artifacts")
    if len(slides) == 1:
        command.extend(("--segmentation-tiling-read-workers", str(args.read_workers)))
    return command


def signal_group(group, signum):
    with suppress(ProcessLookupError):
        os.killpg(group, signum)


def stop_batch_containers(batch_label, log):
    try:
        containers = subprocess.run(
            ["docker", "ps", "--all", "--quiet", "--filter", f"label={batch_label}"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.split()
        if containers:
            log_status(log, f"Stopping {len(containers)} remaining batch container(s)")
            subprocess.run(["docker", "rm", "--force", *containers],
                           capture_output=True, text=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        log_status(log, f"Could not clean up containers with label {batch_label}: {error}")


async def run_patients(args, patients, log):
    pending = iter(patients.items())
    groups = set()
    stopping = asyncio.Event()
    interrupted_by = None
    failure = None
    loop = asyncio.get_running_loop()
    batch_label = f"org.icgi.domore.batch={uuid4().hex}"
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "DOMORE_PIPELINE_BATCH_LABEL": batch_label}

    def interrupt(signum):
        nonlocal interrupted_by
        if interrupted_by is None:
            interrupted_by = signum
            stopping.set()

    def record_failure(message, returncode):
        nonlocal failure
        if failure is None:
            failure = StageError(message, returncode)
        log_status(log, message)

    async def worker(gpu):
        while not stopping.is_set() and failure is None:
            job = next(pending, None)
            if job is None:
                return
            patient_id, slides = job
            label = f"Patient {patient_id} (GPU {gpu}, {len(slides)} slide(s))"
            started = time.monotonic()
            log_status(log, f"{label} started")
            try:
                process = await asyncio.create_subprocess_exec(
                    *patient_command(args, patient_id, slides, gpu), cwd=ROOT, env=env,
                    start_new_session=True, stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                )
            except OSError as error:
                record_failure(f"{label} failed to start: {error}", 1)
                return
            groups.add(process.pid)
            if stopping.is_set():
                signal_group(process.pid, interrupted_by or signal.SIGTERM)
            assert process.stdout is not None
            async for raw in process.stdout:
                message = f"[{patient_id} GPU {gpu}] " + raw.decode("utf-8", errors="replace").rstrip("\n")
                print(message, file=log, flush=True)
                print(message, flush=True)
            returncode = await process.wait()
            if not stopping.is_set():
                groups.remove(process.pid)
                elapsed = time.monotonic() - started
                if returncode:
                    record_failure(f"{label} failed (exit code {returncode}) after {elapsed:.1f}s", returncode)
                else:
                    log_status(log, f"{label} completed in {elapsed:.1f}s")

    signals = (signal.SIGINT, signal.SIGTERM)
    for signum in signals:
        loop.add_signal_handler(signum, interrupt, signum)
    workers = [asyncio.create_task(worker(gpu)) for gpu in args.gpus[:len(patients)]]
    finished = asyncio.gather(*workers)
    stop_requested = asyncio.create_task(stopping.wait())
    try:
        await asyncio.wait((finished, stop_requested), return_when=asyncio.FIRST_COMPLETED)
        if interrupted_by is not None:
            raise BatchInterrupted(interrupted_by)
        await finished
        if failure is not None:
            raise failure
    finally:
        stop_requested.cancel()
        try:
            if groups or any(not task.done() for task in workers):
                stopping.set()
                for group in groups:
                    signal_group(group, interrupted_by or signal.SIGTERM)
                await asyncio.wait(workers, timeout=5)
                for group in groups:
                    signal_group(group, signal.SIGKILL)
            await asyncio.gather(finished, stop_requested, *workers, return_exceptions=True)
            if stopping.is_set():
                stop_batch_containers(batch_label, log)
        finally:
            for signum in signals:
                loop.remove_signal_handler(signum)


def run_batch(args, patients):
    output_root = args.output_root
    log_path = output_root / "pipeline.log"
    report_path = output_root / "prognosis.csv"
    if log_path.name in patients or report_path.name in patients:
        raise ValueError("patient_id cannot be pipeline.log or prognosis.csv")
    for path in (report_path, log_path, *(output_root / patient_id for patient_id in patients)):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}. Archive it or choose a fresh OUTPUT_ROOT.")
    output_root.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        started = time.monotonic()
        gpu_list = ", ".join(map(str, args.gpus))
        log_status(log, f"Batch started: {len(patients)} patient(s) from {args.input_list}; "
                        f"host GPUs: {gpu_list}; log: {log_path}")
        try:
            asyncio.run(run_patients(args, patients, log))
            report_path = combine_patient_reports(output_root, patients)
        except BatchInterrupted as error:
            log_status(log, f"Batch {error} after {time.monotonic() - started:.1f}s")
            raise
        except KeyboardInterrupt:
            log_status(log, f"Batch interrupted after {time.monotonic() - started:.1f}s")
            raise
        except (csv.Error, OSError, RuntimeError, ValueError) as error:
            log_status(log, f"Batch failed after {time.monotonic() - started:.1f}s: {error}", echo=False)
            raise
        log_status(log, f"Batch completed in {time.monotonic() - started:.1f}s; report: {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-list", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--read-workers", type=int, choices=(1, 2), required=True)
    parser.add_argument("--segmentation-fast-merge", action="store_true")
    parser.add_argument("--keep-segmentation-artifacts", action="store_true",
                        help="Archive segmentation intermediates for each patient")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    os.umask(0o077)
    try:
        validate_gpus(args.gpus)
        args.input_list = args.input_list.expanduser()
        args.output_root = args.output_root.expanduser().absolute()
        try:
            patients = load_patients(args.input_list)
        except (csv.Error, OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"{args.input_list}: {error}") from error
        run_batch(args, patients)
    except BatchInterrupted as error:
        return error.returncode
    except KeyboardInterrupt:
        return 130
    except StageError as error:
        print(f"Batch error: {error}", file=sys.stderr)
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except (csv.Error, OSError, RuntimeError, ValueError) as error:
        print(f"Batch error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())