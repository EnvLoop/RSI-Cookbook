"""Run the Judge cookbook with one temporary Qwen3.8-27B Inference Job."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from example import PIN, prepare, write_json

MODEL = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
TERMINAL = {"cancelled", "completed", "failed", "succeeded"}


class CommandError(RuntimeError):
    pass


class Run:
    def __init__(self, cli: str, output: Path, connection: dict[str, str]) -> None:
        self.cli = cli
        self.output = output
        self.connection = connection
        self.jobs: dict[str, str] = {}

    def el(self, *command: str) -> dict:
        result = subprocess.run([self.cli, *command, "--json"], env=self.connection, capture_output=True,
                                text=True, check=False, timeout=600 if "--wait" in command else 75)
        if command[:2] == ("job", "get") and result.stdout:
            data = json.loads(result.stdout)
            if data.get("job_id") == command[2] and data.get("status") in TERMINAL:
                return data
        if result.returncode:
            code = next((line for line in result.stderr.splitlines() if line.startswith("Error: ")), "")
            if command[:2] == ("job", "resolve") and code:
                code = " ".join(result.stderr.splitlines()[:2]).strip()
            raise CommandError(f"el {' '.join(command[:2])} exited {result.returncode} {code}")
        return json.loads(result.stdout)

    def find_job(self, kind: str, request_id: str) -> str | None:
        page: tuple[str, ...] = ()
        while True:
            listed = self.el("job", "list", "--type", kind, *page)
            for job in listed["items"]:
                if job.get("request_id") == request_id:
                    return job["job_id"]
            if not (cursor := listed.get("next_cursor")):
                return None
            page = ("--cursor", cursor)

    def submit(self, kind: str, request: dict) -> str:
        path = self.output / f"{kind}-request.json"
        write_json(path, request)
        try:
            receipt = self.el("job", "submit", "--type", kind, "--spec", str(path))
            return self.remember(kind, receipt["job_id"])
        except BaseException as error:
            for attempt in range(3):
                if attempt:
                    time.sleep(3)
                if job_id := self.find_job(kind, request["request_id"]):
                    self.remember(kind, job_id)
                    break
            else:
                print(f"No receipt recovered for {request['request_id']}", flush=True)
            raise error

    def remember(self, kind: str, job_id: str) -> str:
        self.jobs[kind] = job_id
        write_json(self.output / "jobs.json", self.jobs)
        print(f"{kind} {job_id}", flush=True)
        return job_id

    def wait(self, kind: str, timeout: int) -> dict:
        deadline = time.monotonic() + timeout
        previous = None
        while time.monotonic() < deadline:
            job = self.el("job", "get", self.jobs[kind])
            state = (job["status"], (job.get("inference") or {}).get("service_status"))
            if state != previous:
                print(kind, *state, flush=True)
                previous = state
            if kind == "inference" and state[1] == "READY" and state[0] not in TERMINAL:
                return job["inference"]
            if state[0] in TERMINAL:
                write_json(self.output / f"{kind}-terminal.json", job)
                if kind == "sandbox" and state[0] in {"completed", "succeeded"}:
                    return job
                raise RuntimeError(f"{kind} terminated in {state}")
            time.sleep(5)
        raise TimeoutError(f"{kind} did not become ready or finish")

    def stop(self, kind: str) -> None:
        if job_id := self.jobs.get(kind):
            if self.el("job", "get", job_id)["status"] not in TERMINAL:
                self.el("job", "stop", job_id)

    def release(self) -> None:
        try:
            self.stop("sandbox")
        finally:
            self.stop("inference")
            if job_id := self.jobs.get("inference"):
                deadline = time.monotonic() + 600
                while time.monotonic() < deadline:
                    job = self.el("job", "get", job_id)
                    detail = job.get("inference") or {}
                    replicas = detail.get("replicas") or {}
                    write_json(self.output / "inference-release.json", job)
                    if (job["status"] in TERMINAL and detail.get("service_status") == "DELETED"
                            and detail.get("cleanup_confirmed") is True
                            and replicas.get("active") == replicas.get("ready") == 0):
                        print(f"Inference released {job_id}", flush=True)
                        break
                    time.sleep(5)
                else:
                    raise TimeoutError(f"Release not confirmed for {job_id}")

    def run(self, args: argparse.Namespace) -> None:
        if self.el("auth", "status", "--check").get("check") != "access_confirmed":
            raise RuntimeError("Unable to confirm access to target project")
        self.el("dataset", "create", "--file", str(self.output / "dataset.json"), "--directory",
                str(self.output / "input"), "--visibility", "private", "--wait")
        serving = {
            "request_id": f"sft-judge-inference-{args.version}",
            "spec": {
                "schema": "envloop.job/v2", "type": "inference", "name": "sft-thinking-judge",
                "runner": args.runner, "recipe": args.inference_recipe,
                "inputs": {}, "scaling": {"min_replicas": 1, "max_replicas": 1},
                "resources": {"gpu_type": "H100", "gpus": 1, "cpus": 8, "memory_mb": 65536,
                              "storage_mb": 153600, "shm_mb": 16384},
            },
        }
        resolution_path = self.output / "inference-resolve.json"
        write_json(resolution_path, {"spec": serving["spec"]})
        frozen = self.el("job", "resolve", "--spec", str(resolution_path))["spec"]
        if (frozen["params"]["model"], frozen["params"]["revision"]) != (MODEL, REVISION):
            raise ValueError("The Inference Job must resolve to the pinned Qwen3.8-27B model")
        data_request = json.loads((self.output / "request.json").read_text())
        try:
            self.submit("inference", serving)
            service = self.wait("inference", args.startup_timeout_seconds)
            data_request["spec"]["params"].update(model=service["model"], model_base_url=service["base_url"])
            self.submit("sandbox", data_request)
            self.wait("sandbox", 600)
        finally:
            self.release()
        write_json(self.output / "sandbox-result.json", self.el("job", "result", self.jobs["sandbox"]))


def interrupt(signum: int, _frame: object) -> None:
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="el")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--recipe-commit", required=True)
    parser.add_argument("--inference-recipe", required=True)
    parser.add_argument("--startup-timeout-seconds", type=int, default=1500)
    args = parser.parse_args()
    if (not PIN.fullmatch(args.inference_recipe) or len(args.inference_recipe.rsplit("@", 1)[1]) != 64
            or args.startup_timeout_seconds < 1):
        parser.error("Supply a pinned inference Recipe digest and a positive startup timeout")
    if not os.environ.get("ENVLOOP_BASE_URL") or not os.environ.get("ENVLOOP_API_KEY"):
        parser.error("Supply the target API URL and API key in the environment")
    args.output = args.output.resolve()
    prepare(args.output, args.namespace, args.version, args.runner, args.recipe, args.recipe_commit, judge=True)
    signal.signal(signal.SIGTERM, interrupt)
    with tempfile.TemporaryDirectory(dir=args.output) as private_home:
        Run(args.cli, args.output, {**os.environ, "ENVLOOP_HOME": private_home}).run(args)


if __name__ == "__main__":
    main()
