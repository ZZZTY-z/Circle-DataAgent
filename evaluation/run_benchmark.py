# -*- coding: utf-8 -*-
"""Circle-DataAgent benchmark runner.

Starts a sidecar (packaged exe or source mode), imports each synthetic dataset,
streams /api/chat and saves events, trace, audit, tool calls and the final answer.

Usage (from the repository root):
  python evaluation/run_benchmark.py --out evaluation/runs
  python evaluation/run_benchmark.py --only S1-food-orders,S2-ecommerce-returns
  python evaluation/run_benchmark.py --python backend/.venv/Scripts/python.exe --settings %LOCALAPPDATA%/DataAgent/settings.json

Outputs (all under --out):
  <sid>/events.jsonl  <sid>/response.md  <sid>/tool-calls.json
  <sid>/trace-sample.jsonl  <sid>/audit-sample.jsonl  <sid>/dataset-profile.json
  <sid>/meta.json
  summary.json  settings.sanitized.json  sidecar.log
  _storage/                 (isolated DATAAGENT_HOME: settings.json, traces, audit, datasets ...)

The settings file must contain a working LLM configuration (OpenAI-compatible
endpoint, model, API key). Its key is redacted in settings.sanitized.json but is
written to the isolated _storage/settings.json so the sidecar can use it; do not
commit --out or _storage.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_DATASETS = HERE / "datasets"
DEFAULT_SCENARIOS = HERE / "scenarios.json"
DEFAULT_OUT = HERE / "runs"
DEFAULT_EXE = REPO / "resources" / "backend" / "dataagent-sidecar.exe"
DEFAULT_SETTINGS = Path(os.path.expandvars(r"%LOCALAPPDATA%\DataAgent\settings.json"))
DEFAULT_BACKEND = REPO / "backend"
DEFAULT_PY = DEFAULT_BACKEND / ".venv" / "Scripts" / "python.exe"
if not DEFAULT_PY.exists():
    DEFAULT_PY = Path(sys.executable)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def load_settings(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw


def sanitized_settings(raw: dict) -> dict:
    out = dict(raw)
    if out.get("llm_api_key"):
        out["llm_api_key"] = "***REDACTED***"
    return out


def http_json(url: str, token: str, method: str = "GET", body: dict | None = None, timeout: int = 120) -> dict:
    data = None
    headers = {"x-dataagent-token": token}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class Sidecar:
    def __init__(
        self,
        exe: Path,
        home: Path,
        log_path: Path,
        python: Path | None = None,
        backend: Path | None = None,
    ):
        self.exe = exe
        self.home = home
        self.log_path = log_path
        self.python = python
        self.backend = backend
        self.port = free_port()
        self.token = secrets.token_hex(16)
        self.proc: subprocess.Popen | None = None
        self.base = f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "DATAAGENT_PACKAGED": "1",
            "DATAAGENT_HOME": str(self.home),
            "DATAAGENT_PORT": str(self.port),
            "DATAAGENT_TOKEN": self.token,
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
        })
        log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        creation = 0
        if os.name == "nt":
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if self.python is not None:
            # Round-5: run the patched source sidecar (python -m dataagent.sidecar)
            env["PYTHONPATH"] = str(self.backend or "")
            command = [str(self.python), "-m", "dataagent.sidecar"]
            cwd = str(self.backend or self.home)
        else:
            command = [str(self.exe)]
            cwd = str(self.home)
        self.proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creation,
        )
        deadline = time.time() + 90
        last = ""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"sidecar exited early rc={self.proc.returncode}; see {self.log_path}")
            try:
                h = http_json(f"{self.base}/api/health", self.token, timeout=5)
                if h.get("ok") or h.get("status") == "ok" or "version" in h:
                    return
            except Exception as exc:  # noqa: BLE001
                last = str(exc)
            time.sleep(0.5)
        raise RuntimeError(f"sidecar health timeout: {last}; see {self.log_path}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def auth(self, method: str, path: str, body: dict | None = None, timeout: int = 120) -> dict:
        return http_json(self.base + path, self.token, method=method, body=body, timeout=timeout)


def stream_chat(base: str, token: str, payload: dict, events_path: Path, timeout: int = 600) -> list[dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base + "/api/chat",
        data=data,
        headers={"x-dataagent-token": token, "Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events: list[dict] = []
    event_name = ""
    with open(events_path, "w", encoding="utf-8") as fh, urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                text = line[len("data:"):].strip()
                try:
                    ev = json.loads(text)
                except json.JSONDecodeError:
                    ev = {"type": event_name, "raw": text}
                if "type" not in ev:
                    ev["type"] = event_name
                events.append(ev)
                fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
                fh.flush()
    return events


def build_artifacts(events: list[dict]) -> tuple[str, list[dict], dict]:
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    meta: dict = {"choices": [], "usage": [], "tokens": 0, "errors": []}
    pending: dict[str, dict] = {}
    for ev in events:
        t = ev.get("type")
        if t == "token":
            text_parts.append(ev.get("text") or "")
        elif t == "tool_start":
            name = ev.get("name")
            item = {"name": name, "title": ev.get("title"), "args": ev.get("args")}
            tool_calls.append(item)
            pending[name] = item
        elif t == "tool_end":
            name = ev.get("name")
            item = pending.get(name, {"name": name})
            item.update({
                "ok": ev.get("ok"),
                "summary": ev.get("summary"),
                "tokens": ev.get("tokens"),
            })
        elif t == "choices":
            meta["choices"] = ev.get("choices") or []
        elif t == "usage":
            meta["usage"].append(ev)
            for k in ("tokens", "total_tokens", "llm_tokens", "tool_tokens"):
                if isinstance(ev.get(k), (int, float)):
                    meta["tokens"] = max(meta["tokens"], int(ev[k]))
        elif t == "error":
            meta["errors"].append(ev.get("message"))
    return "".join(text_parts), tool_calls, meta


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            out.append({"_raw": line})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--scenarios", default=str(DEFAULT_SCENARIOS))
    ap.add_argument("--datasets", default=str(DEFAULT_DATASETS))
    ap.add_argument("--exe", default="", help="frozen portable sidecar; omitted => patched source sidecar")
    ap.add_argument("--python", default=str(DEFAULT_PY))
    ap.add_argument("--backend", default=str(DEFAULT_BACKEND))
    ap.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--keep-storage", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    storage = out / "_storage"
    if storage.exists() and not args.keep_storage:
        shutil.rmtree(storage, ignore_errors=True)
    storage.mkdir(parents=True, exist_ok=True)

    raw_settings = load_settings(Path(args.settings))
    (out / "settings.sanitized.json").write_text(
        json.dumps(sanitized_settings(raw_settings), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (storage / "settings.json").write_text(
        json.dumps(raw_settings, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    scenarios = json.loads(Path(args.scenarios).read_text(encoding="utf-8"))
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    if only:
        scenarios = [s for s in scenarios if s["id"] in only]
    datasets_dir = Path(args.datasets).resolve()

    use_source = not (args.exe and Path(args.exe).exists())
    sidecar = Sidecar(
        Path(args.exe or DEFAULT_EXE),
        storage,
        out / "sidecar.log",
        python=Path(args.python) if use_source else None,
        backend=Path(args.backend) if use_source else None,
    )
    sidecar.start()
    mode = "source" if use_source else "frozen"
    print(f"[bench] sidecar up at {sidecar.base}, home={storage}, mode={mode}")
    summary: list[dict] = []
    try:
        health = sidecar.auth("GET", "/api/health")
        print("[bench] health:", json.dumps(health, ensure_ascii=False)[:300])
        import hashlib

        tracked = [
            "dataagent/agent/graph.py",
            "dataagent/agent/prompts.py",
            "dataagent/privacy.py",
            "dataagent/profiling.py",
            "dataagent/trace.py",
            "dataagent/tools/data_tools.py",
            "dataagent/tools/stats_tools.py",
            "dataagent/tools/model_tools.py",
            "dataagent/tools/registry.py",
            "dataagent/sidecar.py",
        ]
        snapshot = {
            f: hashlib.sha256((Path(args.backend) / f).read_bytes()).hexdigest()
            for f in tracked
            if (Path(args.backend) / f).exists()
        }
        (out / "code-snapshot.json").write_text(
            json.dumps({"backend": args.backend, "mode": mode, "sha256": snapshot}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        for sc in scenarios:
            sid = sc["id"]
            sdir = out / sid
            sdir.mkdir(parents=True, exist_ok=True)
            file_path = (datasets_dir / sc["file"]).resolve()
            print(f"[bench] === {sid} : {sc['title']}")
            imported = sidecar.auth("POST", "/api/datasets/from-path", {"path": str(file_path), "name": sc["dataset_name"]}, timeout=180)
            ds = imported["dataset"]
            dataset_id = ds["id"]
            (sdir / "dataset-profile.json").write_text(
                json.dumps(imported.get("profile", {}), ensure_ascii=False, indent=1), encoding="utf-8"
            )
            (sdir / "dataset-meta.json").write_text(json.dumps(ds, ensure_ascii=False, indent=1), encoding="utf-8")

            t0 = time.time()
            events = stream_chat(
                sidecar.base,
                sidecar.token,
                {"dataset_id": dataset_id, "message": sc["message"], "history": [], "locale": "zh"},
                sdir / "events.jsonl",
                timeout=args.timeout,
            )
            dur = round(time.time() - t0, 1)
            response, tool_calls, meta = build_artifacts(events)
            meta_ev = next((e for e in events if e.get("type") == "meta"), {})
            run_id = meta_ev.get("run_id", "")
            (sdir / "response.md").write_text(response, encoding="utf-8")
            (sdir / "tool-calls.json").write_text(
                json.dumps(tool_calls, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            done_ev = next((e for e in events if e.get("type") == "done"), None)

            traces_all = read_jsonl(storage / "traces" / f"{dataset_id}.jsonl")
            trace = [t for t in traces_all if t.get("run_id") == run_id]
            (sdir / "trace-sample.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in trace), encoding="utf-8"
            )
            audit_all: list[dict] = []
            for af in sorted((storage / "audit").glob("audit-*.jsonl")):
                audit_all.extend(read_jsonl(af))
            audit = [a for a in audit_all if a.get("run_id") == run_id]
            (sdir / "audit-sample.jsonl").write_text(
                "\n".join(json.dumps(a, ensure_ascii=False) for a in audit), encoding="utf-8"
            )
            rec = {
                "id": sid,
                "title": sc["title"],
                "run_id": run_id,
                "dataset_id": dataset_id,
                "message": sc["message"],
                "duration_s": dur,
                "tool_calls": len(tool_calls),
                "tool_sequence": [t.get("name") for t in tool_calls],
                "tokens": meta.get("tokens", 0),
                "usage": meta.get("usage", []),
                "choices": meta.get("choices", []),
                "errors": meta.get("errors", []),
                "done": done_ev,
                "response_chars": len(response),
                "response_preview": response[:200],
            }
            (sdir / "meta.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            summary.append(rec)
            print(f"[bench] {sid} done in {dur}s, tools={len(tool_calls)}, chars={len(response)}, errors={meta.get('errors')}")
            print(f"[bench] tools: {rec['tool_sequence']}")
            time.sleep(1.0)
    finally:
        sidecar.stop()
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[bench] summary written: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
