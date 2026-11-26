"""Generate Phase 0 golden oracle fixtures and M1 Max baseline benchmarks via atomic-engine."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

HTTP = build_opener(ProxyHandler({}))

SHORT_PROMPTS: dict[str, str] = {
    "python_fib": (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Write a concise Python function `fib(n: int) -> int` "
        "using iterative dynamic programming.<|end_message|><|message_model|>"
    ),
    "rust_bsearch": (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>Write a Rust binary search function returning Option<usize>.<|end_message|>"
        "<|message_model|>"
    ),
    "raw_hello": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n",
}


@dataclass(frozen=True)
class OracleRun:
    name: str
    prompt_text: str
    prompt_tokens: list[int]
    generated_tokens: list[int]
    generated_text: str
    top_logprobs: list[list[dict[str, object]]]
    prompt_ms: float
    prompt_tps: float
    decode_ms: float
    decode_tps: float
    draft_n: int
    draft_accepted: int


def _post_json(url: str, payload: dict[str, object]) -> dict[str, object]:
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with HTTP.open(req, timeout=300) as resp:
        data = json.load(resp)
    assert isinstance(data, dict)
    return data


def _wait_ready(proc: subprocess.Popen[bytes], log_path: Path) -> str:
    deadline = time.monotonic() + 180.0
    while proc.poll() is None and time.monotonic() < deadline:
        if log_path.exists():
            text = log_path.read_text(errors="replace")
            match = re.search(r"listening on (http://127\.0\.0\.1:\d+)\b", text)
            if match:
                url = match.group(1)
                try:
                    with HTTP.open(url + "/health", timeout=2) as resp:
                        if json.load(resp).get("status") == "ok":
                            return url
                except (URLError, TimeoutError):
                    pass
        time.sleep(0.2)
    tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
    raise RuntimeError(f"server failed to become ready (rc={proc.poll()}):\n{tail}")


def _run_completion(url: str, name: str, prompt_text: str, n_predict: int, n_probs: int) -> OracleRun:
    tok_resp = _post_json(
        url + "/tokenize",
        {"content": prompt_text, "add_special": False, "parse_special": True},
    )
    prompt_tokens = tok_resp["tokens"]
    assert isinstance(prompt_tokens, list) and len(prompt_tokens) > 0

    comp_resp = _post_json(
        url + "/completion",
        {
            "prompt": prompt_tokens,
            "n_predict": n_predict,
            "temperature": 0.0,
            "seed": 42,
            "ignore_eos": True,
            "cache_prompt": False,
            "n_probs": n_probs,
            "return_tokens": True,
        },
    )
    gen_tokens = comp_resp["tokens"]
    assert isinstance(gen_tokens, list) and len(gen_tokens) == n_predict, (
        f"expected {n_predict} tokens, got {len(gen_tokens) if isinstance(gen_tokens, list) else gen_tokens}"
    )
    timings = comp_resp["timings"]
    assert isinstance(timings, dict)

    raw_probs = comp_resp.get("completion_probabilities", [])
    assert isinstance(raw_probs, list)
    top_logprobs: list[list[dict[str, object]]] = []
    for entry in raw_probs:
        assert isinstance(entry, dict)
        top = entry.get("top_logprobs", entry.get("probs", []))
        assert isinstance(top, list)
        top_logprobs.append(top)

    return OracleRun(
        name=name,
        prompt_text=prompt_text,
        prompt_tokens=[int(t) for t in prompt_tokens],
        generated_tokens=[int(t) for t in gen_tokens],
        generated_text=str(comp_resp.get("content", "")),
        top_logprobs=top_logprobs,
        prompt_ms=float(timings.get("prompt_ms", 0.0)),
        prompt_tps=float(timings.get("prompt_per_second", 0.0)),
        decode_ms=float(timings.get("predicted_ms", 0.0)),
        decode_tps=float(timings.get("predicted_per_second", 0.0)),
        draft_n=int(timings.get("draft_n", 0)),
        draft_accepted=int(timings.get("draft_n_accepted", 0)),
    )


def run_profile(
    server_bin: Path,
    model_path: Path,
    draft_path: Path | None,
    budget_mib: int | None,
    kv_type: str,
    n_predict: int,
    n_probs: int,
) -> list[OracleRun]:
    """Boot atomic-engine llama-server for one hardware profile and capture oracle runs."""
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "-fit",
        "off",
        "-c",
        "4096",
        "-b",
        "1024",
        "-ub",
        "1024",
        "-np",
        "1",
        "-fa",
        "on",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-ngl",
        "all",
        "-t",
        "8",
        "-tb",
        "8",
        "--temp",
        "0",
        "--cache-ram",
        "0",
        "--ctx-checkpoints",
        "0",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
    ]
    if budget_mib is not None:
        cmd += ["--engine-budget-mib", str(budget_mib)]
    if draft_path is not None:
        cmd += [
            "-md",
            str(draft_path),
            "--spec-type",
            "draft-dspark",
            "--spec-draft-n-max",
            "7",
            "--spec-draft-n-ubatch",
            "32",
            "-ctkd",
            kv_type,
            "-ctvd",
            kv_type,
            "-ngld",
            "99",
        ]

    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "server.log"
        with log_path.open("wb") as log_file:
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            url = _wait_ready(proc, log_path)
            _run_completion(url, "warmup", "Hello", 4, 0)
            runs = [
                _run_completion(url, name, prompt, n_predict, n_probs)
                for name, prompt in SHORT_PROMPTS.items()
            ]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture Inkling-2-Mini golden oracle & M1 Max baselines.")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-predict", type=int, default=48)
    args = parser.parse_args()

    assert args.server.is_file(), f"missing server binary: {args.server}"
    assert args.model.is_file(), f"missing model: {args.model}"
    assert args.draft.is_file(), f"missing draft model: {args.draft}"

    fp16_base = run_profile(
        args.server, args.model, None, None, "f16", args.n_predict, n_probs=5
    )
    q4_dspark_resident = run_profile(
        args.server, args.model, args.draft, 14436, "q4_0", args.n_predict, n_probs=0
    )
    q4_dspark_stream_6g = run_profile(
        args.server, args.model, args.draft, 6144, "q4_0", args.n_predict, n_probs=0
    )

    payload = {
        "model": args.model.name,
        "draft": args.draft.name,
        "profiles": {
            "f16_kv_resident_no_dspark": [asdict(r) for r in fp16_base],
            "q4_kv_resident_dspark_14g": [asdict(r) for r in q4_dspark_resident],
            "q4_kv_streamed_dspark_6g": [asdict(r) for r in q4_dspark_stream_6g],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for profile_name, runs in payload["profiles"].items():
        print(f"\n=== {profile_name} ===")
        for run in runs:
            print(
                f"  {run['name']:14s} | prompt={len(run['prompt_tokens']):3d} tok "
                f"({run['prompt_tps']:6.1f} t/s) | decode={len(run['generated_tokens']):2d} tok "
                f"({run['decode_tps']:6.2f} t/s) | draft={run['draft_accepted']}/{run['draft_n']}"
            )
            print(f"    first 12 ids: {run['generated_tokens'][:12]}")


if __name__ == "__main__":
    main()
