"""LLM Behavior Lab — Phase 1: the logger.

Run controlled experiments against an LLM, log every run to disk as JSON,
and print a comparison table. See README.md for the one-command quickstart.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = LAB_DIR / "experiments"

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5-20251001",
}
API_KEY_VARS = {
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

# Parameters --sweep accepts, with the type each value string is parsed to.
SWEEPABLE = {
    "temperature": float,
    "top_p": float,
    "max_tokens": int,
    "model": str,
    "system_prompt": str,
}

CONFIRM_THRESHOLD = 5  # sweeps larger than this ask before spending API calls


@dataclass
class RunConfig:
    """Everything needed to make one API call."""

    experiment: str
    user_prompt: str
    provider: str = "gemini"
    model: str = ""
    system_prompt: str = ""
    params: dict = field(default_factory=dict)  # temperature, max_tokens, top_p
    variable: dict | None = None  # {"name": ..., "value": ...} when swept
    repeat: int = 1  # 1-based index when --repeats > 1

    def __post_init__(self):
        if not self.model:
            self.model = DEFAULT_MODELS[self.provider]


@dataclass
class RunResult:
    """One logged run — the PRD §5 record, written verbatim to JSON."""

    run_id: str
    experiment: str
    provider: str
    model: str
    system_prompt: str
    user_prompt: str
    params: dict
    variable: dict | None
    repeat: int
    response: str
    reasoning: str | None
    usage: dict
    latency_ms: int
    timestamp: str
    notes: str = ""


# ---------------------------------------------------------------- storage


def new_run_id() -> str:
    """Timestamp-based ID; hex suffix keeps IDs unique inside a fast sweep."""
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def save_run(result: RunResult) -> Path:
    run_dir = EXPERIMENTS_DIR / result.experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{result.run_id}.json"
    path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------- config


def load_env(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file; real environment wins."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def get_api_key(provider: str) -> str:
    var = API_KEY_VARS[provider]
    key = os.environ.get(var)
    if not key:
        sys.exit(
            f"error: {var} is not set. Put it in the environment or in {LAB_DIR / '.env'} "
            f"(see .env.example)."
        )
    return key


# ---------------------------------------------------------------- providers


def call_model(config: RunConfig) -> RunResult:
    """The one seam between the lab and any provider (PRD §8)."""
    caller = {"gemini": _call_gemini, "anthropic": _call_anthropic}[config.provider]
    return caller(config)


def _result_from(config: RunConfig, response: str, reasoning: str | None,
                 usage: dict, latency_ms: int) -> RunResult:
    return RunResult(
        run_id=new_run_id(),
        experiment=config.experiment,
        provider=config.provider,
        model=config.model,
        system_prompt=config.system_prompt,
        user_prompt=config.user_prompt,
        params=config.params,
        variable=config.variable,
        repeat=config.repeat,
        response=response,
        reasoning=reasoning,
        usage=usage,
        latency_ms=latency_ms,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def _call_gemini(config: RunConfig) -> RunResult:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=get_api_key("gemini"))
    gen_config = types.GenerateContentConfig(
        temperature=config.params.get("temperature"),
        top_p=config.params.get("top_p"),
        max_output_tokens=config.params.get("max_tokens"),
        system_instruction=config.system_prompt or None,
        thinking_config=types.ThinkingConfig(include_thoughts=True),
    )

    start = time.monotonic()
    for attempt in (1, 2):  # one retry, only for free-tier rate limits
        try:
            resp = client.models.generate_content(
                model=config.model, contents=config.user_prompt, config=gen_config
            )
            break
        except Exception as err:
            if attempt == 1 and ("429" in str(err) or "RESOURCE_EXHAUSTED" in str(err)):
                print("rate-limited by Gemini free tier; retrying in 20s...", file=sys.stderr)
                time.sleep(20)
                continue
            raise
    latency_ms = int((time.monotonic() - start) * 1000)

    answer_parts, thought_parts = [], []
    for part in resp.candidates[0].content.parts or []:
        if not part.text:
            continue
        (thought_parts if part.thought else answer_parts).append(part.text)

    um = resp.usage_metadata
    usage = {
        "input_tokens": um.prompt_token_count,
        "output_tokens": um.candidates_token_count,
        "thinking_tokens": um.thoughts_token_count,
    }
    return _result_from(
        config,
        response="".join(answer_parts),
        reasoning="".join(thought_parts) or None,
        usage=usage,
        latency_ms=latency_ms,
    )


def _call_anthropic(config: RunConfig) -> RunResult:
    import anthropic  # imported lazily: not required for the default provider

    client = anthropic.Anthropic(api_key=get_api_key("anthropic"))
    kwargs = {
        "model": config.model,
        "max_tokens": config.params.get("max_tokens") or 1024,
        "messages": [{"role": "user", "content": config.user_prompt}],
    }
    if config.system_prompt:
        kwargs["system"] = config.system_prompt
    for param in ("temperature", "top_p"):
        if config.params.get(param) is not None:
            kwargs[param] = config.params[param]

    start = time.monotonic()
    resp = client.messages.create(**kwargs)
    latency_ms = int((time.monotonic() - start) * 1000)

    answer = "".join(b.text for b in resp.content if b.type == "text")
    reasoning = "".join(b.thinking for b in resp.content if b.type == "thinking") or None
    usage = {
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
        "thinking_tokens": None,
    }
    return _result_from(config, answer, reasoning, usage, latency_ms)


# ---------------------------------------------------------------- sweeps


def expand_sweep(base: RunConfig, sweep_param: str | None,
                 sweep_values: list[str], repeats: int) -> list[RunConfig]:
    """Turn one base config into the full list of runs (pure — no I/O)."""
    configs = []
    values = sweep_values if sweep_param else [None]
    for raw in values:
        for rep in range(1, repeats + 1):
            cfg = RunConfig(
                experiment=base.experiment,
                user_prompt=base.user_prompt,
                provider=base.provider,
                model=base.model,
                system_prompt=base.system_prompt,
                params=dict(base.params),
                repeat=rep,
            )
            if sweep_param:
                value = SWEEPABLE[sweep_param](raw)
                cfg.variable = {"name": sweep_param, "value": value}
                if sweep_param in ("model", "system_prompt"):
                    setattr(cfg, sweep_param, value)
                else:
                    cfg.params[sweep_param] = value
            configs.append(cfg)
    return configs


def needs_confirmation(run_count: int) -> bool:
    return run_count > CONFIRM_THRESHOLD


def estimate_tokens(configs: list[RunConfig]) -> int:
    """Rough ceiling: ~4 chars/token for input, plus each run's output cap."""
    total = 0
    for cfg in configs:
        prompt_chars = len(cfg.user_prompt) + len(cfg.system_prompt)
        total += prompt_chars // 4 + (cfg.params.get("max_tokens") or 1024)
    return total


# ---------------------------------------------------------------- output


def print_table(results: list[RunResult]) -> None:
    from rich.console import Console
    from rich.table import Table

    table = Table(title=f"experiment: {results[0].experiment}" if results else "no runs")
    for col in ("run_id", "variable", "rep", "response (first 100 chars)", "out tokens", "ms"):
        table.add_column(col)
    for r in results:
        variable = f"{r.variable['name']}={r.variable['value']}" if r.variable else "—"
        preview = " ".join(r.response.split())[:100]
        table.add_row(r.run_id, variable, str(r.repeat), preview,
                      str(r.usage.get("output_tokens")), str(r.latency_ms))
    Console().print(table)


# ---------------------------------------------------------------- CLI


def cmd_run(args: argparse.Namespace) -> None:
    params = {k: getattr(args, k) for k in ("temperature", "top_p", "max_tokens")
              if getattr(args, k) is not None}
    base = RunConfig(
        experiment=args.experiment,
        user_prompt=args.prompt,
        provider=args.provider,
        model=args.model or "",
        system_prompt=args.system or "",
        params=params,
    )
    sweep_param, sweep_values = (args.sweep[0], args.sweep[1:]) if args.sweep else (None, [])
    if sweep_param and sweep_param not in SWEEPABLE:
        sys.exit(f"error: cannot sweep '{sweep_param}'; choose from {', '.join(SWEEPABLE)}")
    if sweep_param and not sweep_values:
        sys.exit("error: --sweep needs at least one value after the parameter name")
    configs = expand_sweep(base, sweep_param, sweep_values, args.repeats)

    if needs_confirmation(len(configs)) and not args.yes:
        answer = input(
            f"This will make {len(configs)} API calls (~{estimate_tokens(configs)} tokens "
            f"worst case). Continue? [y/N] "
        )
        if answer.strip().lower() != "y":
            sys.exit("aborted")

    results: list[RunResult] = []
    try:
        for i, cfg in enumerate(configs, 1):
            label = f"{cfg.variable['name']}={cfg.variable['value']} " if cfg.variable else ""
            print(f"[{i}/{len(configs)}] {label}rep {cfg.repeat} ...", file=sys.stderr)
            result = call_model(cfg)
            path = save_run(result)  # written immediately: a run is never lost
            results.append(result)
            print(f"  saved {path.relative_to(EXPERIMENTS_DIR)}", file=sys.stderr)
    except KeyboardInterrupt:
        print("\ninterrupted — completed runs are already on disk", file=sys.stderr)
    if results:
        print_table(results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an experiment (one call, or a sweep)")
    run.add_argument("--experiment", required=True, help="experiment name (directory)")
    run.add_argument("--prompt", required=True, help="user prompt")
    run.add_argument("--system", help="system prompt")
    run.add_argument("--provider", choices=sorted(API_KEY_VARS), default="gemini")
    run.add_argument("--model", help=f"model id (defaults: {DEFAULT_MODELS})")
    run.add_argument("--temperature", type=float)
    run.add_argument("--top-p", dest="top_p", type=float)
    run.add_argument("--max-tokens", dest="max_tokens", type=int)
    run.add_argument("--repeats", type=int, default=1, help="repeat each config N times")
    run.add_argument("--sweep", nargs="+", metavar=("PARAM", "VALUE"),
                     help=f"sweep one parameter: --sweep temperature 0.0 0.5 1.0 "
                          f"(sweepable: {', '.join(SWEEPABLE)})")
    run.add_argument("--yes", action="store_true", help="skip the >5-run confirmation")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> None:
    load_env(LAB_DIR / ".env")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
