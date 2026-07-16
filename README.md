# LLM Behavior Lab

A personal instrument for running controlled experiments on LLMs. Every run is
logged to disk as one JSON file; change one variable at a time and compare.
Phase 1 (this version) is the logger + sweep mode. See the PRD for later phases
(compare, HTML report, golden-set eval).

## Setup

```
pip install -r requirements.txt
copy .env.example .env     # then paste your GEMINI_API_KEY into .env
```

Default provider is Gemini (`gemini-2.5-flash`, free tier). Anthropic works too:
set `ANTHROPIC_API_KEY`, `pip install anthropic`, and pass `--provider anthropic`.

## Quickstart — one command, one controlled experiment

```
python lab.py run --experiment temp-test --prompt "Name the 5 largest moons of Uranus" --sweep temperature 0.0 0.5 1.0
```

This makes 3 API calls, writes `experiments/temp-test/<run_id>.json` for each
(saved immediately — a crash never loses completed runs), and prints a
comparison table: temperature → first 100 chars, output tokens, latency.

## The five canonical experiments (PRD §7)

```
# 1. Temperature sweep, 3 repeats each (9 calls — will ask to confirm)
python lab.py run --experiment temp-test --prompt "Write a two-line poem about rain" --sweep temperature 0.0 0.5 1.0 --repeats 3

# 2. Prompt phrasing (run once per phrasing, same experiment name)
python lab.py run --experiment phrasing --prompt "Explain photosynthesis"
python lab.py run --experiment phrasing --prompt "Explain photosynthesis step by step"
python lab.py run --experiment phrasing --prompt "Explain photosynthesis to a 10-year-old"

# 3. System prompt effect
python lab.py run --experiment persona --prompt "Should I learn Rust?" --sweep system_prompt "" "You are a grumpy systems programmer with 30 years of C experience."

# 4. Reasoning: gemini-2.5-flash returns a thinking trace; it's stored in the
#    "reasoning" field of each run's JSON — open the file and read it.

# 5. Model comparison
python lab.py run --experiment models --prompt "What is 17 * 24 - 9?" --sweep model gemini-2.5-flash gemini-2.5-pro
```

## What gets logged (PRD §5)

Each run's JSON contains: `run_id`, `experiment`, `provider`, `model`,
`system_prompt`, `user_prompt`, `params` (temperature/top_p/max_tokens),
`variable` (the one thing this sweep changed), `repeat`, `response`,
`reasoning` (the thinking trace, when the model returns one), `usage`
(token counts), `latency_ms`, `timestamp`, `notes` (yours, Phase 2).

## Options

| Flag | Meaning |
|---|---|
| `--sweep PARAM V1 V2 ...` | run once per value; sweepable: temperature, top_p, max_tokens, model, system_prompt |
| `--repeats N` | repeat every config N times (measure variability) |
| `--system "..."` | fixed system prompt |
| `--temperature / --top-p / --max-tokens` | fixed parameters |
| `--model` / `--provider` | override the model or provider |
| `--yes` | skip the confirmation asked before >5 calls |

## Tests

```
pytest
```

Runs with no API key — the model call is mocked; tests cover the pure logic
(sweep expansion, storage round-trip, .env parsing, guards).
