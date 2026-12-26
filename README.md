# LangGraph Job-Fit & Outreach Triage (v1)

A minimal, beginner-friendly LangGraph agent that compares a job description (JD)
against `profile.txt`, checks work mode / visa signals, and drafts a grounded
4-line outreach message.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set OPENAI_API_KEY and LLM_MODEL (optionally OPENAI_BASE_URL)
```

`profile.txt` holds the sanitized candidate profile used by default. No need to
edit `fixtures/sample_jd.txt` — pass your JD at runtime instead.

## Run

```bash
# From a file
python run.py --jd-file path/to/jd.txt

# From piped stdin
pbpaste | python run.py --stdin

# Directly from the macOS clipboard
python run.py --clipboard

# Optional: override profile or years of experience
python run.py --jd-file path/to/jd.txt --profile-file profile.txt --candidate-yoe 5.5
```

## How it works

`START -> agent -> tools? -> agent -> END`

- `state.py`: `AgentState` with an additive `messages` reducer.
- `tools.py`: pure tools `score_stack_overlap` and `check_sponsorship_and_mode`.
- `agent.py`: `StateGraph` with a strict system prompt (no fabricated claims or
  metrics), `ToolNode(..., handle_tool_errors=True)`, `tools_condition`, and
  simple exponential backoff on rate-limit errors.
- `ingest.py`: JD loading from file, stdin, or macOS `pbpaste`.
- `run.py`: invokes the compiled graph with `recursion_limit=8`, logs tool calls,
  and prints fit/visa summary, watch-outs/YOE gaps, and a 4-line outreach draft.

## Tests

```bash
pytest -q
```
