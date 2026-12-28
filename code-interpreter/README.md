# Code interpreter

Claude answers questions about a data file by writing and running Python. The code runs in one
Unified Compute sandbox per session, never on your machine. Charts Claude saves come back to `outputs/`,
and the sandbox is terminated when the session ends.

## Run it

Python 3.11 or newer.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

export UNIFIEDCOMPUTE_API_KEY=...   # from https://console.unifiedcompute.dev/api-keys/
ant auth login                      # or: export ANTHROPIC_API_KEY=...

python agent.py data/orders.csv "Which product line grew fastest in 2025? Make a chart."
```

`--provider e2b` (or `daytona`, `modal`) pins where the sandbox runs. `--out` changes where results are saved.

`data/orders.csv` is made-up order data for trying the sample.

## How it works

- `Sandbox.create` starts a `python:3.12` sandbox with 2 vCPUs and 4 GB. The `with` block terminates it, even on errors.
- The data file is uploaded with `sb.files.write`.
- Claude gets two tools. `run_python` writes the program to a file in the sandbox and runs it as a new process;
  `run_shell` runs a command such as `pip install`. Output, exit code and time-outs go back to Claude.
- The Anthropic SDK's tool runner calls the tools until Claude answers. Prompt caching is on, because each
  turn re-sends the conversation, and the script prints the tokens Claude used.
- Progress goes to stderr: a line per tool call, plus the last line of output when a call fails.
- Everything Claude saved under `/tmp/outputs` is downloaded with `sb.files.list` and `sb.files.read`.
