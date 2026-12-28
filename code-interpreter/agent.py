"""Give Claude a code interpreter that runs in a Unified Compute sandbox.

Claude gets two tools, run_python and run_shell. Their code runs in one sandbox for the whole session,
never on this machine. Input files are uploaded into the sandbox first, and whatever Claude saves under
/tmp/outputs is downloaded at the end. Leaving the `with` block terminates the sandbox, even on errors.

    python agent.py data/orders.csv "Which product line grew fastest? Make a chart."
"""

import argparse
import itertools
import pathlib
import sys

import anthropic
from anthropic import beta_tool
from unifiedcompute import ExecResult, Sandbox

MODEL = "claude-opus-5-5"
IMAGE = "python:3.12"  # available on every provider, including E2B's fixed catalog
DATA_DIR = "/tmp/data"
OUT_DIR = "/tmp/outputs"
CELL_DIR = "/tmp/cells"
MAX_RESULT_CHARS = 20_000  # per tool call, so one noisy command can't flood the context

SYSTEM = f"""You are a data analyst working in a Linux sandbox with Python 3.12.

- The user's files are in {DATA_DIR}.
- Each run_python call starts a new Python process. Nothing stays in memory between calls, so
  recompute what you need or save intermediate results to files.
- Install packages with run_shell, for example `pip install --quiet pandas matplotlib`.
- Draw charts with matplotlib's Agg backend and save them as PNG files in {OUT_DIR}.
  Anything in {OUT_DIR} is given to the user when you finish.
- Put one chart in each figure, about 6.4 by 4 inches at 200 dpi with text at 12 pt or larger, so it
  stays readable on a phone. Keep the style plain: no top or right spines, light grid lines, and
  labels on the lines instead of a legend where that fits.

Finish with a short answer to the user's question that names any files you saved."""


def format_result(result: ExecResult) -> str:
    """Turn a command's result into the text Claude reads."""
    output = result.output
    if len(output) > MAX_RESULT_CHARS:
        output = output[:MAX_RESULT_CHARS] + f"\n[output cut at {MAX_RESULT_CHARS} characters]"
    status = "timed out" if result.timed_out else f"exit code {result.exit_code}"
    return f"[{status}, {result.duration_ms} ms]\n{output}"


def log_call(label: str, result: ExecResult) -> None:
    """Print one line per tool call, plus the last line of output when the call failed."""
    status = "timed out" if result.timed_out else f"exit {result.exit_code}"
    print(f"  {label}  ->  {status}", file=sys.stderr)
    if result.timed_out or result.exit_code != 0:
        lines = [line for line in result.output.splitlines() if line.strip()]
        if lines:
            print(f"      {lines[-1][:100]}", file=sys.stderr)


def make_tools(sb: Sandbox) -> list:
    """Build the tools Claude can call, bound to one sandbox."""
    cell_numbers = itertools.count(1)

    @beta_tool
    def run_python(code: str) -> str:
        """Run a Python program in the sandbox and return its combined stdout and stderr.

        Args:
            code: A complete Python program. It runs as a new process, so import what it needs.
        """
        path = f"{CELL_DIR}/cell_{next(cell_numbers)}.py"
        sb.files.write(path, code)
        result = sb.exec(f"python3 {path}", cwd="/tmp", timeout=120)
        log_call(f"run_python  {path}", result)
        return format_result(result)

    @beta_tool
    def run_shell(command: str) -> str:
        """Run a shell command in the sandbox, such as installing a package with pip.

        Args:
            command: A command line, run with sh -c.
        """
        result = sb.exec(command, cwd="/tmp", timeout=300)
        first_line = command.strip().splitlines()[0] if command.strip() else ""
        shown = first_line[:60] + ("..." if len(first_line) > 60 or "\n" in command.strip() else "")
        log_call(f"run_shell   {shown}", result)
        return format_result(result)

    return [run_python, run_shell]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=pathlib.Path, help="a data file to upload into the sandbox")
    parser.add_argument("question", help="what to ask about the file")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs"), help="where to save results")
    parser.add_argument("--provider", help="pin a provider (e2b, daytona, modal); default: the gateway's choice")
    args = parser.parse_args()

    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile

    print("Starting a sandbox...", file=sys.stderr)
    with Sandbox.create(
        IMAGE,
        provider=args.provider,
        resources={"cpu": 2, "memory_gb": 4},
        timeout=1800,  # the sandbox's maximum lifetime, in seconds
        labels={"sample": "code-interpreter"},
    ) as sb:
        print(f"Sandbox {sb.id} is running on {sb.provider}", file=sys.stderr)
        for path in (DATA_DIR, OUT_DIR, CELL_DIR):
            sb.files.mkdir(path)
        remote_file = f"{DATA_DIR}/{args.file.name}"
        sb.files.write(remote_file, args.file.read_bytes())

        runner = client.beta.messages.tool_runner(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=make_tools(sb),
            output_config={"effort": "high"},
            cache_control={"type": "ephemeral"},  # each turn re-sends the conversation; cache it
            # If Claude Opus 5.5 declines a request, the API retries it on a suitable fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": f"{args.question}\n\nThe file is {remote_file}."}],
        )
        final = None
        tokens = {"input": 0, "cached": 0, "output": 0}
        for message in runner:
            final = message
            usage = message.usage
            tokens["input"] += usage.input_tokens + (usage.cache_creation_input_tokens or 0)
            tokens["cached"] += usage.cache_read_input_tokens or 0
            tokens["output"] += usage.output_tokens

        if final is None or final.stop_reason == "refusal":
            sys.exit("Claude declined this request.")
        print("\n" + "".join(block.text for block in final.content if block.type == "text") + "\n")
        print(
            f"Claude used {tokens['input']:,} input tokens, {tokens['cached']:,} cached input tokens "
            f"and {tokens['output']:,} output tokens.",
            file=sys.stderr,
        )

        args.out.mkdir(parents=True, exist_ok=True)
        for item in sb.files.list(OUT_DIR):
            if item.type == "file":
                (args.out / item.name).write_bytes(sb.files.read(item.path))
                print(f"Saved {args.out / item.name}", file=sys.stderr)

    print("Sandbox terminated.", file=sys.stderr)


if __name__ == "__main__":
    main()
