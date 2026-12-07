"""Fill in the task-agnostic prompt for one coding-agent run.

    python scripts/make_task_prompt.py \
        --demonstrations /data/my_task.zarr \
        --output runs/my_task/candidate_1 > runs/my_task/prompt_1.md

The prompt is used as written. Only its two placeholders (the demonstration
path and the output directory) are filled in, and the technical interface is
appended, so the agent receives one self-contained message. Use the same
prompt for every task and every candidate; do not add a task description.

--timestamp appends the current time to the output directory
(runs/my_task/candidate_1 -> runs/my_task/candidate_1_20261207_1530), so runs
started on different days stay apart. --notes appends a platform notes file.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDERS = ("`<path-to-demonstrations>`", "`<output-directory>`")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demonstrations", required=True, help="path to the demonstration recording (Zarr)")
    parser.add_argument("--output", required=True, help="new, empty directory for this candidate policy")
    parser.add_argument("--timestamp", nargs="?", const="now", default=None, metavar="YYYYMMDD_HHMM",
                        help="append _<time> to the output directory (default: the current time)")
    parser.add_argument("--notes", type=Path, help="platform notes appended after the technical interface")
    args = parser.parse_args()
    if args.timestamp is not None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M") if args.timestamp == "now" else args.timestamp
        args.output = f"{args.output.rstrip('/')}_{stamp}"

    prompt = (ROOT / "prompt" / "pixel_code_policy_prompt.md").read_text()
    for placeholder in PLACEHOLDERS:
        if placeholder not in prompt:
            sys.exit(f"Placeholder {placeholder} not found in the prompt")
    prompt = prompt.replace(PLACEHOLDERS[0], f"`{args.demonstrations}`")
    prompt = prompt.replace(PLACEHOLDERS[1], f"`{args.output}`")
    interface = (ROOT / "prompt" / "technical_interface.md").read_text()
    text = prompt.rstrip() + "\n\n---\n\n" + interface.rstrip() + "\n"
    if args.notes:
        text += "\n---\n\n" + args.notes.read_text().rstrip() + "\n"
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
