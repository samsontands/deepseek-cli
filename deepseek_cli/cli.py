"""Main CLI entry point for DeepSeek CLI.

Architecture inspired by OpenAI Codex CLI:
- Default: interactive chat
- Subcommands: exec, review, config, login, version
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .chat import ChatSession
from .config import Config, load_config, save_user_config
from .exec_mode import ExecSession
from .output.human import HumanOutputProcessor
from .output.jsonl import JsonlOutputProcessor


def _parse_kv_overrides(raw: list[str]) -> dict[str, Any]:
    """Parse -c key=value overrides."""
    result: dict[str, Any] = {}
    for item in raw:
        if "=" not in item:
            continue
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if val.lower() in ("true", "false"):
            result[key] = val.lower() == "true"
        elif val.isdigit():
            result[key] = int(val)
        elif val.replace(".", "", 1).isdigit() and val.count(".") <= 1:
            result[key] = float(val)
        else:
            result[key] = val
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deepseek",
        description="DeepSeek CLI — A full-featured CLI for the DeepSeek API",
        usage="deepseek [OPTIONS] [PROMPT]\n       deepseek [OPTIONS] <COMMAND> [ARGS]",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "-c",
        dest="overrides",
        action="append",
        default=[],
        help="Config override in key=value format (repeatable)",
    )
    parser.add_argument(
        "-m", "--model", help="Override the model to use"
    )
    parser.add_argument(
        "--sandbox",
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Set sandbox mode",
    )
    parser.add_argument(
        "--approval",
        choices=["never", "suggest", "always"],
        help="Set approval policy",
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="Color output mode",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output events as JSONL (for exec mode)",
    )
    parser.add_argument(
        "-o",
        "--output-last-message",
        dest="last_message_file",
        help="Write final message to file",
    )
    parser.add_argument(
        "-C",
        "--cd",
        dest="cwd",
        help="Set working directory",
    )
    subparsers = parser.add_subparsers(dest="command")

    # exec subcommand
    exec_parser = subparsers.add_parser(
        "exec",
        aliases=["e"],
        help="Run DeepSeek non-interactively",
        usage="deepseek exec [OPTIONS] [PROMPT]",
    )
    exec_parser.add_argument(
        "-c",
        dest="overrides",
        action="append",
        default=[],
        help="Config override in key=value format",
    )
    exec_parser.add_argument("-m", "--model", help="Override the model")
    exec_parser.add_argument(
        "--sandbox",
        choices=["read-only", "workspace-write", "danger-full-access"],
        help="Set sandbox mode",
    )
    exec_parser.add_argument(
        "--json",
        action="store_true",
        help="Output events as JSONL",
    )
    exec_parser.add_argument(
        "--ephemeral",
        action="store_true",
        help="Do not persist session to disk",
    )
    exec_parser.add_argument(
        "-o",
        "--output-last-message",
        dest="last_message_file",
        help="Write final message to file",
    )
    exec_parser.add_argument(
        "-C",
        "--cd",
        dest="cwd",
        help="Set working directory",
    )
    exec_parser.add_argument(
        "prompt",
        nargs="?",
        help="Prompt to send. If omitted or '-', read from stdin.",
    )

    # config subcommand
    config_parser = subparsers.add_parser(
        "config",
        help="Manage DeepSeek CLI configuration",
    )
    config_parser.add_argument(
        "action",
        choices=["get", "set", "path", "edit"],
        nargs="?",
        default="get",
        help="Config action",
    )
    config_parser.add_argument("key", nargs="?", help="Config key")
    config_parser.add_argument("value", nargs="?", help="Config value (for set)")

    return parser


def _resolve_prompt(args: argparse.Namespace) -> str:
    prompt = args.prompt
    if prompt == "-" or prompt is None:
        if not sys.stdin.isatty():
            return sys.stdin.read()
        if prompt == "-":
            print("Error: stdin is empty and '-' was specified", file=sys.stderr)
            sys.exit(1)
    if prompt is None:
        return ""
    return prompt


def _build_config(args: argparse.Namespace) -> Config:
    overrides = _parse_kv_overrides(args.overrides)
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "sandbox", None):
        overrides["sandbox"] = args.sandbox
    if getattr(args, "approval", None):
        overrides["approval_policy"] = args.approval
    if getattr(args, "color", None):
        overrides["color"] = args.color
    if getattr(args, "cwd", None):
        overrides["cwd"] = Path(args.cwd)

    return load_config(cli_overrides=overrides, cwd=overrides.get("cwd"))


def cmd_exec(args: argparse.Namespace) -> int:
    config = _build_config(args)
    prompt = _resolve_prompt(args)

    if not prompt or not prompt.strip():
        print("Error: No prompt provided. Use 'deepseek exec <prompt>' or pipe to stdin.", file=sys.stderr)
        return 1

    last_message_path = None
    if getattr(args, "last_message_file", None):
        last_message_path = Path(args.last_message_file)

    if args.json:
        processor = JsonlOutputProcessor(config, last_message_path)
    else:
        processor = HumanOutputProcessor(config, last_message_path)

    session = ExecSession(config, prompt, processor)
    return asyncio.run(session.run())


def cmd_config(args: argparse.Namespace) -> int:
    from .config import CONFIG_FILE

    if args.action == "path":
        print(CONFIG_FILE)
        return 0

    if args.action == "edit":
        import subprocess

        editor = os.environ.get("EDITOR", "nano")
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not CONFIG_FILE.exists():
            CONFIG_FILE.write_text(
                '# DeepSeek CLI configuration\n\napi_key = ""\nmodel = "deepseek-v4-pro"\n',
                encoding="utf-8",
            )
        subprocess.call([editor, str(CONFIG_FILE)])
        return 0

    config = load_config()

    if args.action == "get":
        if args.key:
            print(getattr(config, args.key, ""))
        else:
            print(json.dumps(config.to_dict(), indent=2))
        return 0

    if args.action == "set":
        if not args.key or args.value is None:
            print("Error: both key and value required for 'set'", file=sys.stderr)
            return 1
        known_keys = sorted(
            key for key in config.to_dict()
            if key not in {"cwd", "config_path"}
        )
        if args.key not in known_keys:
            print(
                f"Error: unknown config key '{args.key}'. Known keys: {', '.join(known_keys)}",
                file=sys.stderr,
            )
            return 1
        save_user_config({args.key: args.value})
        print(f"Set {args.key} = {args.value}")
        return 0

    return 0


def cmd_interactive(args: argparse.Namespace) -> int:
    config = _build_config(args)

    # Full interactive mode
    session = ChatSession(config)
    asyncio.run(session.run())
    return 0


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command in ("exec", "e"):
        return cmd_exec(args)
    elif args.command == "config":
        return cmd_config(args)
    else:
        return cmd_interactive(args)


if __name__ == "__main__":
    sys.exit(main())
