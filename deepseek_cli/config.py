"""Layered TOML configuration system for DeepSeek CLI.

Config stack (highest precedence first):
1. CLI flags (-c key=value)
2. Environment variables (DEEPSEEK_API_KEY)
3. Project config (./deepseek.toml)
4. User config (~/.config/deepseek-cli/config.toml)
5. Built-in defaults
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Fallback to JSON if toml is not available
try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # type: ignore
    except ImportError:
        tomllib = None  # type: ignore


CONFIG_DIR = Path.home() / ".config" / "deepseek-cli"
CONFIG_FILE = CONFIG_DIR / "config.toml"
CONFIG_JSON = CONFIG_DIR / "config.json"
OLD_AUTH_FILE = Path.home() / ".config" / "deepseek-plugin-cc" / "auth.json"

DEFAULT_CONFIG_TOML = """# DeepSeek CLI configuration
# Documentation: https://github.com/deepseek-ai/deepseek-cli

# API settings
api_key = ""
base_url = "https://api.deepseek.com"
model = "deepseek-v4-pro"

# Model behavior
max_tokens = 8192
temperature = 1.0
stream = true

# Display
show_reasoning = true
show_raw_reasoning = false
color = "auto"

# Safety / sandbox
sandbox = "workspace-write"  # read-only | workspace-write | danger-full-access
approval_policy = "suggest"    # never | suggest | always

# Session
conversation_history_limit = 100
session_persistence = true

# System prompt (TOML multi-line string)
system_prompt = '''You are DeepSeek, a helpful AI coding assistant with strong reasoning capabilities.
You can use tools to interact with the user's filesystem and environment.
Always think step by step when solving complex problems.
Be concise but thorough.'''
"""


@dataclass
class Config:
    """Effective configuration after all layers are merged."""

    # API
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-pro"

    # Model behavior
    max_tokens: int = 8192
    temperature: float = 1.0
    stream: bool = True

    # Display
    show_reasoning: bool = True
    show_raw_reasoning: bool = False
    color: str = "auto"

    # Safety
    sandbox: str = "workspace-write"  # read-only | workspace-write | danger-full-access
    approval_policy: str = "suggest"  # never | suggest | always

    # Session
    conversation_history_limit: int = 100
    session_persistence: bool = True

    # System
    system_prompt: str = (
        "You are DeepSeek, a helpful AI coding assistant with strong reasoning capabilities. "
        "You can use tools to interact with the user's filesystem and environment. "
        "Always think step by step when solving complex problems. Be concise but thorough."
    )

    # Internal
    cwd: Path = field(default_factory=Path.cwd)
    config_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            k: str(v) if isinstance(v, Path) else v
            for k, v in self.__dict__.items()
        }


def _load_toml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    content = path.read_text(encoding="utf-8")
    if tomllib:
        return tomllib.loads(content)
    # Fallback: try parsing simple key = value lines
    result: dict[str, Any] = {}
    for line in content.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().strip('"')
        val = val.strip().strip('"')
        if val.lower() in ("true", "false"):
            result[key] = val.lower() == "true"
        elif val.isdigit():
            result[key] = int(val)
        elif val.replace(".", "", 1).isdigit():
            result[key] = float(val)
        else:
            result[key] = val
    return result


def _migrate_old_auth() -> str:
    if OLD_AUTH_FILE.exists():
        try:
            data = json.loads(OLD_AUTH_FILE.read_text())
            return data.get("api_key", "")
        except Exception:
            pass
    return ""


def _ensure_default_config() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_FILE.exists() and not CONFIG_JSON.exists():
        CONFIG_FILE.write_text(DEFAULT_CONFIG_TOML, encoding="utf-8")


def load_config(
    cli_overrides: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> Config:
    """Load config from all layers and merge them."""
    _ensure_default_config()

    # Start with defaults
    config = Config()
    if cwd:
        config.cwd = cwd

    # Layer 1: User config (~/.config/deepseek-cli/config.toml or config.json)
    user_config: dict[str, Any] = {}
    if CONFIG_FILE.exists():
        user_config = _load_toml_file(CONFIG_FILE)
    elif CONFIG_JSON.exists():
        try:
            user_config = json.loads(CONFIG_JSON.read_text())
        except Exception:
            pass

    # Migrate old auth
    migrated_key = _migrate_old_auth()
    if migrated_key:
        user_config["api_key"] = migrated_key
        # Write back to new config
        if CONFIG_FILE.exists():
            text = CONFIG_FILE.read_text(encoding="utf-8")
            if 'api_key = ""' in text:
                text = text.replace('api_key = ""', f'api_key = "{migrated_key}"')
                CONFIG_FILE.write_text(text, encoding="utf-8")

    # Layer 2: Project config (./deepseek.toml)
    project_config: dict[str, Any] = {}
    project_file = (cwd or Path.cwd()) / "deepseek.toml"
    if project_file.exists():
        project_config = _load_toml_file(project_file)

    # Layer 3: Environment
    env_config: dict[str, Any] = {}
    if os.environ.get("DEEPSEEK_API_KEY"):
        env_config["api_key"] = os.environ["DEEPSEEK_API_KEY"]
    if os.environ.get("DEEPSEEK_BASE_URL"):
        env_config["base_url"] = os.environ["DEEPSEEK_BASE_URL"]
    if os.environ.get("DEEPSEEK_MODEL"):
        env_config["model"] = os.environ["DEEPSEEK_MODEL"]

    # Layer 4: CLI overrides
    cli_config = cli_overrides or {}

    # Merge all layers
    merged = {**config.to_dict(), **user_config, **project_config, **env_config, **cli_config}

    # Build effective config
    for key, value in merged.items():
        if hasattr(config, key):
            if key in ("cwd", "config_path"):
                if value:
                    setattr(config, key, Path(value))
            else:
                setattr(config, key, value)

    # Resolve cwd
    if not config.cwd.is_absolute():
        config.cwd = Path.cwd() / config.cwd
    config.cwd = config.cwd.resolve()

    return config


def save_user_config(updates: dict[str, Any]) -> None:
    """Update the user config file with new values."""
    _ensure_default_config()
    config = load_config()
    current = config.to_dict()
    current.update(updates)
    # Remove internal keys
    current.pop("cwd", None)
    current.pop("config_path", None)

    if CONFIG_FILE.exists():
        text = CONFIG_FILE.read_text(encoding="utf-8")
        for key, value in current.items():
            if isinstance(value, bool):
                str_val = "true" if value else "false"
            elif isinstance(value, (int, float)):
                str_val = str(value)
            else:
                str_val = f'"{value}"'
            # Simple replacement
            import re

            pattern = rf'^{key}\s*=\s*.*$'
            replacement = f"{key} = {str_val}"
            if re.search(pattern, text, re.MULTILINE):
                text = re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE)
            else:
                text += f"\n{key} = {str_val}"
        CONFIG_FILE.write_text(text, encoding="utf-8")
    else:
        CONFIG_JSON.write_text(json.dumps(current, indent=2), encoding="utf-8")
