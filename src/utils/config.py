"""
Configuration loader and manager.
Supports YAML configs with dot-notation access and environment variable overrides.
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class ConfigDict(dict):
    """Dict subclass supporting dot-notation access: config.audio.sample_rate"""

    def __getattr__(self, key):
        try:
            val = self[key]
            if isinstance(val, dict):
                return ConfigDict(val)
            return val
        except KeyError:
            raise AttributeError(f"Config has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{key}'")

    def get_nested(self, *keys, default=None):
        """Access nested keys safely: config.get_nested('audio', 'sample_rate')"""
        node = self
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


def load_config(config_path: str = "configs/config.yaml") -> ConfigDict:
    """
    Load configuration from YAML file.
    Environment variables prefixed with APP_ override config values.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        ConfigDict with loaded configuration.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    config = ConfigDict(raw)
    _apply_env_overrides(config)

    logger.info(f"Config loaded from {config_path}")
    return config


def _find_env_target(
    node: dict, name: str
) -> Optional[tuple[dict, str, str]]:
    """Find the existing leaf with the longest matching key at each level."""
    keys = (key for key in node if isinstance(key, str))
    for key in sorted(keys, key=len, reverse=True):
        normalized = key.casefold()
        value = node[key]
        if isinstance(value, dict):
            nested_prefix = f"{normalized}_"
            if name.startswith(nested_prefix):
                target = _find_env_target(value, name[len(nested_prefix):])
                if target is not None:
                    target_node, leaf, path = target
                    return target_node, leaf, f"{key}.{path}"
        elif name == normalized:
            return node, key, key
    return None


def _apply_env_overrides(config: ConfigDict, prefix: str = "APP") -> None:
    """
    Override existing config values from environment variables.
    Format: APP_AUDIO_SAMPLE_RATE=22050 overrides config.audio.sample_rate.
    Keys match case-insensitively, including underscores in YAML keys. Prefer
    the longest matching existing key at each level and ignore unknown paths.
    """
    for key, value in os.environ.items():
        if not key.startswith(f"{prefix}_"):
            continue
        target = _find_env_target(config, key[len(prefix) + 1:].casefold())
        if target is None:
            continue
        node, leaf, path = target
        # Type coercion
        original = node[leaf]
        if isinstance(original, bool):
            node[leaf] = value.lower() in ("1", "true", "yes")
        elif isinstance(original, int):
            node[leaf] = int(value)
        elif isinstance(original, float):
            node[leaf] = float(value)
        else:
            node[leaf] = value
        logger.debug("Config override: %s", path)


def save_config(config: ConfigDict, output_path: str) -> None:
    """Serialize config back to YAML."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(dict(config), f, default_flow_style=False, sort_keys=False)
    logger.info(f"Config saved to {output_path}")


# ─────────────── Global singleton ───────────────

_global_config: Optional[ConfigDict] = None


def get_config(config_path: str = "configs/config.yaml") -> ConfigDict:
    """Return the cached global config, loading if necessary."""
    global _global_config
    if _global_config is None:
        _global_config = load_config(config_path)
    return _global_config


def reset_config() -> None:
    """Clear the global config (useful in tests)."""
    global _global_config
    _global_config = None