"""macOS notification helper for human-in-the-loop handoff."""

from __future__ import annotations

import logging
import subprocess
from typing import Protocol

logger = logging.getLogger(__name__)

DEFAULT_MACOS_SOUND = "Glass"


class Notifier(Protocol):
    """Notification interface for signaling human review readiness."""

    def notify(self, title: str, message: str) -> bool:
        """Deliver a notification and return True if delivery succeeded."""


class MacOSNotifier:
    """Sends native macOS notifications via ``osascript``."""

    def __init__(self, sound_name: str = DEFAULT_MACOS_SOUND) -> None:
        self._sound_name = sound_name

    def notify(self, title: str, message: str) -> bool:
        script = build_osascript_notification(
            title=title,
            message=message,
            sound_name=self._sound_name,
        )
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                logger.warning(
                    "macOS notification failed (exit %s): %s",
                    result.returncode,
                    result.stderr.strip(),
                )
                return False
            return True
        except FileNotFoundError:
            logger.warning("osascript binary not found; skipping native macOS notification.")
            return False


def build_osascript_notification(
    *,
    title: str,
    message: str,
    sound_name: str = DEFAULT_MACOS_SOUND,
) -> str:
    """Build a safely escaped AppleScript ``display notification`` command."""
    safe_title = _escape_applescript_string(title)
    safe_message = _escape_applescript_string(message)
    safe_sound = _escape_applescript_string(sound_name)
    return (
        f'display notification "{safe_message}" '
        f'with title "{safe_title}" '
        f'sound name "{safe_sound}"'
    )


def _escape_applescript_string(value: str) -> str:
    normalized = " ".join(value.splitlines()).strip()
    return normalized.replace("\\", "\\\\").replace('"', '\\"')
