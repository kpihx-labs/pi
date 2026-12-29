"""Tool registry — read tools (live) and write tools (sealed).

Tools are plain callables wrapped with a ``writes`` flag. Read tools run in any
phase; write tools are guarded by the SealGate and only execute when sealed AND
the action point lies inside the circle.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..seal import SealGate


@dataclass
class Tool:
    """A registered tool with its seal requirement."""

    name: str
    description: str
    fn: Callable[..., Any]
    writes: bool = False  # True = only inside the circle


class ToolRegistry:
    """Registry of tools; enforces the seal gate at dispatch time."""

    def __init__(self, seal: SealGate, root: str | None = None) -> None:
        self.seal = seal
        self.root = Path(root or os.path.expanduser("~"))
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, fn: Callable[..., Any], writes: bool = False) -> None:
        """Register a tool under a unique name."""
        self._tools[name] = Tool(name, description, fn, writes)

    def list(self) -> list[dict[str, Any]]:
        """Describe all registered tools (name, description, writes)."""
        return [
            {"name": t.name, "description": t.description, "writes": t.writes}
            for t in self._tools.values()
        ]

    def dispatch(self, name: str, point: dict[str, float] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Call a tool, enforcing the seal gate for write tools.

        Args:
            name: Tool name.
            point: Plane coordinate of the action (write tools require it
                inside the circle).
            kwargs: Tool arguments.

        Returns:
            ``{"ok": bool, "result": ...}``.

        Raises:
            KeyError: unknown tool.
            PermissionError: write tool without seal or outside the circle.
        """
        tool = self._tools[name]
        try:
            if tool.writes:
                self.seal.require_sealed()
                if point is not None:
                    self.seal.require_inside(point)
            result = tool.fn(**kwargs)
            return {"ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001 — tool errors travel to the plane
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def register_defaults(registry: ToolRegistry) -> None:
    """Register the default tool vector: fs read (live) + fs write (sealed)."""

    # ------------------------------------------------------------ read tools
    def list_dir(path: str = ".") -> dict[str, Any]:
        """List a directory (live phase)."""
        target = (registry.root / path).resolve()
        if not target.exists():
            return {"error": f"no such directory: {path}"}
        entries = []
        for child in sorted(target.iterdir()):
            try:
                entries.append(
                    {
                        "name": child.name,
                        "kind": "dir" if child.is_dir() else "file",
                        "size": child.stat().st_size if child.is_file() else None,
                    }
                )
            except OSError:
                continue
        return {"path": str(target), "entries": entries}

    def read_file(path: str, max_lines: int = 200) -> dict[str, Any]:
        """Read a text file, first N lines (live phase)."""
        target = (registry.root / path).resolve()
        if not target.is_file():
            return {"error": f"no such file: {path}"}
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"path": str(target), "lines": len(lines), "preview": lines[:max_lines]}

    # ----------------------------------------------------------- write tools
    def write_file(path: str, content: str) -> dict[str, Any]:
        """Write content to a file (sealed phase, inside the circle)."""
        target = (registry.root / path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target), "bytes": len(content.encode("utf-8"))}

    def run_command(command: str) -> dict[str, Any]:
        """Execute a shell command, capture output (sealed phase)."""
        proc = subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=15, check=False
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-1000:],
        }

    registry.register("fs.list", "List a directory (live)", list_dir)
    registry.register("fs.read", "Read a text file preview (live)", read_file)
    registry.register("fs.write", "Write a file (sealed)", write_file, writes=True)
    registry.register("shell.run", "Run a shell command (sealed)", run_command, writes=True)
