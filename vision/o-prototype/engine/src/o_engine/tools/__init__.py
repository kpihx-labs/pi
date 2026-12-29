"""Tool vector — the agent's hands on the world.

O interacts with the real world only through one door: the circle.

- **Without a seal** — read tools are available: browse the filesystem, read
  documents, search the web. Results are projected onto the plane as entities.
  Nothing is written, nothing is modified.
- **With a seal** — write tools activate: create files, execute commands, run
  processes. Every action answers an explicit seal — you surrounded what you
  wanted, the agent executes inside that perimeter.

The seal gate is enforced here, at the tool boundary, so no side effect can
ever leak into live phase.
"""

from .registry import ToolRegistry, register_defaults

__all__ = ["ToolRegistry", "register_defaults"]
