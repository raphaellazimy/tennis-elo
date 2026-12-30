"""Write files so that readers never see a half-written one."""

import tempfile
from pathlib import Path


def atomic_write(path: Path, content: bytes) -> None:
    """Write content to a temporary file, then rename it to path.

    Each call gets its own temporary file: two processes or threads writing
    the same path (two visitors of a fresh dashboard) must not share it.
    """
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as partial:
        partial.write(content)
    Path(partial.name).replace(path)
