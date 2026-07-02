import pathlib

import llm

MAX_LINE_LENGTH = 2000
MAX_READ_OUTPUT = 50_000
DEFAULT_READ_LIMIT = 2000


class CodingTools(llm.Toolbox):
    """File and shell tools for a coding agent, confined to a root directory."""

    def __init__(self, root="."):
        self.root = pathlib.Path(root).resolve()

    def _resolve(self, path):
        # Returns a resolved Path inside root, or raises ValueError.
        # Symlinks are followed before the containment check, so links
        # pointing outside the root are rejected too.
        candidate = pathlib.Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError(
                "path {} is outside the session root {}".format(path, self.root)
            )
        return resolved

    def read_file(self, path: str, offset: int = 0, limit: int = DEFAULT_READ_LIMIT) -> str:
        """Read a text file, returning numbered lines like cat -n.

        Paths are relative to the session root. Use offset (0-based first
        line) and limit (max lines) to page through files too large to read
        in one call.
        """
        try:
            resolved = self._resolve(path)
        except ValueError as ex:
            return "Error: {}".format(ex)
        if not resolved.exists():
            return "Error: file not found: {}".format(path)
        if resolved.is_dir():
            return "Error: {} is a directory".format(path)
        data = resolved.read_bytes()
        if b"\x00" in data[:8192]:
            return "Error: binary file ({} bytes): {}".format(len(data), path)
        text = data.decode("utf-8", errors="replace")
        if not text:
            return "(empty file)"
        lines = text.splitlines()
        if offset >= len(lines):
            return "Error: offset {} is beyond the end of the file ({} lines)".format(
                offset, len(lines)
            )
        selected = lines[offset : offset + limit]
        output_lines = []
        size = 0
        shown = 0
        truncated_by_size = False
        for i, line in enumerate(selected, start=offset + 1):
            if len(line) > MAX_LINE_LENGTH:
                line = line[:MAX_LINE_LENGTH] + "... [line truncated]"
            numbered = "{:6d}\t{}".format(i, line)
            if size + len(numbered) > MAX_READ_OUTPUT:
                truncated_by_size = True
                break
            output_lines.append(numbered)
            size += len(numbered) + 1
            shown += 1
        result = "\n".join(output_lines)
        remaining = len(lines) - (offset + shown)
        if truncated_by_size or (remaining > 0 and shown < limit):
            result += (
                "\n... output truncated, {} more lines - call read_file again "
                "with offset={} to continue".format(remaining, offset + shown)
            )
        elif remaining > 0:
            result += "\n... {} more lines, use offset={} to continue".format(
                remaining, offset + shown
            )
        return result
