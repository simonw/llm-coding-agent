import difflib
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

    def write_file(self, path: str, content: str) -> str:
        """Create or overwrite a file with the given content.

        Parent directories are created as needed. Prefer edit_file for
        modifying existing files.
        """
        try:
            resolved = self._resolve(path)
        except ValueError as ex:
            return "Error: {}".format(ex)
        if resolved.is_dir():
            return "Error: {} is a directory".format(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content)
        return "Wrote {} bytes to {}".format(
            len(content.encode("utf-8")), path
        )

    def edit_file(
        self, path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> str:
        """Replace an exact string in a file.

        old_string must match the file contents exactly (including
        whitespace) and must identify a unique location unless replace_all
        is true. Returns a diff of the change so it can be verified.
        """
        if old_string == new_string:
            return "Error: old_string and new_string are identical"
        try:
            resolved = self._resolve(path)
        except ValueError as ex:
            return "Error: {}".format(ex)
        if not resolved.exists():
            return "Error: file not found: {}".format(path)
        if resolved.is_dir():
            return "Error: {} is a directory".format(path)
        original = resolved.read_text()
        count = original.count(old_string)
        if count == 0:
            return "Error: old_string not found in {}".format(path)
        if count > 1 and not replace_all:
            return (
                "Error: old_string occurs {} times in {} - provide more "
                "surrounding context to make it unique, or pass "
                "replace_all=true".format(count, path)
            )
        if replace_all:
            updated = original.replace(old_string, new_string)
        else:
            updated = original.replace(old_string, new_string, 1)
        resolved.write_text(updated)
        diff = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile="{} (before)".format(path),
                tofile="{} (after)".format(path),
                lineterm="",
                n=2,
            )
        )
        replacements = count if replace_all else 1
        return "Made {} replacement{} in {}:\n{}".format(
            replacements, "s" if replacements != 1 else "", path, diff
        )
