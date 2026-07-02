import difflib
import fnmatch
import os
import pathlib
import re
import shutil
import signal
import subprocess

import llm

MAX_LINE_LENGTH = 2000
MAX_READ_OUTPUT = 50_000
DEFAULT_READ_LIMIT = 2000
MAX_LIST_RESULTS = 200
DEFAULT_SEARCH_RESULTS = 100
SKIP_DIRECTORIES = {"node_modules", "__pycache__"}
MAX_COMMAND_OUTPUT = 30_000
MAX_COMMAND_TIMEOUT = 600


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

    def _is_noise(self, relative_parts):
        return any(
            part.startswith(".") or part in SKIP_DIRECTORIES
            for part in relative_parts
        )

    def _visible_files(self, base):
        for candidate in base.glob("**/*"):
            if not candidate.is_file():
                continue
            if self._is_noise(candidate.relative_to(base).parts):
                continue
            yield candidate

    def _filter_gitignored(self, paths):
        if not paths or not (self.root / ".git").exists() or not shutil.which("git"):
            return paths
        try:
            process = subprocess.run(
                ["git", "check-ignore", "--stdin", "-z"],
                cwd=self.root,
                input="\0".join(str(p) for p in paths),
                capture_output=True,
                text=True,
            )
        except OSError:
            return paths
        ignored = set(process.stdout.split("\0"))
        return [p for p in paths if str(p) not in ignored]

    def list_files(self, pattern: str = "**/*", path: str = ".") -> str:
        """List files matching a glob pattern, newest first.

        Skips hidden directories, node_modules, __pycache__ and (in a git
        repository) anything covered by .gitignore. Returns at most 200
        paths relative to the searched directory.
        """
        try:
            base = self._resolve(path)
        except ValueError as ex:
            return "Error: {}".format(ex)
        if not base.is_dir():
            return "Error: {} is not a directory".format(path)
        matches = [
            candidate
            for candidate in base.glob(pattern)
            if candidate.is_file()
            and not self._is_noise(candidate.relative_to(base).parts)
        ]
        matches = self._filter_gitignored(matches)
        if not matches:
            return "No files found matching {} in {}".format(pattern, path)
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        shown = matches[:MAX_LIST_RESULTS]
        result = "\n".join(str(p.relative_to(base)) for p in shown)
        if len(matches) > len(shown):
            result += "\n... and {} more files - use a more specific pattern".format(
                len(matches) - len(shown)
            )
        return result

    def search_files(
        self,
        pattern: str,
        path: str = ".",
        glob: str = None,
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> str:
        """Search file contents for a regular expression.

        Returns matches as path:line_number:line, capped at max_results.
        Use glob (e.g. "*.py") to restrict which files are searched.
        """
        try:
            base = self._resolve(path)
        except ValueError as ex:
            return "Error: {}".format(ex)
        if not base.is_dir():
            return "Error: {} is not a directory".format(path)
        try:
            regex = re.compile(pattern)
        except re.error as ex:
            return "Error: invalid regular expression: {}".format(ex)
        if shutil.which("rg"):
            matches = self._search_with_rg(pattern, base, glob)
        else:
            matches = self._search_with_python(regex, base, glob)
        if matches is None:
            return "Error: search failed in {}".format(path)
        if not matches:
            return "No matches found for {} in {}".format(pattern, path)
        shown = matches[:max_results]
        result = "\n".join(shown)
        if len(matches) > len(shown):
            result += "\n... results truncated at {} matches".format(max_results)
        return result

    def _search_with_rg(self, pattern, base, glob):
        command = ["rg", "--line-number", "--no-heading", "--color", "never"]
        if glob:
            command += ["--glob", glob]
        command += ["-e", pattern, "."]
        try:
            process = subprocess.run(
                command, cwd=base, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if process.returncode not in (0, 1):
            return None
        return [
            line.removeprefix("./")
            for line in process.stdout.splitlines()
            if line
        ]

    def _search_with_python(self, regex, base, glob):
        matches = []
        for candidate in self._visible_files(base):
            if glob and not fnmatch.fnmatch(candidate.name, glob):
                continue
            try:
                text = candidate.read_text(errors="replace")
            except OSError:
                continue
            if "\x00" in text[:8192]:
                continue
            relative = candidate.relative_to(base)
            for number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append("{}:{}:{}".format(relative, number, line))
        return matches

    def execute_command(self, command: str, timeout: int = 120) -> str:
        """Run a shell command in the session root directory.

        Returns combined stdout and stderr followed by an Exit code line.
        timeout is in seconds (maximum 600); on timeout the whole process
        tree is killed.
        """
        timeout = min(timeout, MAX_COMMAND_TIMEOUT)
        try:
            process = subprocess.Popen(
                command,
                shell=True,
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        except OSError as ex:
            return "Error: failed to run command: {}".format(ex)
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # start_new_session puts the shell and all its descendants in
            # their own process group, so this kills the whole tree.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, PermissionError):
                process.kill()
            output, _ = process.communicate()
            result = "Error: command timed out after {}s".format(timeout)
            if output:
                result += "\nPartial output:\n" + _truncate_middle(output)
            return result
        output = _truncate_middle(output) if output else "(no output)"
        return "{}\nExit code: {}".format(output.rstrip("\n"), process.returncode)


def _truncate_middle(text, limit=MAX_COMMAND_OUTPUT):
    if len(text) <= limit:
        return text
    keep = limit // 2
    omitted = len(text) - keep * 2
    return (
        text[:keep]
        + "\n... [{} characters truncated] ...\n".format(omitted)
        + text[-keep:]
    )
