"""Shared runtime for the SiliconMoon PreToolUse gates. Standard library only, Python 3.9+.

Both hosts let a tool call through when a hook breaks, and they disagree on how to say no:

    Claude Code    deny = exit 2, reason on stderr.
    Antigravity    deny = exit 0 with {"decision": "deny"} on stdout. A non-zero exit
                   (including 2), a timeout or malformed JSON is logged and IGNORED.

`run_gate` turns every outcome, including crashes, bad input and overruns, into the
right denial for the host. `run_hook.sh` covers what Python cannot: no interpreter.
"""
from __future__ import annotations

import glob
import json
import os
import re
import signal
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]

# Must stay below the 30 s host timeout: Antigravity treats a timeout as "allow".
DEADLINE_SECONDS = 20

SHELL_FIELDS = {
    "Bash": "command",
    "Monitor": "command",
    "PowerShell": "command",
    "run_command": "CommandLine",
    "manage_task": "Input",  # send_input types into a live shell
}
WRITE_FIELDS = {
    "Write": "file_path",
    "Edit": "file_path",
    "MultiEdit": "file_path",
    "NotebookEdit": "notebook_path",
    "write_file": "Path",
    "edit_file": "Path",
    # Names used by older Antigravity builds.
    "write_to_file": "TargetFile",
    "replace_file_content": "TargetFile",
    "multi_replace_file_content": "TargetFile",
}
READ_TOOLS = frozenset(
    "Read Grep Glob LS LSP NotebookRead read_file view_file list_dir grep_search find_by_name".split()
)
PATH_KEY = re.compile(r"path|file|uri|dest|target|dir", re.I)


class Deny(Exception):
    """Raised by a gate to block the tool call. The message is shown to the agent."""


# --------------------------------------------------------------------------- tool calls


@dataclass(frozen=True)
class Call:
    name: str
    args: dict
    cwd: Path

    @property
    def command(self) -> Optional[str]:
        """The shell text this call runs, or None if it is not a shell call."""
        key = SHELL_FIELDS.get(self.name)
        if key is None:
            return None
        value = self.args.get(key)
        if isinstance(value, str):
            return value
        if value is None and self.name in ("Monitor", "manage_task"):
            return None  # websocket watch / list / status: no shell involved
        raise Deny(f"{self.name} call has no readable '{key}'")

    @property
    def write_target(self) -> Optional[str]:
        key = WRITE_FIELDS.get(self.name)
        if key is None:
            return None
        value = self.args.get(key)
        if isinstance(value, str) and value:
            return value
        raise Deny(f"{self.name} call has no readable '{key}'")

    def path_like_args(self) -> Iterator[str]:
        """Strings in an unrecognised tool's arguments that could name a file."""
        for key, value in walk_strings(self.args):
            named = PATH_KEY.search(key) or ("/" in value and not re.search(r"\s", value))
            if named and value and "\n" not in value:
                yield value[7:] if value.startswith("file://") else value


def walk_strings(value: Any, key: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield key, value
        if value[:1] in "{[" and value:  # MCP arguments are sometimes JSON inside a string
            try:
                nested = json.loads(value)
            except ValueError:
                return
            yield from walk_strings(nested, key)
    elif isinstance(value, dict):
        for k, v in value.items():
            yield key, str(k)
            yield from walk_strings(v, str(k))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from walk_strings(item, key)


def parse_call(host: str, payload: Any) -> Call:
    if not isinstance(payload, dict):
        raise Deny("hook payload is not a JSON object")
    if host == "claude":
        name, args = payload.get("tool_name"), payload.get("tool_input")
    else:
        call = payload.get("toolCall")
        if not isinstance(call, dict):
            raise Deny("hook payload has no toolCall object")
        name, args = call.get("name"), call.get("args")
    if not isinstance(name, str) or not name or not isinstance(args, dict):
        raise Deny("hook payload has no readable tool name and arguments")
    cwd = args.get("Cwd") or payload.get("cwd") or str(ROOT)
    if not isinstance(cwd, str):
        raise Deny("hook payload has an unreadable cwd")
    return Call(name, args, Path(cwd))


# ------------------------------------------------------------------------------ verdicts


def _respond(host: str, reason: Optional[str]) -> int:
    if host == "claude":
        if reason is None:
            print("allow")  # for run_hook.sh, which treats a silent exit 0 as a crash
            return 0
        print(reason, file=sys.stderr)
        return 2
    if host == "antigravity":
        verdict = {"decision": "allow"} if reason is None else {"decision": "deny", "reason": reason}
        print(json.dumps(verdict))
        return 0
    # Unknown host: say no in both dialects.
    reason = f"unknown hook host {host!r}; failing closed"
    print(json.dumps({"decision": "deny", "reason": reason}))
    print(reason, file=sys.stderr)
    return 2


def run_gate(name: str, host: str, check: Callable[[Call], None]) -> int:
    """Read one tool call from stdin, run `check`, and answer in the host's dialect."""

    def overrun(*_: Any) -> None:
        raise Deny(f"check did not finish within {DEADLINE_SECONDS}s; narrow the call and retry")

    reason: Optional[str] = None
    try:
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, overrun)
            signal.alarm(DEADLINE_SECONDS)
        check(parse_call(host, json.loads(sys.stdin.buffer.read().decode("utf-8"))))
    except Deny as exc:
        reason = f"[{name}] BLOCKED: {exc}"
    except BaseException as exc:  # noqa: BLE001 - any failure at all must deny
        reason = f"[{name}] BLOCKED: internal error ({type(exc).__name__}); failing closed"
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
    return _respond(host, reason)


# --------------------------------------------------------------------------- shell model
#
# A deliberately small POSIX-shell reader. It resolves quoting, comments, redirects,
# heredocs, `cd`, wrappers such as env/timeout, `sh -c`, substitutions and script files.
# It cannot see through runtime indirection such as $VARS or a program that opens a
# path it computed itself, so OS permissions and CI diffs remain the backstop.


@dataclass
class Segment:
    """One simple command."""

    words: list = field(default_factory=list)
    outputs: list = field(default_factory=list)  # targets of > >> &> <>
    inputs: list = field(default_factory=list)  # sources of <
    stdin: str = ""  # heredoc or herestring body
    piped: bool = False
    mark: str = ""  # "(" or ")" for subshell scope
    # Filled in by walk_shell():
    cmd: str = ""
    args: list = field(default_factory=list)
    assigns: list = field(default_factory=list)
    xargs: bool = False
    cwd: Optional[Path] = None  # None once `cd` goes somewhere we cannot resolve


_HEREDOC = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]+)'|\"([^\"\n]+)\"|\\?([\w.-]+))")


def _closing_paren(text: str, i: int) -> int:
    """Index of the ')' matching an already-opened '(' whose body starts at i."""
    depth = 1
    pending: list = []  # heredoc bodies are data: quotes and parentheses in them do not count
    while i < len(text):
        c = text[i]
        heredoc = _HEREDOC.match(text, i) if c == "<" and text[i - 1] != "<" else None
        if heredoc:
            pending.append((heredoc.group(1), heredoc.group(2) or heredoc.group(3) or heredoc.group(4)))
            i = heredoc.end() - 1
        elif c == "\n" and pending:
            for strip_tabs, delimiter in pending:
                end = re.compile(("\t*" if strip_tabs else "") + re.escape(delimiter) + r"$", re.M)
                i += 1
                while not end.match(text, i):
                    i = text.index("\n", i) + 1
                i = end.match(text, i).end()  # type: ignore[union-attr]
            pending = []
            continue
        elif c == "\\":
            i += 1
        elif c == "'":
            i = text.index("'", i + 1)
        elif c == '"':
            i += 1
            while text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if not depth:
                return i
        i += 1
    raise ValueError("unbalanced parenthesis")


def _substitutions(text: str) -> list:
    """Bodies of $(...) and `...` in text where quotes are not special (heredocs)."""
    found, i = [], 0
    while i < len(text):
        if text[i] == "\\":
            i += 1
        elif text.startswith("$(", i):
            end = _closing_paren(text, i + 2)
            found.append(text[i + 2 : end])
            i = end
        elif text[i] == "`":
            end = text.index("`", i + 1)
            found.append(text[i + 1 : end])
            i = end
        i += 1
    return found


def split_shell(text: str) -> tuple[list, list]:
    """Return (segments, substitution bodies). Raises ValueError/IndexError if malformed."""
    segments: list = []
    subs: list = []
    heredocs: list = []  # (segment, delimiter, strip_tabs, quoted)
    seg = Segment()
    buf: Optional[str] = None
    quoted = False
    expect = ""  # where the next word goes: "", out, in, here, heredoc, heredoc-
    i, n = 0, len(text)

    def end_word() -> None:
        nonlocal buf, quoted, expect
        if buf is None:
            return
        if expect == "out":
            seg.outputs.append(buf)
        elif expect == "in":
            seg.inputs.append(buf)
        elif expect == "here":
            seg.stdin += buf + "\n"
        elif expect.startswith("heredoc"):
            heredocs.append((seg, buf, expect.endswith("-"), quoted))
        else:
            seg.words.append(buf)
        buf, quoted, expect = None, False, ""

    def end_segment(piped: bool = False) -> None:
        nonlocal seg
        end_word()
        if seg.words or seg.outputs or seg.inputs or seg.stdin:
            segments.append(seg)
        seg = Segment(piped=piped)

    while i < n:
        c = text[i]
        if c == "\\":
            if text[i + 1 : i + 2] != "\n":
                buf = (buf or "") + text[i + 1 : i + 2]
            i += 2
        elif c == "'" or text.startswith("$'", i):
            start = i + (2 if c == "$" else 1)
            end = start
            while text[end] != "'":
                end += 2 if c == "$" and text[end] == "\\" else 1
            body = text[start:end]
            if c == "$":
                body = body.encode("latin-1", "backslashreplace").decode("unicode_escape")
            buf, quoted, i = (buf or "") + body, True, end + 1
        elif c == '"':
            buf, quoted, i = buf or "", True, i + 1
            while text[i] != '"':
                if text[i] == "\\" and text[i + 1] in '"\\$`\n':
                    buf += text[i + 1].replace("\n", "")
                    i += 2
                elif text.startswith("$(", i) or text[i] == "`":
                    dollar = text[i] == "$"
                    end = _closing_paren(text, i + 2) if dollar else text.index("`", i + 1)
                    subs.append(text[i + (2 if dollar else 1) : end])
                    buf += text[i : end + 1]
                    i = end + 1
                else:
                    buf += text[i]
                    i += 1
            i += 1
        elif text.startswith(("$(", "<(", ">("), i):
            end = _closing_paren(text, i + 2)
            subs.append(text[i + 2 : end])
            buf = (buf or "") + text[i : end + 1]
            i = end + 1
        elif c == "`":
            end = text.index("`", i + 1)
            subs.append(text[i + 1 : end])
            buf = (buf or "") + text[i : end + 1]
            i = end + 1
        elif c == "#" and buf is None:
            while i < n and text[i] != "\n":
                i += 1
        elif c in " \t\r":
            end_word()
            i += 1
        elif c == "\n":
            end_segment()
            i += 1
            for owner, delimiter, strip_tabs, literal in heredocs:
                body = []
                while i < n:
                    stop = text.find("\n", i)
                    stop = n if stop < 0 else stop
                    line, i = text[i:stop], stop + 1
                    if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                        break
                    body.append(line)
                owner.stdin += "\n".join(body) + "\n"
                if not literal:
                    subs.extend(_substitutions(owner.stdin))
            heredocs = []
        elif c in "<>" or text.startswith("&>", i):
            if buf is not None and buf.isdigit() and not quoted:
                buf = None  # file descriptor number, as in 2>
            end_word()
            op = re.compile(r"<<<|<<-?|<>|<&|<|&>>?|>>|>\||>&|>").match(text, i).group()  # type: ignore[union-attr]
            i += len(op)
            duplicate = re.compile(r"\d+|-").match(text, i) if op in (">&", "<&") else None
            if duplicate:
                i = duplicate.end()
            else:
                expect = {"<<<": "here", "<<": "heredoc", "<<-": "heredoc-", "<": "in", "<&": "in"}.get(op, "out")
        elif c in ";&|()":
            op = c * 2 if text.startswith(c * 2, i) and c in ";&|" else c
            i += len(op)
            if op == "|" and text[i : i + 1] == "&":
                i += 1
            end_segment(piped=op == "|")
            if c in "()":
                segments.append(Segment(mark=c))
        else:
            buf = (buf or "") + c
            i += 1
    end_segment()
    return segments, subs


SHELLS = frozenset("sh bash zsh dash ksh fish".split())
_KEYWORDS = frozenset("{ } ! if then elif else fi do done while until time".split())
_WRAPPERS = frozenset(
    "env command exec builtin nohup nice ionice timeout gtimeout stdbuf sudo doas setsid caffeinate xargs parallel".split()
)
_ASSIGN = re.compile(r"[A-Za-z_]\w*\+?=")
_MAX_DEPTH = 8
_MAX_SCRIPT_BYTES = 1 << 20


def _identify(seg: Segment) -> None:
    """Strip keywords, assignments and wrappers to find the command that really runs."""
    words = list(seg.words)
    while words and words[0] in _KEYWORDS:
        words.pop(0)
    while words:
        if _ASSIGN.match(words[0]):
            seg.assigns.append(words.pop(0))
            continue
        name = os.path.basename(words[0])
        if name not in _WRAPPERS or (name == "command" and words[1:2] and words[1] in ("-v", "-V")):
            break
        seg.xargs = seg.xargs or name in ("xargs", "parallel")
        words.pop(0)
        while words and (words[0].startswith("-") or re.fullmatch(r"\d+(\.\d+)?[smhd]?", words[0])):
            words.pop(0)
    if words:
        seg.cmd, seg.args = os.path.basename(words[0]), words[1:]
        seg.words = words


def _script_text(seg: Segment) -> Optional[str]:
    """Shell source that this segment executes, if we can get at it."""
    if seg.cmd == "eval":
        return " ".join(seg.args)
    path: Optional[str] = None
    if seg.cmd in SHELLS:
        for k, arg in enumerate(seg.args):
            if re.fullmatch(r"-[a-z]*c[a-z]*", arg):
                return seg.args[k + 1] if k + 1 < len(seg.args) else None
            if not arg.startswith(("-", "+")):
                path = arg
                break
        else:
            return seg.stdin or None
    elif seg.cmd in ("source", "."):
        path = seg.args[0] if seg.args else None
    elif seg.words and "/" in seg.words[0]:
        path = seg.words[0]
    if not path or seg.cwd is None:
        return None
    target = seg.cwd / os.path.expanduser(path)
    if not target.is_file():
        return None
    with open(target, "rb") as handle:
        data = handle.read(_MAX_SCRIPT_BYTES + 1)
    if seg.words and seg.words[0] == path and not re.match(rb"#!.*\b(?:ba|z|da|k)?sh\b", data):
        return None  # some other kind of executable
    if len(data) > _MAX_SCRIPT_BYTES:
        raise Deny(f"shell script {path} is too large to check")
    return data.decode("utf-8", "replace")


def walk_shell(command: str, cwd: Optional[Path], _depth: int = 0) -> Iterator[Segment]:
    """Yield every simple command that `command` would run, nested ones included."""
    if _depth > _MAX_DEPTH:
        raise Deny("shell command is nested too deeply to check")
    try:
        segments, subs = split_shell(command)
    except (ValueError, IndexError):
        raise Deny("shell command could not be parsed (unbalanced quotes or parentheses)") from None
    for body in subs:
        yield from walk_shell(body, cwd, _depth + 1)
    scopes: list = []
    for seg in segments:
        if seg.mark:
            if seg.mark == "(":
                scopes.append(cwd)
            elif scopes:
                cwd = scopes.pop()
            continue
        _identify(seg)
        seg.cwd = cwd
        yield seg
        script = _script_text(seg)
        if script:
            yield from walk_shell(script, cwd, _depth + 1)
        if seg.cmd in ("cd", "pushd", "popd"):
            target = next((a for a in seg.args if not a.startswith("-") or a == "-"), "~")
            if seg.cmd == "popd" or target == "-" or re.search(r"[$`]", target):
                cwd = None
            elif cwd is not None or os.path.isabs(os.path.expanduser(target)):
                cwd = (cwd or Path("/")) / os.path.expanduser(target)


# ------------------------------------------------------------------------ path guarding


def spellings(text: str, cwd: Optional[Path]) -> list:
    """The absolute paths `text` could mean: as written, and with symlinks resolved."""
    text = os.path.expanduser(text)
    if cwd is None and not os.path.isabs(text):
        return []
    full = os.path.join(str(cwd or "/"), text)
    return [Path(os.path.normpath(full)), Path(os.path.realpath(full))]


def expand(word: str, cwd: Optional[Path], limit: int = 2000) -> list:
    """A shell word plus whatever it globs to right now."""
    if cwd is None or not re.search(r"[*?\[]", word):
        return [word]
    matches = []
    for match in glob.iglob(os.path.join(str(cwd), os.path.expanduser(word)), recursive=True):
        matches.append(match)
        if len(matches) >= limit:
            raise Deny(f"'{word}' matches too many files to check; narrow it")
    return [word, *matches]


@dataclass(frozen=True)
class Guard:
    """A set of protected locations."""

    owns: Callable[[Path], bool]
    pattern: re.Pattern  # the same locations as they appear inside free text

    def covers(self, text: str, cwd: Optional[Path]) -> bool:
        return any(self.owns(p) for p in spellings(text, cwd))

    def mentioned(self, word: str, cwd: Optional[Path]) -> bool:
        if cwd is not None and re.fullmatch(r"[\w./~-]+", word):
            return self.covers(word, cwd)  # a plain path: where it leads beats how it is spelled
        if self.pattern.search(word):
            return True
        options = expand(word, cwd)
        if "=" in word:  # of=PATH, --output=PATH
            options += expand(word.split("=", 1)[1], cwd)
        return any(len(o) < 4096 and "\0" not in o and self.covers(o, cwd) for o in options)

    def inside(self, directory: Path) -> bool:
        """True if something protected lives somewhere below `directory`."""
        for count, (here, subdirs, files) in enumerate(os.walk(directory)):
            if count > 20000:
                raise Deny(f"{directory} is too large to check for protected files; narrow the command")
            subdirs[:] = [d for d in subdirs if d not in (".git", "node_modules", ".venv")]
            if any(self.owns(Path(here, name)) for name in [*subdirs, *files]):
                return True
        return False


# Commands that only read their operands. Anything not listed is assumed to write.
READ_ONLY = frozenset(
    """cat less more head tail grep egrep fgrep rg ag diff cmp comm ls stat wc file du tree readlink
    realpath basename dirname sha256sum shasum md5 md5sum cksum od hexdump strings cut tr sort nl jq
    column echo printf test [ [[ true false cd pushd popd which type command man
    verilator iverilog vvp sby pytest gh""".split()
)
_GIT_SAFE = frozenset(
    "add blame cat-file check-attr check-ignore commit describe diff fetch grep log ls-files ls-tree push rev-parse show status".split()
)
_WRITES_CWD = frozenset("verilator iverilog vvp sby pytest".split())
_OUTPUT_FLAGS = {
    "sort": ("-o", "--output"),
    "diff": ("--output",),
    "tree": ("-o",),
    "git": ("-o", "--output"),
    "verilator": ("-o", "--Mdir", "-Mdir"),
    "iverilog": ("-o",),
    "sby": ("-d", "--prefix"),
    "pytest": ("--basetemp", "--junitxml", "--junit-xml"),
}
_FIND_ACTIONS = re.compile(r"-(delete|exec|execdir|ok|okdir|fprint.*|fls)$")
_DESTRUCTIVE = frozenset("rm mv chmod chown shred truncate rsync trash".split())


def git_subcommand(args: list) -> str:
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg in ("-C", "-c"):
            skip = True
        elif not arg.startswith("-"):
            return arg
    return ""


def is_harness_cli(seg: Segment) -> bool:
    """`python3 core/.../x.py`: our own checkers take protected paths as input."""
    script = next((a for a in seg.args if not a.startswith("-")), "")
    if not seg.cmd.startswith("python") or "-c" in seg.args or "-m" in seg.args or not script:
        return False
    parents = [p.parent for p in spellings(script, seg.cwd)]
    return bool(parents) and all(p in (ROOT / "core" / "hooks", ROOT / "core" / "okf") for p in parents)


def _landings(seg: Segment) -> list:
    """Paths a copy-like command creates or overwrites: the destination, and each source inside it."""
    if seg.cmd not in ("cp", "mv", "install", "ln"):
        return []
    operands: list = []
    dest: Optional[str] = None
    args = iter(seg.args)
    for arg in args:
        if arg.startswith("--target-directory="):
            dest = arg.split("=", 1)[1]
        elif re.fullmatch(r"-[a-zA-Z]*t|--target-directory", arg):
            dest = next(args, "")
        elif not arg.startswith("-"):
            operands.append(arg)
    if dest is None:
        if len(operands) < 2:
            return []
        dest = operands.pop()
    return [dest, *(os.path.join(dest, os.path.basename(s.rstrip("/"))) for s in operands)]


def _only_reads(seg: Segment, hit: Callable[[str], bool]) -> bool:
    if seg.cmd == "cp":  # where the copy lands has been checked; a hard link would share the file
        return not any(re.match(r"-[a-zA-Z]*l|--link", a) for a in seg.args)
    if seg.cmd == "find":
        return not any(_FIND_ACTIONS.match(a) for a in seg.args)
    if seg.cmd == "sed":
        # A script such as 'w FILE' writes; a plain file operand has no space in it.
        return not any(re.match(r"-[a-zA-Z]*i|--in-place", a) or (" " in a and hit(a)) for a in seg.args)
    if seg.cmd == "git":
        if git_subcommand(seg.args) not in _GIT_SAFE:
            return False
    elif seg.cmd not in READ_ONLY:
        return is_harness_cli(seg)
    for k, arg in enumerate(seg.args):
        for flag in _OUTPUT_FLAGS.get(seg.cmd, ()):
            if arg == flag and hit(" ".join(seg.args[k + 1 : k + 2])):
                return False
            if arg.startswith(flag) and arg != flag and hit(arg[len(flag) :].lstrip("=")):
                return False
    return True


def shell_mutation(
    command: str, cwd: Optional[Path], guard: Guard, allow: frozenset = frozenset()
) -> Optional[str]:
    """Describe how `command` could write to a guarded location, or None if it cannot.

    Default-deny: a command that names a guarded path must be known to only read it.
    `allow` lists extra commands (or git subcommands) that this guard tolerates.
    """
    segments = list(walk_shell(command, cwd))
    mentioned_anywhere = any(
        guard.pattern.search(text)
        for seg in segments
        for text in [
            *seg.args,
            *seg.assigns,
            *seg.inputs,
            "" if seg.cmd == "cat" and seg.outputs else seg.stdin,  # `cat > FILE <<EOF` is only data
        ]
    )
    for seg in segments:

        def hit(word: str, here: Optional[Path] = seg.cwd) -> bool:
            return bool(word) and guard.mentioned(word, here)

        for target in seg.outputs:
            if hit(target):
                return f"output is redirected into '{target}'"

        label = seg.cmd or "assignment"
        sub = git_subcommand(seg.args) if seg.cmd == "git" else ""
        if seg.cmd in allow or (sub and f"git {sub}" in allow):
            continue

        landings = _landings(seg)
        for landing in landings:
            if hit(landing):
                return f"'{label}' would write to '{landing}'"

        # Deleting, moving or copying over a parent directory takes the protected files with it.
        scope: list = []
        if seg.cmd in _DESTRUCTIVE or (seg.cmd == "find" and any(map(_FIND_ACTIONS.match, seg.args))):
            scope = [a for a in seg.args if not a.startswith("-")]
        elif seg.cmd == "cp" and any(re.match(r"-[a-zA-Z]*[rRa]|--(recursive|archive)", a) for a in seg.args):
            contents = any(a.endswith(("/", "/.")) for a in seg.args[:-1])  # `cp -R src/ dest` merges into dest
            scope = landings if contents else landings[1:]
        elif sub == "clean" and not any(re.match(r"-[a-zA-Z]*n|--dry-run", a) for a in seg.args):
            scope = ["."]
        for word in scope:
            for option in expand(word, seg.cwd):
                for path in spellings(option, seg.cwd)[:1]:
                    if path.is_dir() and guard.inside(path):
                        return f"'{label}' acts on '{word}', which contains protected files"

        reads = _only_reads(seg, hit)
        if any(hit(w) for w in [*seg.args, *seg.assigns, *seg.words[:1]]) and not reads:
            return f"'{label}' is not a known read-only command and it names a protected path"
        if seg.cwd is not None and guard.covers(".", seg.cwd) and seg.cmd:
            if not reads or (seg.cmd in _WRITES_CWD and "--lint-only" not in seg.args):
                return f"'{label}' runs inside a protected directory"
        if seg.stdin and guard.pattern.search(seg.stdin) and not reads and seg.cmd != "tee":
            if seg.cmd not in SHELLS:  # shells are walked command by command instead
                return f"the script piped to '{label}' names a protected path"
        if mentioned_anywhere and not reads and (
            seg.xargs
            or any(re.search(r"[$`]", a) for a in seg.args)
            or (seg.cmd in SHELLS and seg.piped and all(a.startswith("-") for a in seg.args))
        ):
            return f"'{label}' takes operands we cannot resolve in a command that names a protected path"
    return None
