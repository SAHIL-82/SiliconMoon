"""What the command center knows and keeps, apart from the agents themselves.

    Settings   backend, addresses and keys. Changed in the page, for this run of the server or in .env
    Sessions   the conversations, one JSON file each in work/ide_sessions/. Git ignores both places
    catalogue  the skills after "/", the benchmarks and RTL files after "@", and the jobs of Automations
    Focus      target, engine and variant of one prompt, from the selectors of the composer and the prompt itself
    cards      the links from a conversation to the results it renewed
"""
from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Optional

import exports

ROOT, PYTHON = exports.ROOT, exports.PYTHON
ENV = ROOT / ".env"
OLLAMA = "http://127.0.0.1:11434/v1"


class Refused(Exception):
    """A request that cannot be carried out. The message is for the user."""


def write_private(path: Path, text: str) -> None:
    """Replaces the file in one step, readable by this user only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(text)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------------- settings

SECRETS = ("GEMINI_API_KEY", "OPENAI_API_KEY")
PLAIN = ("SILICONMOON_BACKEND", "OPENAI_BASE_URL", "OPENAI_MODEL")


class Settings:
    """A value set in the page comes before the environment, and the environment before .env."""

    def __init__(self, path: Optional[Path] = None):
        self.path = path or ENV
        self._here: dict = {}
        self._lock = threading.Lock()

    def _file(self) -> dict:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            return {}
        found = (re.fullmatch(r"\s*(?:export\s+)?(\w+)\s*=\s*(.*?)\s*", line) for line in lines)
        return {m[1]: re.sub(r"""^(['"])(.*)\1$""", r"\2", m[2]) for m in found if m}

    def _find(self, name: str) -> tuple:
        for source, values in (("this session", self._here), ("environment", os.environ), (".env", self._file())):
            if name in values and (values[name] or source == "this session"):
                return values[name], source
        return "", None

    def get(self, name: str) -> str:
        return self._find(name)[0]

    def describe(self) -> dict:
        """For the page. A key itself is never sent back, only whether there is one."""
        out = {}
        for name in (*PLAIN, *SECRETS):
            value, source = self._find(name)
            out[name] = {"set": bool(value), "source": source if value else None, **({} if name in SECRETS else {"value": value})}
        return out

    def change(self, values: Any, remember: Any = False) -> None:
        """remember: also in .env. An empty value forgets it, in .env too."""
        if not isinstance(values, dict) or not set(values) <= {*PLAIN, *SECRETS}:
            raise Refused("Unknown setting.")
        for name, value in values.items():
            # Nothing that could end the line in .env or need quotes there.
            if not isinstance(value, str) or not re.fullmatch(r"[\w.:/@+=~?&%,\[\]-]{0,500}", value, re.A):
                raise Refused(f"{name} has characters that are not allowed.")
            if name == "OPENAI_BASE_URL" and value and not re.match(r"https?://[^/]", value):
                raise Refused("The address must begin with http:// or https://.")
        with self._lock:
            stored = self._file()
            lasting = {n: v for n, v in values.items() if (remember is True and v) or (not v and n in stored)}
            if lasting:
                self._save(lasting)
            self._here.update(values)

    def _save(self, values: dict) -> None:
        asked = subprocess.run(["git", "-C", str(self.path.parent), "check-ignore", "-q", self.path.name], capture_output=True, check=False)
        if asked.returncode == 1:
            raise Refused(f"Git does not ignore {self.path.name}, so nothing was saved there.")
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.is_file() else []
        kept = [line for line in lines if not re.match(rf"\s*(?:export\s+)?(?:{'|'.join(values)})\s*=", line)]
        write_private(self.path, "\n".join([*kept, *(f"{n}={v}" for n, v in values.items() if v)]) + "\n")


# --------------------------------------------------------------------------------- sessions


def merged(events: Iterable) -> list:
    """The same events with the pieces of a text joined, and without output that the result repeats."""
    events = list(events)
    over, out = {e["id"] for e in events if e["type"] == "tool_result"}, []
    for event in events:
        if event["type"] == "tool_output" and event["id"] in over:
            continue
        last = out[-1] if out else {}
        if event["type"] in ("text", "thinking", "tool_output") and (last.get("type"), last.get("id")) == (event["type"], event["id"]):
            out[-1] = {**last, "text": last["text"] + event["text"]}
        else:
            out.append(event)
    return out


@dataclass
class Session:
    id: str
    title: str
    created: float
    updated: float
    backend: str = ""
    runs: list = field(default_factory=list)  # {"id", "events"}
    memory: dict = field(default_factory=dict)  # backend -> what it needs to go on

    def summary(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "title", "created", "updated", "backend")}

    def recap(self, since: int = 0, limit: int = 6000) -> str:
        """The runs from number `since` on, for a backend that has not taken part in them."""
        told = []
        for run in self.runs[since:]:
            texts = [e for e in run["events"] if e["type"] == "text"]
            last = "".join(e["text"] for e in texts if e["id"] == texts[-1]["id"]) if texts else "(no answer)"
            told.append(f"User: {next((e['prompt'] for e in run['events'] if e['type'] == 'start'), '')}\nAnswer: {last.strip()}")
        return "\n\n".join(told)[-limit:]


class Sessions:
    SCHEMA = "siliconmoon.ide_session/1"

    def __init__(self, folder: Optional[Path] = None):
        self.folder = folder or exports.WORK / "ide_sessions"
        self._lock = threading.Lock()
        self._known: dict = {}
        for path in self.folder.glob("*.json"):
            if session := self._read(path.stem):
                self._known[session.id] = session.summary()

    def _read(self, session_id: Any) -> Optional[Session]:
        if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-f]{12}", session_id):
            return None
        try:
            held = json.loads((self.folder / f"{session_id}.json").read_text(encoding="utf-8"))
            if held.pop("schema") != self.SCHEMA or held["id"] != session_id:
                return None
            session = Session(**held)
            for run in session.runs:
                if not run["events"] or run["events"][-1]["type"] != "done":  # the server ended before the run did
                    t = run["events"][-1]["t"] if run["events"] else 0
                    run["events"] += [
                        {"type": "error", "t": t, "message": "The server ended during this run."},
                        {"type": "done", "t": t, "status": "error", "seconds": t, "cost": None, "turns": None},
                    ]
            return session
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None  # not one of ours, or damaged: it stays on disk and out of the list

    def list(self) -> list:
        with self._lock:
            return sorted(self._known.values(), key=lambda s: s["updated"], reverse=True)

    def new(self, title: str) -> Session:
        now = time.time()
        line = " ".join(title.split())
        return Session(secrets.token_hex(6), line if len(line) <= 60 else line[:59] + "…", now, now)

    def open(self, session_id: Any) -> Session:
        session = self._read(session_id)
        if session is None:
            raise Refused("This conversation does not exist.")
        return session

    def save(self, session: Session) -> None:
        runs = [{"id": r["id"], "events": merged(list(r["events"]))} for r in session.runs]
        with self._lock:
            session.updated = time.time()
            self._known[session.id] = session.summary()
            held = {"schema": self.SCHEMA, **session.summary(), "runs": runs, "memory": session.memory}
            write_private(self.folder / f"{session.id}.json", json.dumps(held))

    def delete(self, session_id: Any) -> None:
        """For good. The results of its runs stay in work/."""
        session = self.open(session_id)  # so nothing but a conversation can be named
        with self._lock:
            (self.folder / f"{session.id}.json").unlink(missing_ok=True)
            self._known.pop(session.id, None)


class JobLog:
    """When each job of Automations last ran, and how it ended."""

    def __init__(self):
        self.path = exports.WORK / "ide_sessions" / "automations.json"
        self._lock = threading.Lock()

    def all(self) -> dict:
        try:
            held = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return held if isinstance(held, dict) else {}

    def record(self, job: str, status: str, seconds: float, session: str) -> None:
        with self._lock:
            write_private(self.path, json.dumps({**self.all(), job: {"status": status, "seconds": seconds, "at": time.time(), "session": session}}))


# -------------------------------------------------------------------------------- catalogue

SKILL_TABS = {"waveform-rca": "wave", "cpu-formal": "formal", "accel-opt": "accel", "ppa-postsilicon": "ppa"}
TAB_ENGINES = dict(zip(("wave", "formal", "accel", "ppa"), exports.ENGINES))
BENCHMARKS = {
    "cpu_riscv_div_race": ("wave", "RISC-V divider: a race in the handshake"),
    "gpu_warp_arbiter_deadlock": ("wave", "GPU warp arbiter: a deadlock through lost credits"),
    "tpu_systolic_underfill": ("wave", "TPU systolic array: skew lanes that underfill"),
    "cpu_ooo_pipeline": ("formal", "Pipelined RISC-V core, proved compositionally"),
    "gpu_simt_kernel": ("accel", "GPU SIMT kernel schedule"),
    "tpu_mxu_tiling": ("accel", "TPU matrix unit tiling"),
}
RTL = tuple(n for n, (tab, _) in BENCHMARKS.items() if tab != "accel")
AUDITED = tuple(n for n, (tab, _) in BENCHMARKS.items() if tab == "wave")  # by the SVA firewall
MODES = {  # tab -> (label, the targets that its engine takes)
    "wave": ("Waveform RCA & SVA", RTL),
    "formal": ("CPU Formal TCB", ("cpu_ooo_pipeline",)),
    "accel": ("GPU/TPU Optimizer", tuple(n for n in BENCHMARKS if n not in RTL)),
    "ppa": ("PPA & Post-Silicon", RTL),
}
VARIANTS = {
    "shipped": ("shipped (buggy)", "The RTL as delivered, which has the bug"),
    "golden": ("golden (fixed)", "The fixed RTL, a locked referee"),
}


@dataclass(frozen=True)
class Job:
    """A fixed sequence of engine commands. It needs no model."""

    id: str
    title: str
    text: str
    tab: str
    steps: tuple  # (command, the exit statuses that are right)

    def describe(self) -> dict:
        return {"id": self.id, "title": self.title, "text": self.text, "tab": self.tab, "commands": [c for c, _ in self.steps]}


LINT = (("make lint", (0,)),)  # the Stage-0 governor asks for a current one before any solver runs


def _renew(tab: str) -> tuple:
    # The shipped CPU has a bug, so there the only right outcome is exit status 1: refuted.
    return tuple((c, (1,) if "--variant shipped" in c else (0,)) for c in exports.REGENERATE[TAB_ENGINES[tab]])


JOBS = {
    job.id: job
    for job in (
        Job("rca-sweep", "Regression RCA Sweep", "Finds the root cause in all four failing waveforms.", "wave",
            LINT + ((f"{PYTHON} benchmarks/bench.py rca", (0,)),)),
        Job("sva-audit", "Full SVA Firewall Audit", "Judges every assertion by reachability and mutation kills, and renews the waveform results.",
            "wave", LINT + _renew("wave")),
        Job("cpu-formal", "CPU Formal Re-Certification", "Refutes the shipped pipeline, proves the fixed one, and has the trusted checker certify it.",
            "formal", LINT + _renew("formal")),
        Job("accel", "GPU/TPU Campaign", "Searches both kernels, checks the yardstick for drift, and audits the winners.", "accel", _renew("accel")),
        Job("ppa", "PPA + Post-Silicon Check", "Compares area and depth of each fix, and ranks the suspects from six silicon signals.", "ppa",
            LINT + _renew("ppa")),
    )
}  # fmt: skip
SKILL_JOBS = {"waveform-rca": "sva-audit", "cpu-formal": "cpu-formal", "accel-opt": "accel", "ppa-postsilicon": "ppa"}


def scoped(tab: str, benches: tuple = (), variant: Optional[str] = None, audit: bool = False) -> Job:
    """What the engine of this tab runs for these targets and this variant, as far as it can tell them apart.

    audit: judge the assertions too, which takes up to a minute per target.
    """
    skill = next(name for name, of in SKILL_TABS.items() if of == tab)
    job = JOBS[SKILL_JOBS[skill]]
    if tab == "wave" and benches:  # these only print: `report` for one target would drop the others from the export
        judged = [b for b in benches if b in AUDITED] if audit else []
        steps = (*LINT, (f"{PYTHON} benchmarks/bench.py audit {' '.join(judged)}", (0,))) if judged else ()
        return replace(job, id="", steps=(*steps, (f"{PYTHON} benchmarks/bench.py rca {' '.join(benches)}", (0,))))
    if tab == "formal" and variant:
        return replace(job, id="", steps=LINT + tuple(s for s in _renew(tab) if ("--variant shipped" in s[0]) == (variant == "shipped")))
    return job  # two_loop.py and fix_auditor.py export all targets at once, for the same reason


@dataclass(frozen=True)
class Focus:
    """What one prompt is about. What the prompt names with "/" or "@" comes before the selectors."""

    tabs: tuple = ()  # the engines; the first is the one that a run without a model uses
    benches: tuple = ()
    target: Optional[str] = None  # these three as selected, unless the prompt overrides them
    mode: Optional[str] = None
    variant: Optional[str] = None

    @classmethod
    def of(cls, prompt: str, asked: Any = None, skill: Optional[str] = None) -> Focus:
        """asked: {"target", "mode", "variant"} from the page. Each may be missing, for all targets, any engine, both variants."""
        asked = {} if asked is None else asked
        if not isinstance(asked, dict) or not set(asked) <= {"target", "mode", "variant"}:
            raise Refused("Unknown selector.")
        target, mode, variant = (asked.get(k) or None for k in ("target", "mode", "variant"))
        for value, known in ((target, BENCHMARKS), (mode, MODES), (variant, VARIANTS)):
            if value is not None and (not isinstance(value, str) or value not in known):
                raise Refused(f"Unknown selection: {value!r:.60}.")
        if target and mode and target not in MODES[mode][1]:
            raise Refused(f"{MODES[mode][0]} does not take {target}.")
        named_skills, named = mentioned(prompt)
        named_skills = named_skills or ([skill] if skill else [])
        wanted = [SKILL_TABS[s] for s in named_skills]
        if mode and (mode not in wanted if wanted else named and not any(b in MODES[mode][1] for b in named)):
            mode = None
        if named:
            target = None
        benches = tuple(dict.fromkeys(named or ([target] if target else [])))
        tabs = tuple(dict.fromkeys(wanted or ([mode] if mode else [BENCHMARKS[b][0] for b in benches])))
        benches = tuple(b for b in benches if any(b in MODES[t][1] for t in tabs))
        if tabs == ("accel",):
            variant = None  # a kernel has no RTL
        return cls(tabs, benches, target if target in benches else None, mode, variant)

    def selected(self) -> dict:
        return {k: getattr(self, k) for k in ("target", "mode", "variant") if getattr(self, k)}

    def job(self) -> Optional[Job]:
        if not self.tabs:
            return None
        tab = self.tabs[0]
        return scoped(tab, tuple(b for b in self.benches if b in MODES[tab][1]), self.variant, audit=self.mode == "wave")

    def explained(self) -> str:
        """The selection, for a model."""
        if not self.selected():
            return ""
        lines = ["Selected in the composer, for this prompt only. If the prompt itself asks for something else, follow the prompt."]
        if self.target:
            lines.append(f"- Target: {self.target}, in benchmarks/{self.target}. Work on this one only.")
        if self.mode:
            skill = next(name for name, tab in SKILL_TABS.items() if tab == self.mode)
            lines.append(f"- Engine: {MODES[self.mode][0]}. Use no other engine, and follow .agents/skills/{skill}/SKILL.md.")
        if self.variant:
            label, text = VARIANTS[self.variant]
            lines.append(
                f"- Variant: {label}. {text}. Of the engines only cegar_loop.py takes it, as --variant {self.variant}; "
                "the others compare both variants by themselves, so report what concerns this one."
            )
        if self.target or self.mode:
            lines.append("- Engine commands for this selection: " + "; then ".join(c for c, _ in self.job().steps))
        if self.tabs == ("accel",):
            lines.append("- Do not pass a single kernel to two_loop.py: its export would lose the results of the other one.")
        return "\n".join(lines)


def selectors() -> dict:
    """The choices of the composer."""
    return {
        "targets": [{"id": n, "tab": tab, "text": text, "modes": [m for m, (_, takes) in MODES.items() if n in takes]} for n, (tab, text) in BENCHMARKS.items()],
        "modes": [{"id": m, "label": label} for m, (label, _) in MODES.items()],
        "variants": [{"id": v, "label": label, "text": text} for v, (label, text) in VARIANTS.items()],
    }


def skills() -> list:
    found = []
    for path in sorted((ROOT / ".agents" / "skills").glob("*/SKILL.md")):
        head = re.match(r"---\n(.*?)\n---", path.read_text(encoding="utf-8"), re.S)
        text = re.search(r"^description:\s*(?:>-?\s*\n)?((?:.+\n?)(?:^[ \t]+.+\n?)*)", head[1] if head else "", re.M)
        whole = " ".join(text[1].split()) if text else ""
        name = path.parent.name
        found.append({
            "name": name, "short": whole.split(". ")[0].rstrip(".") + ".", "description": whole, "tab": SKILL_TABS.get(name),
            "file": str(path.relative_to(ROOT)),
        })  # fmt: skip
    return found


def catalogue() -> dict:
    """What "/" and "@" complete to."""
    rtl = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "benchmarks").glob("*/rtl/*.sv"))
    return {
        "skills": skills(),
        "benchmarks": [{"name": n, "tab": tab, "text": text} for n, (tab, text) in BENCHMARKS.items() if (ROOT / "benchmarks" / n).is_dir()],
        "files": rtl,
    }


def mentioned(prompt: str) -> tuple:
    """(skills, benchmarks) named with "/" and "@"."""
    words = re.findall(r"(?<!\S)([/@])([\w-]+)(?![\w/.-])", prompt)
    return [w for sign, w in words if sign == "/" and w in SKILL_TABS], [w for sign, w in words if sign == "@" and w in BENCHMARKS]


def explained(prompt: str) -> str:
    """The same for a model, which does not know these shorthands."""
    picked, benches = mentioned(prompt)
    notes = [f"/{s} is a skill of this repository: read and follow .agents/skills/{s}/SKILL.md." for s in dict.fromkeys(picked)]
    return "\n".join(notes + [f"@{b} is the benchmark in benchmarks/{b}." for b in dict.fromkeys(benches)])


def workspace() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False).stdout.strip()

    return {"name": ROOT.name, "path": str(ROOT), "branch": git("branch", "--show-current") or git("rev-parse", "--short", "HEAD") or "no branch"}


# ------------------------------------------------------------------------------------ cards


def cards(engines: Iterable, benchmarks: Iterable = (), variant: Optional[str] = None) -> list:
    """Links to results: the tab, what to show in it, and the finding in a few words. Those of `variant` come first."""
    data, out, only = exports.collect()["engines"], [], set(benchmarks)

    def add(tab: str, title: str, text: str, status: Optional[str] = None, **view: Any) -> None:
        out.append({"tab": tab, "title": title, "text": text, "status": status, **view})

    for engine in engines:
        entry = data.get(engine)
        if not entry or not entry["available"]:
            continue
        content = entry["data"]
        try:
            if engine == exports.WAVE:
                for name, bench in content["benchmarks"].items():
                    first = bench["rca"]["first_divergence"]
                    if first and (not only or name in only):
                        add("wave", "Waveform RCA", f"{name} · Cycle {first['cycle']}", benchmark=name)
            elif engine == exports.FORMAL:
                for graph in sorted(content["graphs"], key=lambda g: variant is not None and g["variant"] != variant):
                    nodes = graph["nodes"]
                    refuted = next((n["evidence"].get("cycle") for n in nodes if n["status"] == "REFUTED"), None)
                    proved = f"{sum(n['status'] == 'PROVED' for n in nodes)}/{len(nodes)} Proved"
                    found = proved if refuted is None else f"Refuted in cycle {refuted}"
                    add("formal", "CPU Formal DAG", f"{graph['variant']} RTL · {found}", graph["signoff"]["status"],
                        graph=f"{graph['benchmark']}, {graph['variant']} RTL")  # fmt: skip
            elif engine == exports.ACCEL:
                shown = {n: c for n, c in content["campaigns"].items() if n in only} or content["campaigns"]
                gains = [f"{c['verified_speedup']:.1f}x" if c["verified_speedup"] else "none" for c in shown.values()]
                states = {c["signoff"]["status"] for c in shown.values()}
                name = next(iter(shown)) if len(shown) == 1 else None
                add("accel", "GPU/TPU Speedup", f"{name} · {gains[0]}" if name else " / ".join(gains),
                    states.pop() if len(states) == 1 else "UNSEALED", benchmark=name)  # fmt: skip
            elif engine == exports.PPA:
                for found in content["post_silicon"].values():
                    first = found["suspects"][0]["signal"] if found["suspects"] else "no suspect"
                    add("ppa", "PPA & Post-Silicon", f"#1 {first}", found["signoff"]["status"])
        except (KeyError, TypeError, IndexError, AttributeError):
            continue  # the drawer says what is wrong with an export
    return out
