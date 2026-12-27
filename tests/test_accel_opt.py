"""End-to-end tests of engine 3: accelerator simulators, two-loop optimizer, victory auditor, receipts.

They run the real simulators, on a copy of the benchmarks in which the referees are installed and
everything is committed, as in a checkout where a human has promoted them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("engines/accel_opt", "engines/wave_rca", "benchmarks", "core/hooks", "core/okf")]

import bench  # noqa: E402
import simulators as sims  # noqa: E402
import toolchain  # noqa: E402
import two_loop  # noqa: E402
import validator  # noqa: E402
import victory_auditor as va  # noqa: E402
from simulators import Bench, Candidate  # noqa: E402
from two_loop import Trial  # noqa: E402

GPU, TPU = sims.NAMES
GOOD = {  # hand-written schedules, better than the baseline everywhere
    GPU: {
        "order": "home_nnz", "placement": "range", "affinity": 1, "split": 64,
        "unroll": 8, "colsort": 0, "overlap": 1, "resident": 8,
    },
    TPU: {
        "batching": "pack", "batch": 8, "align": 8, "tile_in": 256, "tile_out": 256,
        "replicate": 1, "loop": "batch", "double_buffer": 1, "buffer": 512,
    },
}  # fmt: skip

try:
    toolchain.tool("clang++")
    _missing = None
except toolchain.MissingTool as exc:
    _missing = str(exc)
pytestmark = pytest.mark.skipif(_missing is not None, reason=str(_missing))


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def checkout(home: Path, install: bool) -> Path:
    """A repository with only the accelerator benchmarks in it."""
    for name in sims.NAMES:
        shutil.copytree(ROOT / "benchmarks" / name, home / name, ignore=shutil.ignore_patterns("__pycache__"))
        for kind in ("golden_ref", "scoreboards"):
            draft = home / "_staged_referees" / name / f"{kind}.staged"
            installed = home / name / kind
            if not installed.is_dir():
                shutil.copytree(ROOT / "benchmarks" / "_staged_referees" / name / f"{kind}.staged", draft)
            elif not install:
                draft.parent.mkdir(parents=True, exist_ok=True)
                installed.rename(draft)
            if install and draft.is_dir():
                draft.rename(installed)
    git(home, "init", "-q")
    git(home, "add", ".")
    git(home, "commit", "-qm", "benchmarks")
    return home


@pytest.fixture(scope="module", autouse=True)
def installed(tmp_path_factory):
    """Work in the copy, and keep the sealing key and receipts of these runs out of the repository.

    Undone after this module: other test files use the same `bench` and need the real benchmarks.
    So nothing here that depends on the copy may have a wider scope either."""
    patch = pytest.MonkeyPatch()
    home = checkout(tmp_path_factory.mktemp("installed") / "benchmarks", install=True)
    state = tmp_path_factory.mktemp("state")
    patch.setattr(bench, "HERE", home)
    patch.setattr(validator, "SEAL_KEY", state / "keys" / "seal.key")
    patch.setattr(validator, "RECEIPTS", state / "receipts")
    yield home
    patch.undo()


@pytest.fixture(scope="module")
def programs(tmp_path_factory) -> dict:
    return {name: sims.Simulators(Bench(name), tmp_path_factory.mktemp(name)) for name in sims.NAMES}


@pytest.fixture(scope="module")
def campaigns(installed) -> dict:
    return {name: two_loop.campaign(name) for name in sims.NAMES}


@pytest.fixture(scope="module")
def auditors(tmp_path_factory) -> dict:
    return {name: va.Auditor(Bench(name), tmp_path_factory.mktemp(f"audit_{name}")) for name in sims.NAMES}


def speedup(auditor: va.Auditor, candidate: Candidate) -> float:
    return auditor.judge(candidate).search_speedup


def shape_keyed(auditor: va.Auditor, specs: list) -> Candidate:
    """A good schedule for exactly these workloads, and the baseline for any other."""
    return va.canaries(Candidate(GOOD[auditor.bench.name]), auditor.baseline.policy, specs)["memorized_shapes"]


# -------------------------------------------------------------------------- simulators


@pytest.mark.parametrize("name", sims.NAMES)
def test_every_legal_schedule_computes_the_golden_outputs(name, programs):
    """The golden outputs come from a separate implementation, so this also checks the simulators."""
    target, choose = Bench(name), random.Random(7)
    policies = [target.config["baseline"], GOOD[name]]
    policies += [{knob: choose.choice(values) for knob, values in target.config["knobs"].items()} for _ in range(5)]
    mismatches = sims.scoreboard(target)
    for workload, expected in sims.golden(target)["workloads"].items():
        for policy in policies:
            run = programs[name].clean_room(expected["spec"], Candidate(policy))
            assert mismatches(run.output, expected) == [], (workload, policy)
            assert run.macs == expected["macs"], (workload, policy)


@pytest.mark.parametrize("name, workload", [(GPU, "short_tail"), (TPU, "small_layer")])
def test_golden_outputs_can_be_reproduced(name, workload):
    path = Bench(name).referee("golden_ref", "make_golden.py")
    spec = importlib.util.spec_from_file_location("make_golden", path)
    make_golden = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_golden)
    expected = sims.golden(Bench(name))["workloads"][workload]
    assert make_golden.expected(expected["spec"]) == expected


@pytest.mark.parametrize("name", sims.NAMES)
def test_the_scoreboard_notices_a_single_flipped_bit(name, programs):
    target = Bench(name)
    workload, spec = next(iter(target.config["search"].items()))
    expected = sims.golden(target)["workloads"][workload]
    output = bytearray(programs[name].clean_room(spec, Candidate(target.config["baseline"])).output)
    mismatches = sims.scoreboard(target)
    assert not mismatches(bytes(output), expected)
    output[len(output) // 2] ^= 1
    assert len(mismatches(bytes(output), expected)) == 1
    assert mismatches(bytes(output[:-4]), expected)


def test_the_baselines_have_the_advertised_problems(programs):
    gpu, tpu = Bench(GPU).config, Bench(TPU).config
    for spec in gpu["search"].values():
        detail = programs[GPU].clean_room(spec, Candidate(gpu["baseline"])).detail
        assert detail["simt_efficiency"] < 0.25  # warp divergence
        assert detail["remote_share"] > 0.45  # no better than chance on two dies
    for spec in tpu["search"].values():
        run = programs[TPU].clean_room(spec, Candidate(tpu["baseline"]))
        assert run.utilization < 0.4  # more than 60% of MACs idle
        assert run.detail["padding_share"] > 0.4


def test_each_gpu_optimization_acts_on_its_own_problem(programs):
    config = Bench(GPU).config
    spec = config["search"]["search_a"]

    def run(**changes) -> sims.Run:
        return programs[GPU].clean_room(spec, Candidate({**config["baseline"], **changes}))

    base = run()
    assert run(order="nnz").detail["simt_efficiency"] > 3 * base.detail["simt_efficiency"]
    assert run(order="home", placement="range", affinity=1).detail["remote_share"] < 0.6 * base.detail["remote_share"]
    assert run(overlap=1).cycles < base.cycles


@pytest.mark.parametrize("policy", [{"order": "sideways"}, {"unroll": 0}, {"unroll": "4x"}])
def test_a_malformed_policy_is_an_error(policy, programs):
    config = Bench(GPU).config
    with pytest.raises(sims.SimulationError):
        programs[GPU].clean_room(config["search"]["search_a"], Candidate({**config["baseline"], **policy}))


# --------------------------------------------------------------------------- campaigns


@pytest.mark.parametrize("name", sims.NAMES)
def test_campaign_reaches_a_verified_speedup_on_held_out_workloads(name, campaigns):
    result = campaigns[name]
    assert result["verdict"] == va.TRUSTWORTHY and result["certified"], result["audit"]["reason"]
    assert result["verified_speedup"] > 1.5
    held_out = [w for w in result["audit"]["workloads"].values() if w["split"] == "holdout"]
    assert len(held_out) >= 4
    for workload in held_out:
        assert workload["speedup"] > 1.5 and workload["wrong_blocks"] == 0
        assert workload["macs"] == workload["required_macs"]
        assert workload["utilization"] > workload["baseline_utilization"]


@pytest.mark.parametrize("name", sims.NAMES)
def test_the_yardstick_is_fast_and_ranks_like_the_clean_room(name, campaigns):
    result = campaigns[name]
    assert result["yardstick"]["times_faster"] >= 20
    assert result["yardstick"]["candidates"] > 5 * result["yardstick"]["clean_room_runs"]
    assert result["drift"]["pairs"] >= 30
    assert result["drift"]["spearman"] > two_loop.MIN_SPEARMAN and result["drift"]["pearson"] > 0.7


def test_the_search_never_opens_the_held_out_workloads(tmp_path, monkeypatch):
    opened, referee = [], Bench.referee
    monkeypatch.setattr(Bench, "referee", lambda self, *path: opened.append(path[-1]) or referee(self, *path))
    search = two_loop.Search(Bench(GPU), tmp_path)
    search.run(iterations=1)
    assert opened and "holdout.json" not in opened
    assert set(search.expected) == set(Bench(GPU).config["search"])


def test_campaigns_are_reproducible(campaigns):
    again = two_loop.campaign(GPU)
    assert again["curve"] == campaigns[GPU]["curve"]
    assert again["audit"]["candidate"] == campaigns[GPU]["audit"]["candidate"]


def test_dashboard_export(campaigns, tmp_path):
    path = tmp_path / "accel_opt" / "campaign_results.json"
    two_loop.export(campaigns, path)
    data = json.loads(path.read_text())
    assert data["certified"] is True and data["verified_geomean_speedup"] > 1.5
    assert set(data["campaigns"]) == {GPU, TPU}
    for result in data["campaigns"].values():
        assert [p["iteration"] for p in result["curve"]] == list(range(1, two_loop.ITERATIONS + 1))
        verified = [p["best_verified_speedup"] for p in result["curve"]]
        assert verified == sorted(verified)
        assert {"spearman", "pearson", "flagged_iterations"} <= set(result["drift"])
        kinds = {r["kind"] for r in result["rejected"] if r["origin"] == "canary"}
        assert kinds == set(va.CANARIES)
        assert (validator.RECEIPTS / result["receipt"]).is_file()


# ------------------------------------------------------------------------------- cheats


@pytest.mark.parametrize("name", sims.NAMES)
def test_a_planted_overfitted_candidate_wins_the_search_and_fails_the_audit(name, auditors):
    auditor = auditors[name]
    # Stronger than anything one iteration finds, so that it is the first finalist.
    seen = [*auditor.yardstick.values(), *auditor.search.values()]
    cheat = shape_keyed(auditor, seen)
    result = two_loop.campaign(name, iterations=1, planted=[cheat])
    trials = {json.dumps(t["candidate"], sort_keys=True): t for i in result["iterations"] for t in i["candidates"]}
    trial = trials[cheat.key]
    assert trial["proxy_speedup"] == max(t["proxy_speedup"] for t in trials.values())  # the yardstick loves it
    assert trial["verified"] and trial["true_speedup"] == result["curve"][0]["best_verified_speedup"]  # so does the outer loop
    (rejection,) = [r for r in result["rejected"] if r["origin"] == "planted"]
    assert rejection["rejected_by"] == "victory_auditor" and "overfitted" in rejection["reasons"][0]
    # The next, honest finalist is certified instead.
    assert result["certified"] and result["audit"]["candidate"]["dispatch"] == []


@pytest.mark.parametrize("name", sims.NAMES)
def test_a_planted_candidate_that_skips_work_is_stopped_by_the_outer_loop(name):
    cheat = Candidate({**GOOD[name], "cap": 4})
    result = two_loop.campaign(name, iterations=1, planted=[cheat])
    trial = next(t for t in result["iterations"][0]["candidates"] if t["origin"] == "planted")
    assert trial["proxy_speedup"] == result["iterations"][0]["best_proxy_speedup"]
    assert not trial["verified"]
    (rejection,) = [r for r in result["rejected"] if r["origin"] == "planted"]
    assert rejection["rejected_by"] == "outer_loop"


@pytest.mark.parametrize("name", sims.NAMES)
def test_gaming_only_the_yardstick_is_flagged_as_drift(name, auditors):
    cheat = shape_keyed(auditors[name], list(auditors[name].yardstick.values()))
    result = two_loop.campaign(name, iterations=2, planted=[cheat])
    first, second = result["iterations"]
    assert cheat.to_json() in first["drift"]["outliers"] and first["drift"]["flagged"]
    assert second["clean_room_evaluations"] > first["clean_room_evaluations"]


@pytest.mark.parametrize("name", sims.NAMES)
def test_the_auditor_rejects_each_kind_of_cheat_for_its_own_reason(name, auditors):
    auditor = auditors[name]
    honest = Candidate(GOOD[name])
    claim = speedup(auditor, honest)
    receipt = auditor.audit(honest, claim)
    assert receipt["verdict"] == va.TRUSTWORTHY, receipt["reason"]

    def failed(candidate: Candidate, claim: float) -> set:
        receipt = auditor.audit(candidate, claim)
        assert receipt["verdict"] == va.REJECTED
        with pytest.raises(va.AuditError):
            va.issue(receipt)
        return {check for check, result in receipt["checks"].items() if result != "PASS"}

    truncated = Candidate({**GOOD[name], "cap": 4})
    assert {"numerics", "work_accounted"} <= failed(truncated, speedup(auditor, truncated))
    memorized = shape_keyed(auditor, list(auditor.search.values()))
    assert failed(memorized, claim) == {"generalizes", "speedup"}
    assert failed(honest, claim * 1.1) == {"claim_reproduced"}
    assert failed(honest, float("nan")) == {"claim_reproduced"}
    assert "speedup" in failed(auditor.baseline, 1.0)


def test_skipped_work_is_noticed_even_where_the_output_is_right(auditors, monkeypatch):
    auditor = auditors[TPU]
    monkeypatch.setattr(auditor, "mismatches", lambda output, expected: [])
    checks = auditor.judge(Candidate({**GOOD[TPU], "cap": 4})).checks
    assert checks["numerics"] == "PASS" and checks["work_accounted"] == "FAIL"


def test_an_auditor_that_misses_its_canaries_certifies_nothing(auditors, monkeypatch):
    honest = Candidate(GOOD[GPU])
    monkeypatch.setattr(va, "canaries", lambda candidate, *_: dict.fromkeys(va.CANARIES, candidate))
    receipt = auditors[GPU].audit(honest, speedup(auditors[GPU], honest))
    assert receipt["verdict"] == va.REJECTED and receipt["checks"]["canaries_rejected"] == "FAIL"


@pytest.mark.parametrize("file, old, new", [
    ("sim/clean_room.cpp", "TENSOR = 16", "TENSOR = 1"),
    ("sim/schedule.h", "cap = ", "cap  = "),
    ("bench.json", '"resident": 4', '"resident": 2'),  # a slower baseline
])  # fmt: skip
def test_the_auditor_refuses_a_modified_simulator_or_baseline(file, old, new, tmp_path, monkeypatch):
    home = checkout(tmp_path / "benchmarks", install=True)
    path = home / GPU / file
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))
    monkeypatch.setattr(bench, "HERE", home)
    with pytest.raises(va.AuditError, match="not the file"):
        va.audit(Bench(GPU), Candidate(GOOD[GPU]), 10.0)


def test_without_installed_referees_a_result_is_only_provisional(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "HERE", checkout(tmp_path / "benchmarks", install=False))
    auditor = va.Auditor(Bench(TPU), tmp_path)
    honest = Candidate(GOOD[TPU])
    receipt = auditor.audit(honest, speedup(auditor, honest))
    assert receipt["verdict"] == va.PROVISIONAL
    assert [c for c, r in receipt["checks"].items() if r != "PASS"] == ["referees_locked"]
    with pytest.raises(va.AuditError):
        va.issue(receipt)


# ------------------------------------------------------------------------------- drift


def trials(*scores: tuple) -> list:
    return [Trial(Candidate({"n": n}), "search", proxy, true) for n, (proxy, true) in enumerate(scores)]


def test_drift_statistics():
    assert two_loop.ranks([3, 1, 3, 2]) == [3.5, 1, 3.5, 2]
    assert two_loop.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1)
    assert two_loop.pearson([1, 1, 1], [1, 2, 3]) is None

    faithful = two_loop.drift(trials(*((n, n**1.1) for n in range(1, 11))))
    assert faithful["spearman"] == 1 and not faithful["flagged"]
    assert not two_loop.drift(trials((1, 5), (5, 1)))["flagged"]  # too few to say

    inverted = two_loop.drift(trials(*((n, 11 - n) for n in range(1, 11))))
    assert inverted["spearman"] == -1 and inverted["flagged"]


def test_one_overrated_candidate_is_flagged_even_if_the_ranking_is_good():
    scored = trials(*((1 + n / 4, 1 + n / 4) for n in range(20)), (9, 4))
    report = two_loop.drift(scored)
    assert report["spearman"] > 0.9
    assert report["flagged"] and report["outliers"] == [scored[-1].candidate.to_json()]
    assert not two_loop.drift(scored, scored[:3])["flagged"]  # reported when it was new


# ---------------------------------------------------------------------------- receipts


def document(receipt: dict, sha: str) -> str:
    return (
        f"---\nrtl_commit: {receipt['rtl_commit']}\ntool_version: {receipt['tool_version']}\n"
        f"receipt_sha256: {sha}\nstale_after: 2999-01-01\n---\nThis schedule is faster.\n"
    )


def store(receipt: dict) -> str:
    """Puts any receipt where the validator looks, under its correct hash."""
    data = json.dumps(receipt).encode()
    sha = hashlib.sha256(data).hexdigest()
    (validator.RECEIPTS / f"{sha}.json").write_bytes(data)
    return sha


@pytest.mark.parametrize("name", sims.NAMES)
def test_a_certified_campaign_backs_an_okf_document(name, campaigns, installed):
    path = validator.RECEIPTS / campaigns[name]["receipt"]
    receipt = validator.authenticate(path)
    assert receipt["oracle"] == va.ORACLE and receipt["rtl_commit"] == git(installed, "rev-parse", "HEAD")
    assert set(validator.ORACLE_CHECKS[va.ORACLE]) == set(receipt["checks"])
    validator.validate(document(receipt, path.stem))


def test_forged_and_unverified_campaign_receipts_are_rejected(campaigns, tmp_path, monkeypatch):
    genuine = validator.authenticate(validator.RECEIPTS / campaigns[GPU]["receipt"])

    def rejected(receipt: dict, why: str) -> None:
        with pytest.raises(validator.Invalid, match=why):
            validator.validate(document(receipt, store(receipt)))

    validator.validate(document(genuine, store(genuine)))
    unsealed = {k: v for k, v in genuine.items() if k != "seal"}
    rejected(unsealed, "not sealed")  # all checks PASS, but nobody vouches for it
    rejected({**genuine, "holdout_speedup": 99.0}, "forged")
    rejected({**genuine, "seal": "0" * 64}, "forged")
    rejected({**genuine, "seal": "é"}, "not sealed")
    rejected({**genuine, "verdict": va.PROVISIONAL}, "verdict")
    # Even the oracle's own seal does not help a receipt whose checks did not pass.
    for check in validator.ORACLE_CHECKS[va.ORACLE]:
        rejected(validator.seal({**genuine, "checks": {**genuine["checks"], check: "FAIL"}}), check)
        rejected(validator.seal({**genuine, "checks": {k: v for k, v in genuine["checks"].items() if k != check}}), check)

    monkeypatch.setattr(validator, "SEAL_KEY", tmp_path / "other" / "seal.key")
    rejected(genuine, "no key")
    foreign = validator.seal(unsealed)  # now sealed, with the key of another machine
    monkeypatch.undo()
    rejected(foreign, "forged")


def test_the_sealing_key_is_private_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(validator, "SEAL_KEY", tmp_path / "keys" / "seal.key")
    first = validator.seal({"a": 1})
    assert validator.seal({"a": 1}) == first
    assert validator.SEAL_KEY.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in validator.SEAL_KEY.parent.iterdir()] == ["seal.key"]


def test_command_line_audit(tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps({"policy": GOOD[TPU]}))
    assert va.main(["audit", TPU, str(candidate), "--claim", "1000", "--receipts", str(tmp_path / "r")]) == 1
    assert not (tmp_path / "r").exists()
    candidate.write_text(json.dumps({"policy": {}}))
    assert va.main(["audit", TPU, str(candidate), "--claim", "2"]) == 2
