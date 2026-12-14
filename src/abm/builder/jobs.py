"""งานรัน `abm experiment` เบื้องหลัง สำหรับ dashboard (Plan.md §7.8)

ใช้คนเดียวบนเครื่องเดียว (Linux): งานเป็น process ใหม่แยกจาก Streamlit (`start_new_session`) เพื่อไม่ตายตาม
การ rerun หรือปิดหน้าเว็บ ยกเลิกด้วยการปิดทั้ง process group (joblib worker อยู่ในกลุ่มเดียวกัน)

ไฟล์ในโฟลเดอร์ผลของงาน: `job.json` (CLI เขียนผ่าน `JobWriter` แบบ atomic) `job.pid` (dashboard เขียน)
`job.log` (stdout/stderr ของ CLI) สถานะ starting/running ที่ process ตายแล้วถูกตีเป็น failed ตอนอ่าน
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

JOB_FILE = "job.json"
PID_FILE = "job.pid"
LOG_FILE = "job.log"
ACTIVE = ("starting", "running")
STATES = (*ACTIVE, "done", "failed", "cancelled")


class JobBusyError(RuntimeError):
    """มีงานอื่นกำลังรันอยู่ (เครื่องเดียว ใช้ทุก core: รันได้ครั้งละงาน)"""


@dataclass
class JobStatus:
    name: str
    scenario: str
    runs: int
    state: str = "starting"
    phase: str = ""  # baseline | scenario
    done: int = 0
    total: int = 0
    started: float = field(default_factory=time.time)
    finished: float | None = None
    message: str = ""
    directory: str = ""
    kind: str = "experiment"  # experiment | robustness

    @property
    def fraction(self) -> float:
        return self.done / self.total if self.total else 0.0

    def eta_seconds(self, now: float | None = None) -> float | None:
        """เวลาที่เหลือโดยประมาณจากอัตราที่ผ่านมา (None ถ้ายังไม่มีข้อมูลหรืองานจบแล้ว)"""
        if self.state not in ACTIVE or self.done <= 0:
            return None
        elapsed = (now or time.time()) - self.started
        return elapsed / self.done * (self.total - self.done)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> JobStatus:
        return cls(**json.loads(text))


def write_status(path: Path, status: JobStatus) -> None:
    """เขียนสถานะแบบ atomic (ผู้อ่านไม่เห็นไฟล์ที่เขียนค้าง)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(status.to_json())
    temporary.replace(path)


class JobWriter:
    """ผู้เขียนสถานะฝั่ง CLI: `abm experiment --status-file`"""

    def __init__(
        self,
        path: Path,
        name: str,
        scenario: str,
        runs: int,
        total: int | None = None,
        kind: str = "experiment",
    ) -> None:
        self.path = path
        self.status = JobStatus(
            name=name,
            scenario=scenario,
            runs=runs,
            total=2 * runs if total is None else total,
            directory=str(path.parent),
            kind=kind,
        )
        self.status.state = "running"
        self._flush()

    def _flush(self) -> None:
        write_status(self.path, self.status)

    def progress(self, phase: str, done_before: int, done_in_phase: int) -> None:
        self.status.phase = phase
        self.status.done = done_before + done_in_phase
        self._flush()

    def finish(self) -> None:
        self.status.state, self.status.done = "done", self.status.total
        self.status.finished = time.time()
        self._flush()

    def fail(self, message: str) -> None:
        self.status.state, self.status.message = "failed", message
        self.status.finished = time.time()
        self._flush()


def pid_alive(pid: int) -> bool:
    """process ยังทำงานอยู่ (zombie นับว่าตายแล้ว) ใช้ /proc จึงเป็น Linux เท่านั้น"""
    try:
        os.kill(pid, 0)
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError, ValueError:
        return False
    return stat.rsplit(")", 1)[-1].split()[0] != "Z"


def read_status(directory: Path) -> JobStatus | None:
    """สถานะของงานในโฟลเดอร์ (None ถ้าไม่ใช่โฟลเดอร์ของงาน) งานที่ process ตายแล้วแต่ยังเป็น starting/running
    ถูกบันทึกเป็น failed"""
    path = directory / JOB_FILE
    if not path.is_file():
        return None
    try:
        status = JobStatus.from_json(path.read_text())
    except ValueError, TypeError:
        return None
    if status.state in ACTIVE and not _process_running(directory):
        status.state, status.finished = "failed", status.finished or time.time()
        status.message = (
            status.message or "The job process ended without reporting a result (see job.log)"
        )
        write_status(path, status)
    return status


def _process_running(directory: Path) -> bool:
    try:
        pid = int((directory / PID_FILE).read_text())
    except OSError, ValueError:
        return time.time() - (directory / JOB_FILE).stat().st_mtime < 30  # เพิ่งสร้าง รอ pid
    return pid_alive(pid)


def list_jobs(root: Path) -> list[tuple[Path, JobStatus]]:
    """งานทั้งหมดใต้ `root` เรียงจากใหม่ไปเก่า"""
    if not root.is_dir():
        return []
    found = [(p, s) for p in root.iterdir() if (s := read_status(p)) is not None]
    return sorted(found, key=lambda item: item[1].started, reverse=True)


def active_job(root: Path) -> tuple[Path, JobStatus] | None:
    for path, status in list_jobs(root):
        if status.state in ACTIVE:
            return path, status
    return None


def unique_directory(root: Path, name: str) -> Path:
    """`root/name` หรือ `root/name-2`, `-3`, … ตัวแรกที่ยังไม่มี (ไม่เขียนทับผลเดิม)"""
    candidate, n = root / name, 2
    while candidate.exists():
        candidate = root / f"{name}-{n}"
        n += 1
    return candidate


def _launch(directory: Path, command: list[str]) -> None:
    """รัน `abm <command>` เป็น process ใหม่ใน session ของตัวเอง แล้วบันทึก pid"""
    full = [sys.executable, "-c", "from abm.cli import app; app()", *command]
    with (directory / LOG_FILE).open("wb") as log:
        process = subprocess.Popen(  # noqa: S603
            full, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    (directory / PID_FILE).write_text(str(process.pid))
    threading.Thread(target=process.wait, daemon=True).start()  # เก็บ zombie เมื่อ process จบ


def _prepare(root: Path, name: str, status: JobStatus) -> Path:
    if active_job(root) is not None:
        msg = "Another job is running (wait for it to finish or cancel it first)"
        raise JobBusyError(msg)
    directory = unique_directory(root, name)
    directory.mkdir(parents=True)
    status.directory = str(directory)
    write_status(directory / JOB_FILE, status)
    return directory


def start_job(
    scenario: Path,
    root: Path,
    runs: int,
    jobs: int = -1,
    seed_start: int = 1,
    multiplier: tuple[str, str] | None = None,
    extra_metrics: Sequence[str] = (),
) -> Path:
    """เริ่ม `abm experiment <scenario>` เบื้องหลัง คืนโฟลเดอร์ผล

    Raises:
        JobBusyError: มีงานอื่นรันอยู่
    """
    status = JobStatus(name=scenario.stem, scenario=str(scenario), runs=runs, total=2 * runs)
    directory = _prepare(root, scenario.stem, status)
    command = [
        "experiment",
        str(scenario),
        "--runs",
        str(runs),
        "--jobs",
        str(jobs),
        "--seed-start",
        str(seed_start),
        "-o",
        str(directory),
        "--status-file",
        str(directory / JOB_FILE),
    ]
    if multiplier is not None:
        command += ["--multiplier-y", multiplier[0], "--multiplier-x", multiplier[1]]
    for metric in extra_metrics:
        command += ["--metric", metric]
    _launch(directory, command)
    return directory


def start_robustness(
    scenario: Path,
    root: Path,
    spec_text: str,
    n_variants: int,
    jobs: int = -1,
) -> Path:
    """เริ่ม `abm robustness` ของ scenario เดียวเบื้องหลัง (`spec_text` สร้างด้วย
    `robustness.scenario_spec_text`) ความคืบหน้านับเป็นจำนวน variant ที่เสร็จ

    Raises:
        JobBusyError: มีงานอื่นรันอยู่
    """
    status = JobStatus(
        name=f"{scenario.stem}-robustness",
        scenario=str(scenario),
        runs=n_variants,
        total=n_variants,
        kind="robustness",
    )
    directory = _prepare(root, f"{scenario.stem}-robustness", status)
    spec = directory / "spec.toml"
    spec.write_text(spec_text)
    _launch(
        directory,
        [
            "robustness",
            str(spec),
            "--jobs",
            str(jobs),
            "-o",
            str(directory),
            "--status-file",
            str(directory / JOB_FILE),
        ],
    )
    return directory


def cancel_job(directory: Path) -> bool:
    """ปิดทั้ง process group ของงาน (CLI และ joblib worker) แล้วบันทึกเป็น cancelled คืน True ถ้ายกเลิกได้"""
    status = read_status(directory)
    if status is None or status.state not in ACTIVE:
        return False
    with contextlib.suppress(OSError, ValueError):
        os.killpg(int((directory / PID_FILE).read_text()), signal.SIGTERM)
    deadline = time.time() + 5
    while time.time() < deadline and _process_running(directory):
        time.sleep(0.1)
    if _process_running(directory):
        with contextlib.suppress(OSError, ValueError):
            os.killpg(int((directory / PID_FILE).read_text()), signal.SIGKILL)
    status.state, status.finished, status.message = (
        "cancelled",
        time.time(),
        "Cancelled by the user",
    )
    write_status(directory / JOB_FILE, status)
    return True


def log_tail(directory: Path, lines: int = 20) -> str:
    path = directory / LOG_FILE
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def estimate_seconds(root: Path, runs: int, periods: int) -> float | None:
    """เวลาโดยประมาณของ `runs` seed (baseline + scenario) จากผลเดิมใน `root`: มัธยฐานของเวลาต่อ run
    (ขนานเต็ม core) ปรับตามความยาว run คืน None ถ้ายังไม่มีผลที่บันทึกเวลาไว้"""
    from abm.experiments.results import META_FILE, ExperimentMeta

    per_run = []
    for path in root.glob(f"*/{META_FILE}") if root.is_dir() else []:
        try:
            meta = ExperimentMeta.from_json(path.read_text())
        except ValueError, TypeError, KeyError:
            continue
        if meta.wall_seconds and meta.seeds and meta.n_periods:
            per_run.append(meta.wall_seconds / (2 * len(meta.seeds)) / meta.n_periods)
    if not per_run:
        return None
    return float(sorted(per_run)[len(per_run) // 2]) * 2 * runs * periods
