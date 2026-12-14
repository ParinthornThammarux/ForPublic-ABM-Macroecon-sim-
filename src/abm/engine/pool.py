"""กลุ่ม worker Julia ค้างอยู่สำหรับรันหลาย run พร้อมกัน (Plan.md §1.5 M5)

แต่ละ worker คือ process `julia` ที่ thread เดียว (`bin/worker.jl`) อ่านคำสั่ง JSON ทางท่อและรัน run
ทีละงาน JIT และ cache ของ process อยู่ต่อข้าม run จึงจ่ายค่า start ครั้งเดียวต่อ worker ไม่ใช่ต่อ run

**ทำไมเป็น process ไม่ใช่ thread ต่อ seed:** วัดแล้ว (12 seed × 600 ไตรมาส, เครื่อง 12 logical core)
thread ใน process เดียวได้ 2.8× ที่ 12 thread (GC และ memory bandwidth ชนกัน) ส่วน 12 process ได้ 4.4×
ซึ่งใกล้เพดานของเครื่อง (joblib ของ Python ได้ 4.8×) และไม่ต้องรับประกันว่าโค้ดทุกส่วนของ engine ปลอดภัย
ต่อ thread ผลของแต่ละ seed ไม่ขึ้นกับจำนวน worker (ตรวจแล้ว: digest เท่ากันที่ 1/4/12 thread)

Python ส่งแค่ config กับ seed (job bundle เล็กๆ: `write_job`) Julia สร้าง state เริ่มต้นเอง
(`init/simple.jl`)
"""

import atexit
import contextlib
import itertools
import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from abm.config import ModelConfig
from abm.engine.export import write_job
from abm.engine.run import (
    EngineError,
    EngineRun,
    engine_project,
    ensure_warmup,
    find_julia,
    read_run,
)

REPLY_PREFIX = "ABM-REPLY "


@dataclass(frozen=True)
class JobError:
    """run ที่ไม่สำเร็จ: `kind` = init (เศรษฐกิจเริ่มต้นไม่ได้: `ValueError`),
    unsupported (ชื่อกฎที่ Julia ไม่รู้จัก), sfc (invariant พัง), error (อื่นๆ ใน Julia),
    worker (process ตาย)"""

    kind: str
    message: str


@dataclass(frozen=True)
class JobOutcome:
    """ผลของ 1 run: `run` หรือ `error` อย่างใดอย่างหนึ่ง"""

    run: EngineRun | None = None
    error: JobError | None = None

    def unwrap(self) -> EngineRun:
        """คืน run หรือ raise (init → `ValueError`, ที่เหลือ → `EngineError`)"""
        if self.run is not None:
            return self.run
        assert self.error is not None
        if self.error.kind == "init":
            raise ValueError(self.error.message)
        raise EngineError(self.error.message, self.error.kind)


class _Worker:
    """process Julia หนึ่งตัวกับท่อสื่อสาร (ใช้ได้ทีละงาน: ผู้เรียกถือ worker เดียวต่อ thread)"""

    def __init__(self, julia: str, project: Path, log: Path) -> None:
        self._log = log.open("w")
        self.process = subprocess.Popen(  # noqa: S603
            [
                julia,
                f"--project={project}",
                "--startup-file=no",
                "-t1",
                str(project / "bin/worker.jl"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            bufsize=1,
            encoding="utf-8",
        )
        self.log_path = log
        reply = self._read_reply()
        if reply.get("status") != "ready":
            msg = f"worker Julia เริ่มไม่ได้: {reply}"
            raise EngineError(msg)

    def _read_reply(self) -> dict[str, object]:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith(REPLY_PREFIX):
                return json.loads(line[len(REPLY_PREFIX) :])
        msg = f"worker Julia หยุดกลางทาง (exit code {self.process.poll()}):\n{self.stderr_tail()}"
        raise EngineError(msg, "worker")

    def stderr_tail(self, lines: int = 20) -> str:
        self._log.flush()
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-lines:])

    def request(self, job: Path, result: Path | None = None) -> dict[str, object]:
        """ส่งงาน: มี `result` = รันทั้ง run, ไม่มี = ตรวจว่าเศรษฐกิจเริ่มต้นได้ (คำสั่ง init)"""
        assert self.process.stdin is not None
        command = (
            {"cmd": "init", "job": str(job)}
            if result is None
            else {"cmd": "run", "job": str(job), "result": str(result)}
        )
        message = json.dumps(command)
        try:
            self.process.stdin.write(message + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as error:
            msg = f"worker Julia ตายแล้ว:\n{self.stderr_tail()}"
            raise EngineError(msg, "worker") from error
        return self._read_reply()

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def close(self) -> None:
        """ขอให้ worker จบเอง (quit) ถ้าไม่จบใน 10 วินาทีฆ่า แล้วปิดท่อและ log ทุกอัน"""
        if self.alive and self.process.stdin is not None:
            try:
                self.process.stdin.write('{"cmd": "quit"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except BrokenPipeError, subprocess.TimeoutExpired:
                self.process.kill()
        if self.alive:
            self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                with contextlib.suppress(BrokenPipeError):  # ท่อที่ปลายทางตายแล้ว: ไม่มีข้อมูลต้องเก็บ
                    pipe.close()
        self._log.close()


class JuliaPool:
    """worker Julia ค้างอยู่ `n_workers` ตัว (เริ่มตอนใช้ครั้งแรก เพิ่มตามจำนวนงานได้ ไม่เกิน `n_workers`)"""

    def __init__(self, n_workers: int) -> None:
        if n_workers < 1:
            msg = "n_workers ต้องอย่างน้อย 1"
            raise ValueError(msg)
        self.n_workers = n_workers
        self._workers: list[_Worker] = []
        self._directory: Path | None = None
        self._serial = itertools.count()

    def _ensure_workers(self, count: int) -> list[_Worker]:
        """worker ที่ใช้ได้ `count` ตัว (ตัวที่ตายถูกเริ่มใหม่) ตัวแรกเริ่มก่อนเพื่อให้ precompile เสร็จครั้งเดียว
        (ตัวอื่นรอ lock ของ Julia อยู่ดี แต่ไม่ต้องโหลดซ้ำ)"""
        julia, project = find_julia(), engine_project()
        if self._directory is None:
            ensure_warmup(project)
            self._directory = Path(tempfile.mkdtemp(prefix="abm-pool-"))
        directory = self._directory
        for dead in [w for w in self._workers if not w.alive]:
            dead.close()  # ปิดท่อของ process ที่ตายไปแล้ว
        self._workers = [w for w in self._workers if w.alive]
        needed = min(count, self.n_workers)

        def spawn(_: object = None) -> _Worker:
            return _Worker(julia, project, directory / f"worker-{next(self._serial)}.log")

        if not self._workers and needed > 0:
            self._workers.append(spawn())
        missing = needed - len(self._workers)
        if missing > 0:
            with ThreadPoolExecutor(max_workers=missing) as executor:
                futures = [executor.submit(spawn) for _ in range(missing)]
            started = [f.result() for f in futures if f.exception() is None]
            self._workers.extend(started)
            failed = [f.exception() for f in futures if f.exception() is not None]
            if failed:
                self.close()
                raise failed[0]  # type: ignore[misc]
        return self._workers[:needed]

    def run[T](
        self,
        jobs: Sequence[tuple[ModelConfig, int]],
        progress: Callable[[int], object] | None = None,
        finalize: Callable[[int, JobOutcome], T] | None = None,
        dump_state: bool = False,
    ) -> list[T] | list[JobOutcome]:
        """รันทุกงาน (config, seed) ขนานกันบน worker ผลเรียงตามลำดับของ `jobs` ไม่ขึ้นกับจำนวน worker

        งานที่พังไม่หยุดงานอื่น (คืน `JobOutcome.error`) ยกเว้นเริ่ม worker ไม่ได้ซึ่ง raise `EngineError`
        `progress(n)` ถูกเรียกเมื่อมีงานเสร็จ n งาน (นับตามลำดับที่เสร็จ)

        `finalize(index, outcome)` (ถ้ามี) ถูกเรียกทันทีที่งานเสร็จใน thread ของ worker นั้น และผลของมันคือสิ่งที่
        เก็บแทน outcome: ใช้สรุปเป็นค่าเล็กๆ ระหว่างที่ worker อื่นยังรันอยู่
        (ไม่ต้องถือ macro ของทุก run ไว้ในหน่วยความจำ)
        exception ใน `finalize` หยุดงานที่ยังไม่เริ่ม แล้ว raise ตัวแรกหลังทุก thread จบ"""
        if not jobs:
            return []
        workers = self._ensure_workers(len(jobs))
        assert self._directory is not None
        results: list[object] = [None] * len(jobs)
        cursor, done = iter(range(len(jobs))), 0
        failures: list[BaseException] = []
        lock = threading.Lock()

        def drive(worker: _Worker) -> None:
            nonlocal done
            while True:
                with lock:
                    index = next(cursor, None) if not failures else None
                if index is None:
                    return
                try:
                    outcome = self._run_one(worker, jobs[index], index, dump_state)
                    results[index] = outcome if finalize is None else finalize(index, outcome)
                except BaseException as error:  # noqa: BLE001
                    with lock:
                        failures.append(error)
                    return
                with lock:
                    done += 1
                    if progress is not None:
                        progress(done)
                if outcome.error is not None and outcome.error.kind == "worker":
                    return  # worker ตายแล้ว: ไม่ป้อนงานต่อ (งานที่เหลือตกเป็นของ worker อื่น)

        threads = [threading.Thread(target=drive, args=(w,)) for w in workers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            raise failures[0]
        if len(results) != len(jobs) or any(r is None for r in results):
            msg = "worker Julia ตายทุกตัวก่อนรันงานครบ (ดู log ใน stderr ของ worker)"
            raise EngineError(msg, "worker")
        return results  # type: ignore[return-value]

    def _run_one(
        self, worker: _Worker, job: tuple[ModelConfig, int], index: int, dump_state: bool = False
    ) -> JobOutcome:
        config, seed = job
        assert self._directory is not None
        state = self._directory / f"{os.getpid()}-{id(worker)}-{index}.job"
        result = state.with_suffix(".result")
        try:
            write_job(state, config, seed, dump_state)  # config + seed เท่านั้น (Julia สร้าง state เอง)
            started = perf_counter()
            try:
                reply = worker.request(state, result)
            except EngineError as error:
                return JobOutcome(error=JobError("worker", str(error)))
            if reply.get("status") != "ok":
                return JobOutcome(
                    error=JobError(str(reply.get("kind", "error")), str(reply.get("message")))
                )
            return JobOutcome(run=read_run(result, config, seed, perf_counter() - started))
        finally:
            state.unlink(missing_ok=True)
            result.unlink(missing_ok=True)

    def check_initial(self, config: ModelConfig, seed: int) -> None:
        """เศรษฐกิจเริ่มต้นของ (config, seed) ได้หรือไม่ (ไม่รัน) ไม่ได้ → `ValueError` ข้อความจาก Julia"""
        worker = self._ensure_workers(1)[0]
        assert self._directory is not None
        job = self._directory / f"{os.getpid()}-init-{next(self._serial)}.job"
        try:
            write_job(job, config, seed)
            reply = worker.request(job)
        finally:
            job.unlink(missing_ok=True)
        if reply.get("status") == "ok":
            return
        kind, message = str(reply.get("kind", "error")), str(reply.get("message"))
        if kind == "init":
            raise ValueError(message)
        raise EngineError(message, kind)

    def close(self) -> None:
        for worker in self._workers:
            worker.close()
        self._workers = []
        if self._directory is not None:
            shutil.rmtree(self._directory, ignore_errors=True)
            self._directory = None


_pools: dict[int, JuliaPool] = {}


def resolve_workers(n_jobs: int) -> int:
    """จำนวน worker จาก `n_jobs` แบบ joblib: −1 = ทุก core, บวก = ตามนั้น"""
    if n_jobs == 0:
        msg = "n_jobs = 0 ใช้ไม่ได้"
        raise ValueError(msg)
    cores = os.cpu_count() or 1
    return cores if n_jobs < 0 else n_jobs


def get_pool(n_jobs: int = -1) -> JuliaPool:
    """pool ที่แชร์ตามจำนวน worker (worker ค้างอยู่ข้ามการเรียก: run_ensemble หลายครั้งไม่จ่าย start ซ้ำ)
    ปิดเองเมื่อ Python จบ"""
    workers = resolve_workers(n_jobs)
    if workers not in _pools:
        _pools[workers] = JuliaPool(workers)
    return _pools[workers]


def close_pools() -> None:
    for pool in _pools.values():
        pool.close()
    _pools.clear()


atexit.register(close_pools)
