"""Persistent multi-worker rendering & non-blocking trial-block prefetch for EXO-GEN.

Uses macOS/Linux-safe `spawn` worker processes so each worker owns an isolated Blender
(`bpy`) + Metal/CUDA GPU context with pre-warmed shaders and cached 3D texture bases:
  - `pool.prefetch_block(...)` renders the next block of stimuli asynchronously in the
    background (`Future[list[str]]`) while the current block is running (0 ms wait).
  - `pool.render_batch(...)` renders batches across `n_workers` warm processes in parallel
    for high-throughput stimulus blocks or million-image dataset generation.
"""
from __future__ import annotations

import atexit
from concurrent.futures import Future
from dataclasses import asdict
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
from typing import Sequence
import numpy as np

from .expressions import N_EXPRESSIONS, normalize_expr
from .latent import indices_to_cats, normalize_cats, sample_genome
from .render import RenderSettings


def _normalize_genome_list(genomes) -> list[tuple[np.ndarray, dict[str, str]]]:
    """Accept `[(v, cats), ...]`, `(vecs_2d, cat_idx_or_list)`, or `(N, 120)` ndarray."""
    if isinstance(genomes, tuple) and len(genomes) == 2 and isinstance(genomes[0], np.ndarray) and genomes[0].ndim == 2:
        vecs, cats_part = genomes
        out = []
        for i in range(len(vecs)):
            v = np.asarray(vecs[i], dtype=np.float32)
            c_raw = cats_part[i]
            cats = indices_to_cats(c_raw) if isinstance(c_raw, np.ndarray) else normalize_cats(c_raw, v)
            out.append((v, cats))
        return out

    if isinstance(genomes, np.ndarray):
        if genomes.ndim == 1:
            genomes = genomes[None, :]
        return [(np.asarray(v, dtype=np.float32), normalize_cats(None, v)) for v in genomes]

    out = []
    for item in genomes:
        if isinstance(item, tuple) and len(item) == 2:
            v, c_raw = item
            v = np.asarray(v, dtype=np.float32)
            cats = indices_to_cats(c_raw) if isinstance(c_raw, np.ndarray) else normalize_cats(c_raw, v)
            out.append((v, cats))
        else:
            v = np.asarray(item, dtype=np.float32)
            out.append((v, normalize_cats(None, v)))
    return out


def _worker_main(task_q, result_q, settings_dict: dict, cpu_threads: int, warmup: bool):
    """Isolated spawned worker loop owning one warm `AlienRenderer`."""
    if cpu_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    try:
        from .render import AlienRenderer, RenderSettings

        s_dict = dict(settings_dict)
        if cpu_threads > 0 and not s_dict.get("threads"):
            s_dict["threads"] = cpu_threads
        settings = RenderSettings(**s_dict)
        renderer = AlienRenderer(settings)

        if warmup:
            v0, c0 = sample_genome("worker-warmup", species="spire")
            ext = ".jpg" if settings.file_format.upper() in ("JPG", "JPEG") else ".png"
            fd, tmp_path = tempfile.mkstemp(prefix="exogen_warm_", suffix=ext)
            os.close(fd)
            try:
                renderer.render(v0, tmp_path, cats=c0)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        result_q.put(("ready", os.getpid(), None))
    except Exception as exc:
        result_q.put(("init_error", os.getpid(), repr(exc)))
        return

    while True:
        task = task_q.get()
        if task is None:
            break
        batch_id, chunk = task
        done = []
        err = None
        try:
            for idx, v, cats, out_path, yaw_deg, pitch_deg, roll_deg, expr_vec, light_p, bg_rgb in chunk:
                renderer.render(
                    v,
                    out_path,
                    yaw_deg=yaw_deg,
                    pitch_deg=pitch_deg,
                    roll_deg=roll_deg,
                    cats=cats,
                    expr=expr_vec,
                    lighting=light_p,
                    background=bg_rgb,
                )
                done.append((idx, out_path))
        except Exception as exc:
            err = repr(exc)
        result_q.put(("chunk_done", batch_id, done, err))


class AlienRenderPool:
    """Pool of persistent warm `bpy` render workers with synchronous batch & async prefetch APIs."""

    def __init__(
        self,
        n_workers: int = 2,
        settings: RenderSettings | None = None,
        warmup: bool = True,
        startup_timeout: float = 120.0,
    ):
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        self.n_workers = int(n_workers)
        self.settings = settings or RenderSettings(
            engine="EEVEE",
            size=512,
            samples=12,
            texture_size=512,
            texture_backend="auto",
            mesh_lod="fast",
        )
        self._ctx = mp.get_context("spawn")
        self._task_q = self._ctx.Queue()
        self._result_q = self._ctx.Queue()
        self._closed = False
        self._lock = threading.Lock()
        self._next_batch_id = 0
        self._pending: dict[int, dict] = {}

        ncpu = os.cpu_count() or 8
        worker_threads = max(2, ncpu // self.n_workers) if self.n_workers > 1 else 0
        s_dict = asdict(self.settings)

        # Ensure spawned child interpreters can import `exogen` even when run without editable install,
        # and guard against REPL / `<stdin>` `__main__.__file__` breaking `multiprocessing.spawn`.
        pkg_root = str(Path(__file__).resolve().parent.parent)
        cur_pp = os.environ.get("PYTHONPATH", "")
        if pkg_root not in cur_pp.split(os.pathsep):
            os.environ["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{cur_pp}" if cur_pp else pkg_root

        main_mod = sys.modules.get("__main__")
        saved_main_file = getattr(main_mod, "__file__", None)
        restore_main = False
        if saved_main_file is not None and not os.path.isfile(saved_main_file):
            try:
                delattr(main_mod, "__file__")
                restore_main = True
            except Exception:
                pass

        # If `bpy` was already imported in the parent process, it injects internal
        # `.../bpy/<ver>/scripts/modules` entries into `sys.path` that shadow the C-extension
        # bootstrapper when `multiprocessing.spawn` copies `sys.path` to child processes.
        saved_sys_path = list(sys.path)
        sys.path[:] = [
            sp for sp in saved_sys_path
            if not ("/bpy/" in sp.replace("\\", "/") and "/scripts/" in sp.replace("\\", "/"))
        ]

        self._procs = []
        try:
            for _ in range(self.n_workers):
                p = self._ctx.Process(
                    target=_worker_main,
                    args=(self._task_q, self._result_q, s_dict, worker_threads, warmup),
                    daemon=True,
                )
                p.start()
                self._procs.append(p)
        finally:
            sys.path[:] = saved_sys_path
            if restore_main and main_mod is not None:
                setattr(main_mod, "__file__", saved_main_file)

        # Wait for all workers to finish scene + shader warmup so first block has zero cold-start lag
        ready_count = 0
        deadline_t = time.monotonic() + startup_timeout
        while ready_count < self.n_workers:
            dead = [p for p in self._procs if not p.is_alive() and p.exitcode not in (0, None)]
            if dead and self._result_q.empty():
                self.close()
                raise RuntimeError(f"AlienRenderPool worker exited unexpectedly (code={dead[0].exitcode})")
            rem = deadline_t - time.monotonic()
            if rem <= 0:
                self.close()
                raise TimeoutError(f"Timed out waiting for {self.n_workers} AlienRenderPool workers")
            try:
                msg = self._result_q.get(timeout=min(0.4, rem))
            except queue.Empty:
                continue
            kind = msg[0]
            if kind == "ready":
                ready_count += 1
            elif kind == "init_error":
                self.close()
                raise RuntimeError(f"AlienRenderPool worker {msg[1]} failed during init: {msg[2]}")

        self._collector = threading.Thread(target=self._collector_loop, daemon=True)
        self._collector.start()
        atexit.register(self.close)

    def _collector_loop(self):
        while not self._closed:
            try:
                msg = self._result_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if msg is None:
                break
            if msg[0] != "chunk_done":
                continue
            _, batch_id, done_items, err = msg
            with self._lock:
                state = self._pending.get(batch_id)
                if state is None:
                    continue
                if err is not None:
                    self._pending.pop(batch_id, None)
                    if not state["future"].done():
                        state["future"].set_exception(RuntimeError(f"Render worker error: {err}"))
                    continue
                for idx, path in done_items:
                    state["paths"][idx] = path
                    state["remaining"] -= 1
                if state["remaining"] <= 0:
                    self._pending.pop(batch_id, None)
                    if not state["future"].done():
                        state["future"].set_result(state["paths"])

    def _resolve_paths(self, n: int, out: str | Path | Sequence[str | Path], prefix: str) -> list[str]:
        if isinstance(out, (str, Path)):
            out_dir = Path(out)
            out_dir.mkdir(parents=True, exist_ok=True)
            ext = ".jpg" if self.settings.file_format.upper() in ("JPG", "JPEG") else ".png"
            return [str(out_dir / f"{prefix}_{i:04d}{ext}") for i in range(n)]
        paths = [str(p) for p in out]
        if len(paths) != n:
            raise ValueError(f"Expected {n} output paths, got {len(paths)}")
        for p in paths:
            parent = os.path.dirname(p)
            if parent:
                os.makedirs(parent, exist_ok=True)
        return paths

    def _resolve_expressions(self, n: int, expressions, intensity: float) -> list[np.ndarray | None]:
        if expressions is None:
            return [None] * n
        if isinstance(expressions, (str, dict)):
            e = normalize_expr(expressions, intensity=intensity)
            return [e] * n
        if isinstance(expressions, np.ndarray):
            if expressions.ndim == 1 and expressions.size == N_EXPRESSIONS:
                e = normalize_expr(expressions, intensity=intensity)
                return [e] * n
            if expressions.ndim == 2 and expressions.shape == (n, N_EXPRESSIONS):
                return [normalize_expr(expressions[i], intensity=intensity) for i in range(n)]
        seq = list(expressions)
        if len(seq) != n:
            raise ValueError(f"Expected {n} expression entries, got {len(seq)}")
        return [None if item is None else normalize_expr(item, intensity=intensity) for item in seq]

    def prefetch_block(
        self,
        genomes,
        out: str | Path | Sequence[str | Path],
        yaw_deg: float | Sequence[float] | None = None,
        pitch_deg: float | Sequence[float] | None = None,
        roll_deg: float | Sequence[float] | None = None,
        expressions=None,
        intensity: float = 1.0,
        lightings: str | Sequence[str | None] | None = None,
        backgrounds: tuple[float, float, float] | Sequence[tuple[float, float, float] | None] | np.ndarray | None = None,
        prefix: str = "stim",
        chunk_size: int | None = None,
    ) -> Future[list[str]]:
        """Enqueue a block of genomes for background rendering and immediately return a `Future[list[str]]`."""
        if self._closed:
            raise RuntimeError("AlienRenderPool is closed")
        norm = _normalize_genome_list(genomes)
        n = len(norm)
        fut: Future[list[str]] = Future()
        if n == 0:
            fut.set_result([])
            return fut

        paths = self._resolve_paths(n, out, prefix)
        yaws = [yaw_deg] * n if (yaw_deg is None or isinstance(yaw_deg, (int, float))) else list(yaw_deg)
        pitches = [pitch_deg] * n if (pitch_deg is None or isinstance(pitch_deg, (int, float))) else list(pitch_deg)
        rolls = [0.0 if roll_deg is None else float(roll_deg)] * n if (roll_deg is None or isinstance(roll_deg, (int, float))) else [float(r) for r in roll_deg]
        exprs = self._resolve_expressions(n, expressions, intensity)
        lights = [lightings] * n if (lightings is None or isinstance(lightings, str)) else list(lightings)
        if backgrounds is None:
            bgs = [None] * n
        elif isinstance(backgrounds, tuple) and len(backgrounds) == 3 and isinstance(backgrounds[0], (int, float)):
            bgs = [backgrounds] * n
        elif isinstance(backgrounds, np.ndarray) and backgrounds.ndim == 2 and backgrounds.shape == (n, 3):
            bgs = [(float(backgrounds[i, 0]), float(backgrounds[i, 1]), float(backgrounds[i, 2])) for i in range(n)]
        else:
            bgs = [None if b is None else (float(b[0]), float(b[1]), float(b[2])) for b in backgrounds]

        if chunk_size is None:
            chunk_size = 1 if n <= self.n_workers * 8 else min(16, max(2, n // (self.n_workers * 4)))

        with self._lock:
            batch_id = self._next_batch_id
            self._next_batch_id += 1
            self._pending[batch_id] = dict(future=fut, paths=[""] * n, remaining=n)

        items = [
            (i, norm[i][0], norm[i][1], paths[i], yaws[i], pitches[i], rolls[i], exprs[i], lights[i], bgs[i])
            for i in range(n)
        ]
        for k in range(0, n, chunk_size):
            self._task_q.put((batch_id, items[k:k + chunk_size]))
        return fut

    def render_batch(
        self,
        genomes,
        out: str | Path | Sequence[str | Path],
        yaw_deg: float | Sequence[float] | None = None,
        pitch_deg: float | Sequence[float] | None = None,
        roll_deg: float | Sequence[float] | None = None,
        expressions=None,
        intensity: float = 1.0,
        lightings: str | Sequence[str | None] | None = None,
        backgrounds: tuple[float, float, float] | Sequence[tuple[float, float, float] | None] | np.ndarray | None = None,
        prefix: str = "stim",
        chunk_size: int | None = None,
    ) -> list[str]:
        """Render a batch of genomes in parallel across all workers and return output file paths."""
        return self.prefetch_block(
            genomes,
            out,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            expressions=expressions,
            intensity=intensity,
            lightings=lightings,
            backgrounds=backgrounds,
            prefix=prefix,
            chunk_size=chunk_size,
        ).result()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for _ in self._procs:
            try:
                self._task_q.put_nowait(None)
            except Exception:
                pass
        try:
            self._result_q.put_nowait(None)
        except Exception:
            pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        with self._lock:
            for state in self._pending.values():
                if not state["future"].done():
                    state["future"].cancel()
            self._pending.clear()

    def __enter__(self) -> AlienRenderPool:
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
