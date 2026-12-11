"""Portable, data-only experiment records. Each table and manifest is replaced atomically."""

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1
LIMIT = 512 * 1024 * 1024
ID = re.compile(r"[a-f0-9]{32}")
TABLE = re.compile(r"[a-z][a-z0-9_]{0,100}\.csv")
MODEL = re.compile(r"checkpoint_[a-z0-9_]+\.(joblib|zip)")
STATUSES = {"complete", "partial", "failed", "interrupted"}


def library():
    return Path(os.environ.get("COOLING_RL_LIBRARY", ROOT / "artifacts/saved_experiments"))


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode())


def record(identifier):
    if not ID.fullmatch(identifier):
        raise ValueError("Invalid experiment identifier")
    return library() / identifier


def meta(folder):
    data = json.loads((folder / "metadata.json").read_bytes())
    validate_metadata(data)
    if data["id"] != folder.name:
        raise ValueError("Invalid experiment identity or schema")
    return data


def validate_metadata(info):
    if not isinstance(info, dict) or info.get("schema") != SCHEMA:
        raise ValueError("Unsupported experiment schema")
    for field in ("id", "name", "created", "status", "notes"):
        if not isinstance(info.get(field), str):
            raise TypeError(f"Missing or invalid metadata field: {field}")
    if (
        not ID.fullmatch(info["id"])
        or info["status"] not in STATUSES
        or not isinstance(info.get("settings"), dict)
        or not isinstance(info.get("git"), dict)
        or not isinstance(info.get("favourite"), bool)
    ):
        raise ValueError("Invalid experiment metadata")
    datetime.fromisoformat(info["created"])


def update(folder, **fields):
    write_json(folder / "metadata.json", meta(folder) | fields)


@contextmanager
def track_failures(folder):
    try:
        yield
    except Exception as error:
        if folder is not None:
            update(folder, status="failed", error=str(error))
        raise


def source_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    try:
        return {
            "branch": git("branch", "--show-current"),
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.SubprocessError):
        return {}


def create(name, settings, *, identifier=None, historical=False):
    folder = record(identifier or uuid.uuid4().hex)
    folder.mkdir(parents=True)
    write_json(
        folder / "metadata.json",
        {
            "id": folder.name,
            "schema": SCHEMA,
            "name": name,
            "created": now(),
            "completed": None,
            "status": "interrupted",
            "settings": settings,
            "notes": "",
            "favourite": False,
            "git": {} if historical else source_version(),
            "application": "cooling-rl/1",
            "historical": historical,
        },
    )
    return folder


def table(folder, key, frame=None):
    path = folder / (key + ".csv")
    if not TABLE.fullmatch(path.name) or key != path.stem:
        raise ValueError("Invalid table name")
    if frame is not None:
        atomic(path, frame.to_csv(index=False).encode())
    elif path.exists() and path.stat().st_size > 2:
        return pd.read_csv(path, float_precision="round_trip", low_memory=False)
    return pd.DataFrame()


def fingerprint(data):
    return hashlib.sha256(pd.util.hash_pandas_object(data, index=True).values.tobytes()).hexdigest()


def save_context(folder, ctx, suffix=""):
    import numpy as np

    from .data import STATE_COLUMNS
    from .experiments import action_sensitivity, diagnostics_frame

    surfaces = []
    for configuration, observed in ctx.training_data.groupby("configuration"):
        supply = observed["Cooling Supply Average"]
        settings = np.linspace(
            max(ctx.supply_bounds[0], supply.min()), min(ctx.supply_bounds[1], supply.max()), 21
        )
        grid = pd.MultiIndex.from_product(
            [np.arange(15, 35.5, 0.5), settings, sorted(ctx.training_data.load_fraction.unique())],
            names=["Outlet Avg Temp", "Cooling Supply Average", "load_fraction"],
        ).to_frame(index=False)
        grid["configuration"] = configuration
        for column in set(STATE_COLUMNS) - set(grid):
            grid[column] = observed[column].mean()
        grid["PUE"] = ctx.model.predict(grid)["PUE"].to_numpy()
        surfaces.append(
            grid[
                [
                    "configuration",
                    "load_fraction",
                    "Outlet Avg Temp",
                    "Cooling Supply Average",
                    "PUE",
                ]
            ]
        )
    for key, frame in {
        "surface": pd.concat(surfaces, ignore_index=True),
        "errors": diagnostics_frame(ctx.diagnostics),
        "by_scenario": ctx.diagnostics.held_out_by_scenario,
        "predictions": ctx.diagnostics.evaluation_predictions,
        "importance": ctx.diagnostics.feature_importances,
        "sensitivity": action_sensitivity(ctx),
    }.items():
        table(folder, key + suffix, frame)


def save_controller(folder, run, fold, seed):
    slug = re.sub("[^a-z0-9]", "_", f"{fold}_{seed}_{run.controller}".lower())
    for key, frame in {
        "episodes": run.scenario_metrics,
        "replay": run.trajectories,
        "learning": run.learning_curve,
        "probe": getattr(getattr(run, "agent", None), "probe_history", None),
        "exposure": run.exposure,
    }.items():
        if frame is not None and not frame.empty:
            table(
                folder,
                key + "__" + slug,
                frame.assign(experiment=fold, seed=seed, controller=run.controller),
            )
    table(
        folder,
        "timings__" + slug,
        pd.DataFrame(
            [
                {
                    "experiment": fold,
                    "seed": seed,
                    "controller": run.controller,
                    "seconds": run.training_seconds,
                    **{
                        key: value
                        for key in (
                            "alpha",
                            "gamma",
                            "min_visits",
                            "tie_margin",
                            "learning_rate",
                            "buffer_size",
                            "learning_starts",
                            "batch_size",
                            "target_update_interval",
                            "n_steps",
                        )
                        if isinstance(
                            (value := getattr(getattr(run, "agent", None), key, None)), (float, int)
                        )
                    },
                }
            ]
        ),
    )


def save_model(folder, label, model):
    """Keep optional trained objects separate from all display tables."""
    import joblib

    slug = re.sub("[^a-z0-9]", "_", label.lower())
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        if type(model).__module__.startswith("stable_baselines3."):
            path = Path(tmp) / ("checkpoint_" + slug + ".zip")
            model.save(path)
        else:
            path = Path(tmp) / ("checkpoint_" + slug + ".joblib")
            joblib.dump(model, path)
        path.replace(folder / path.name)


def load_trusted_checkpoint(identifier, filename, *, trusted=False, algorithm=None):
    """Research-only operation. Call only for files whose author and contents you trust."""
    if trusted is not True or not MODEL.fullmatch(filename):
        raise ValueError("Explicit trust and a valid checkpoint filename are required")
    path = record(identifier) / filename
    if path.suffix == ".joblib":
        import joblib

        return joblib.load(path)
    if algorithm not in {"DQN", "PPO"}:
        raise ValueError("Choose the recorded DQN or PPO algorithm")
    from stable_baselines3 import DQN, PPO

    return {"DQN": DQN, "PPO": PPO}[algorithm].load(path)


def finished_controller(folder, fold, seed, controller):
    from .experiments import ControllerResult

    slug = re.sub("[^a-z0-9]", "_", f"{fold}_{seed}_{controller}".lower())
    timing = table(folder, "timings__" + slug)
    if timing.empty:
        return None
    eps, replay, learning, exposure = [
        table(folder, key + "__" + slug) for key in ["episodes", "replay", "learning", "exposure"]
    ]
    return ControllerResult(
        controller,
        eps,
        replay,
        learning,
        float(timing.seconds.iloc[0]),
        int(replay.get("supply_clipped", pd.Series(dtype=int)).sum()),
        exposure=exposure,
    )


def combined(folder, key):
    if (folder / (key + ".csv")).exists():
        return table(folder, key)
    parts = [table(folder, p.stem) for p in sorted(folder.glob(key + "__*.csv"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def archive(folder, full=False):
    data = io.BytesIO()
    hashes = {}
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if (
                path.name == "metadata.json"
                or TABLE.fullmatch(path.name)
                or (full and MODEL.fullmatch(path.name))
            ):
                content = path.read_bytes()
                hashes[path.name] = hashlib.sha256(content).hexdigest()
                z.writestr(path.name, content)
        z.writestr("package.json", json.dumps({"schema": SCHEMA, "files": hashes, "full": full}))
    return data.getvalue()


def restore_package(content):
    root = library()
    root.mkdir(parents=True, exist_ok=True)
    if len(content) > LIMIT:
        raise ValueError("Archive exceeds the size limit")
    with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(io.BytesIO(content)) as z:
        infos = z.infolist()
        names = {i.filename for i in infos}
        if (
            len(names) != len(infos)
            or len(names) > 10000
            or sum(i.file_size for i in infos) > LIMIT
            or not {"metadata.json", "package.json"} <= names
        ):
            raise ValueError("Missing required files, duplicate names or package too large")
        manifest = json.loads(z.read("package.json"))
        if manifest["schema"] != SCHEMA or set(manifest["files"]) != names - {"package.json"}:
            raise ValueError("Incompatible or incomplete package manifest")
        for name, digest in manifest["files"].items():
            if not (
                name == "metadata.json"
                or TABLE.fullmatch(name)
                or (manifest.get("full") is True and MODEL.fullmatch(name))
            ):
                raise ValueError("Unsafe package filename")
            if Path(name).stem.upper() in {
                "CON",
                "PRN",
                "AUX",
                "NUL",
                *[f"COM{i}" for i in range(10)],
                *[f"LPT{i}" for i in range(10)],
            }:
                raise ValueError("Reserved device filename")
            body = z.read(name)
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError("File checksum mismatch")
            (Path(tmp) / name).write_bytes(body)
        info = json.loads((Path(tmp) / "metadata.json").read_bytes())
        validate_metadata(info)
        dest = record(info["id"])
        if info["status"] == "complete" and not any(TABLE.fullmatch(n) for n in names):
            raise ValueError("A completed experiment requires result tables")
        if dest.exists():
            raise ValueError("Experiment already exists")
        stage = Path(tmp) / dest.name
        stage.mkdir()
        for name in manifest["files"]:
            (Path(tmp) / name).rename(stage / name)
        stage.rename(dest)
    return dest


def import_validation(out, settings=None, name=None):
    files = [
        out / (key + ".csv")
        for key in ["allocation", "historical", "historical_rollout", "pulses", "supply_lags"]
    ]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    identifier = uuid.uuid5(uuid.NAMESPACE_URL, digest.hexdigest()).hex
    folder = record(identifier)
    if not folder.exists():
        info = pd.read_csv(files[1], usecols=["fold", "variant"])
        spec = {
            "folds": list(info.fold.unique()),
            "variant": "Multiple simulators",
            "variants": list(info.variant.unique()),
            "controllers": [],
            "seeds": [],
        }
        create(
            name or "Cooling action validation",
            spec | (settings or {}),
            identifier=identifier,
            historical=settings is None,
        )
        for path in files:
            atomic(folder / path.name, path.read_bytes())
        update(
            folder,
            status="complete",
            completed=datetime.fromtimestamp(files[-1].stat().st_mtime, timezone.utc).isoformat(),
        )
    return folder


def import_balanced(out, name=None):
    spec = json.loads((out / "manifest.json").read_bytes())
    identifier = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(spec, sort_keys=True)).hex
    folder = record(identifier)
    if not folder.exists():
        create(name or out.name, spec, identifier=identifier, historical=True)
        update(
            folder,
            created=datetime.fromtimestamp(
                (out / "manifest.json").stat().st_mtime, timezone.utc
            ).isoformat(),
        )
    for path in out.glob("*.csv"):
        if TABLE.fullmatch(path.name):
            atomic(folder / path.name, path.read_bytes())
    expected = {
        (fold, seed, controller)
        for fold in spec["folds"]
        for seed in spec["seeds"]
        for controller in spec["controllers"]
    }
    found = set()
    for fold, seed, controller in expected:
        path = out / f"{fold}-{seed}-{controller}.json"
        if path.is_file():
            run = json.loads(path.read_bytes())
            identity = run["identity"]
            if (identity["experiment"], identity["seed"], identity["controller"]) == (
                fold,
                seed,
                controller,
            ):
                found.add((fold, seed, controller))
    required = ["episodes", "allocation", "timings", "scenario_results", "benchmark"]
    complete = found == expected and all((out / (name + ".csv")).is_file() for name in required)
    update(
        folder,
        status="complete" if complete else "partial",
        completed=datetime.fromtimestamp(
            (out / "benchmark.csv").stat().st_mtime, timezone.utc
        ).isoformat()
        if complete
        else None,
        checkpoints=len(found),
        expected=len(expected),
    )
    return folder
