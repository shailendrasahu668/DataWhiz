from __future__ import annotations

import ast
import io
import json
import os
import traceback
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


# -------------------- Config --------------------

EXEC_TIMEOUT_SECONDS = int(os.getenv("EXEC_TIMEOUT_SECONDS", "30"))
ENABLE_AST_GUARD = os.getenv("ENABLE_AST_GUARD", "true").lower() == "true"
ENABLE_RESTRICTED_BUILTINS = os.getenv("ENABLE_RESTRICTED_BUILTINS", "true").lower() == "true"
MAX_TRACEBACK_CHARS = int(os.getenv("MAX_TRACEBACK_CHARS", "4000"))


# -------------------- Result Model --------------------

@dataclass
class LocalRunResult:
    ok: bool
    artifacts: Dict[str, Any]
    code: str
    error: Optional[str] = None
    error_type: Optional[str] = None
    traceback_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# -------------------- Helpers --------------------

def _trim_text(text: str, max_chars: int = MAX_TRACEBACK_CHARS) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _ensure_ext(filename: str, ext: str) -> str:
    name = (filename or "").strip()
    if not name:
        name = f"artifact{ext}"
    if not name.lower().endswith(ext.lower()):
        name = f"{name}{ext}"
    return name


def _safe_out_path(out_dir: Path, filename: str) -> Path:
    """
    Ensure writes stay inside OUT_DIR.
    """
    out_dir = Path(out_dir).resolve()
    candidate = (out_dir / filename).resolve()
    if candidate != out_dir and out_dir not in candidate.parents:
        raise ValueError("Attempted write outside OUT_DIR")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def _dedupe_artifact_append(items: list, item: dict) -> None:
    key = (item.get("name"), item.get("path"))
    for x in items:
        if (x.get("name"), x.get("path")) == key:
            return
    items.append(item)


def _json_safe(obj: Any) -> Any:
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        pass

    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()

    if isinstance(obj, pd.Series):
        return [_json_safe(x) for x in obj.tolist()]

    if isinstance(obj, pd.DataFrame):
        return {
            "columns": [str(c) for c in obj.columns],
            "rows_preview": obj.head(20).to_dict(orient="records"),
            "truncated": len(obj) > 20,
        }

    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            return str(obj)

    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]

    return str(obj)


def _make_safe_builtins() -> Dict[str, Any]:
    """
    Restricted builtins for exec sandbox (defense in depth only).
    IMPORTANT: include __import__ so normal 'import x' in generated code works.
    """
    safe = {
        # core types / funcs
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        # exceptions
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        # import support (needed)
        "__import__": __import__,
    }
    return safe


def _validate_code_basic(code: str) -> None:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Generated code is empty")
    # basic sanity: no markdown fences
    if "```" in code:
        raise ValueError("Generated code contains markdown fences; expected raw Python code only")


class _ASTSafetyVisitor(ast.NodeVisitor):
    """
    Simple AST guard. This is not a complete sandbox.
    It blocks obvious risky calls/imports. Tune as needed.
    """

    BLOCKED_IMPORT_ROOTS = {
        "os",
        "sys",
        "subprocess",
        "socket",
        "requests",
        "http",
        "urllib",
        "pathlib",   # runtime already provides OUT_DIR/DATA_PATH; avoid path tricks
        "shutil",
        "glob",
        "pickle",
        "importlib",
        "builtins",
    }

    BLOCKED_CALL_NAMES = {
        "exec",
        "eval",
        "compile",
        "open",      # generated code should not open arbitrary files directly
        "input",
        "help",
        "breakpoint",
        "__import__",
    }

    BLOCKED_ATTRS = {
        "system",
        "popen",
        "remove",
        "unlink",
        "rmdir",
        "replace",
        "chmod",
        "chown",
        "rmtree",
    }

    def visit_Import(self, node: ast.Import) -> Any:
        for alias in node.names:
            root = (alias.name or "").split(".")[0]
            if root in self.BLOCKED_IMPORT_ROOTS:
                raise ValueError(f"Blocked import: {root}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> Any:
        root = (node.module or "").split(".")[0]
        if root in self.BLOCKED_IMPORT_ROOTS:
            raise ValueError(f"Blocked import: {root}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> Any:
        # direct call name
        if isinstance(node.func, ast.Name) and node.func.id in self.BLOCKED_CALL_NAMES:
            raise ValueError(f"Blocked function call: {node.func.id}")

        # attribute calls e.g. os.system(...)
        if isinstance(node.func, ast.Attribute):
            if node.func.attr in self.BLOCKED_ATTRS:
                # include location info for easier debugging
                raise ValueError(f"Disallowed attribute access: {node.func.attr} (line {getattr(node, 'lineno', '?')})")

        self.generic_visit(node)


def _validate_ast(code: str) -> None:
    tree = ast.parse(code)
    _ASTSafetyVisitor().visit(tree)


@contextmanager
def _TimeoutGuard(seconds: int):
    """
    Placeholder timeout guard.
    For production isolation, execute in a separate process/container and enforce timeout there.
    """
    # Intentionally a no-op context manager for cross-platform simplicity.
    # You can replace with multiprocessing-based execution for hard timeout guarantees.
    yield


# -------------------- Main Executor --------------------

def run_generated_code(df: pd.DataFrame, code: str, run_dir: Path) -> LocalRunResult:
    """
    Execute generated code in a constrained namespace.

    Provided symbols:
      DATA_PATH (str), OUT_DIR (Path),
      SAVE_TABLE(df, name), SAVE_FIG(fig_or_plt, name), SAVE_METRICS(dict)

    Notes:
    - This is defense-in-depth only. For stronger production isolation, run in a container/process sandbox.
    """
    artifacts: Dict[str, Any] = {
        "tables": [],
        "figures": [],
        "metrics": {},
        "code": {},
        "logs": {},
    }
    metadata: Dict[str, Any] = {
        "timeout_seconds": EXEC_TIMEOUT_SECONDS,
        "ast_guard_enabled": ENABLE_AST_GUARD,
        "restricted_builtins_enabled": ENABLE_RESTRICTED_BUILTINS,
    }

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Validate code upfront (but DO NOT check artifacts yet)
    try:
        _validate_code_basic(code)
        if ENABLE_AST_GUARD:
            _validate_ast(code)
    except Exception as e:
        return LocalRunResult(
            ok=False,
            artifacts=artifacts,
            code=code,
            error=str(e),
            error_type=type(e).__name__,
            traceback_text=_trim_text(traceback.format_exc()),
            metadata=metadata,
        )

    # Persist generated code for debugging/review (even if execution fails)
    code_path = run_dir / "code.py"
    try:
        code_path.write_text(code, encoding="utf-8")
        artifacts["code"] = {"name": "code.py", "path": str(code_path)}
    except Exception:
        logger.exception("Failed to persist generated code to disk: %s", code_path)
        artifacts["code"] = {}

    # Persist input dataframe to CSV (runtime contract exposes DATA_PATH only)
    data_path = run_dir / "data.csv"
    try:
        df.to_csv(data_path, index=False, encoding="utf-8-sig")
    except Exception as e:
        return LocalRunResult(
            ok=False,
            artifacts=artifacts,
            code=code,
            error=f"Failed to persist input dataframe to CSV: {e}",
            error_type=type(e).__name__,
            traceback_text=_trim_text(traceback.format_exc()),
            metadata=metadata,
        )

    OUT_DIR = run_dir
    DATA_PATH = str(data_path)

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()

    # Runtime helper functions available to generated code
    def SAVE_TABLE(dfx: pd.DataFrame, name: str):
        if not isinstance(dfx, pd.DataFrame):
            raise TypeError("SAVE_TABLE expects a pandas DataFrame")

        safe_name = _ensure_ext(name, ".csv")
        p = _safe_out_path(OUT_DIR, safe_name)

        out = dfx.copy()
        # Preserve row labels (e.g., describe() index)
        if out.index.name is None:
            out.index.name = "row_label"
        out = out.reset_index()

        out.to_csv(p, index=False, encoding="utf-8-sig")
        _dedupe_artifact_append(artifacts["tables"], {"name": safe_name, "path": str(p)})

    def SAVE_FIG(fig_or_plt, name: str):
        safe_name = _ensure_ext(name, ".png")
        p = _safe_out_path(OUT_DIR, safe_name)

        fig = fig_or_plt
        # Robustness: allow passing matplotlib.pyplot
        if fig_or_plt is plt:
            fig = plt.gcf()

        if not hasattr(fig, "savefig"):
            raise TypeError("SAVE_FIG expects a matplotlib Figure or matplotlib.pyplot")

        fig.savefig(p, bbox_inches="tight", dpi=150)
        try:
            plt.close(fig)
        except Exception:
            pass

        _dedupe_artifact_append(artifacts["figures"], {"name": safe_name, "path": str(p)})

    def SAVE_METRICS(metrics: dict):
        if not isinstance(metrics, dict):
            raise TypeError("SAVE_METRICS expects a dict")
        p = _safe_out_path(OUT_DIR, "metrics.json")
        safe_metrics = _json_safe(metrics)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(safe_metrics, f, ensure_ascii=False, indent=2)
        artifacts["metrics"] = {"name": "metrics.json", "path": str(p)}

    exec_globals: Dict[str, Any] = {
        "__name__": "__main__",
        "pd": pd,
        "plt": plt,
        "DATA_PATH": DATA_PATH,
        "OUT_DIR": OUT_DIR,
        "SAVE_TABLE": SAVE_TABLE,
        "SAVE_FIG": SAVE_FIG,
        "SAVE_METRICS": SAVE_METRICS,
        # common exceptions
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
    }

    if ENABLE_RESTRICTED_BUILTINS:
        exec_globals["__builtins__"] = _make_safe_builtins()

    try:
        import contextlib

        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(stderr_buffer), _TimeoutGuard(EXEC_TIMEOUT_SECONDS):
            exec(code, exec_globals, exec_globals)

        std_out = stdout_buffer.getvalue()
        std_err = stderr_buffer.getvalue()

        if std_out:
            out_log = run_dir / "stdout.log"
            out_log.write_text(std_out, encoding="utf-8")
            artifacts["logs"]["stdout"] = {"name": "stdout.log", "path": str(out_log)}
        if std_err:
            err_log = run_dir / "stderr.log"
            err_log.write_text(std_err, encoding="utf-8")
            artifacts["logs"]["stderr"] = {"name": "stderr.log", "path": str(err_log)}

        try:
            plt.close("all")
        except Exception:
            pass

        # ✅ Enforce runtime contract AFTER exec (correct placement)
        has_table = bool(artifacts.get("tables"))
        has_figure = bool(artifacts.get("figures"))
        has_metrics = bool((artifacts.get("metrics") or {}).get("path"))

        if not (has_table or has_figure or has_metrics):
            return LocalRunResult(
                ok=False,
                artifacts=artifacts,
                code=code,
                error=(
                    "Generated code executed without errors but produced no artifacts. "
                    "The code must call at least one of SAVE_TABLE, SAVE_FIG, or SAVE_METRICS."
                ),
                error_type="NoArtifactsProduced",
                metadata=metadata,
            )

        return LocalRunResult(
            ok=True,
            artifacts=artifacts,
            code=code,
            metadata=metadata,
        )

    except Exception as e:
        tb_text = traceback.format_exc()
        std_out = stdout_buffer.getvalue()
        std_err = stderr_buffer.getvalue()

        try:
            if std_out:
                out_log = run_dir / "stdout.log"
                out_log.write_text(std_out, encoding="utf-8")
                artifacts["logs"]["stdout"] = {"name": "stdout.log", "path": str(out_log)}
            if std_err:
                err_log = run_dir / "stderr.log"
                err_log.write_text(std_err, encoding="utf-8")
                artifacts["logs"]["stderr"] = {"name": "stderr.log", "path": str(err_log)}
        except Exception:
            pass

        try:
            plt.close("all")
        except Exception:
            pass
        # Surface missing dependency errors more clearly for upstream handling
        if isinstance(e, ModuleNotFoundError):
            missing = getattr(e, "name", None)
            err_msg = f"Missing dependency: {missing}: {e}"
        else:
            err_msg = str(e)

        return LocalRunResult(
            ok=False,
            artifacts=artifacts,
            code=code,
            error=err_msg,
            error_type=type(e).__name__,
            traceback_text=_trim_text(tb_text),
            metadata=metadata,
        )