"""Safe Python code extraction and execution sandbox for Tool-Use (Program-of-Thought)."""

from __future__ import annotations

import ast
import contextlib
import decimal
import fractions
import functools
import io
import itertools
import math
import re
import signal
import statistics
import threading
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Any

from src.normalize import normalize_answer

_CODE_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    flags=re.DOTALL | re.IGNORECASE,
)

_ALLOWED_MODULES = {
    "math",
    "fractions",
    "decimal",
    "statistics",
    "itertools",
    "functools",
    "operator",
    "collections",
}

_FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "exit",
    "quit",
}


class SandboxTimeoutError(TimeoutError):
    """Raised when executed model code exceeds the time budget."""


class SandboxSecurityError(RuntimeError):
    """Raised when model code attempts a disallowed operation or import."""


@dataclass
class ExecResult:
    ok: bool
    answer: str | None
    raw_output: str
    error: str | None
    code: str | None


def round_half_up(value: int | float | Decimal | str, place: int | float | Decimal = 1) -> int | Decimal:
    """School-style half-up rounding (e.g. round_half_up(6755, 10) -> 6760).

    For integer places (10, 100, 1000, ...), returns int.
    For decimal places (0.1, 0.01, ...), returns Decimal.
    """
    d_val = Decimal(str(value))
    d_place = Decimal(str(place))
    if d_place <= 0:
        raise ValueError("place must be positive")
    rounded = (d_val / d_place).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * d_place
    if d_place >= 1 and d_place == int(d_place):
        return int(rounded)
    return rounded


def extract_python_code(text: str) -> str | None:
    """Extract the last fenced Python code block from model output."""
    if not text or not isinstance(text, str):
        return None
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def _validate_ast(tree: ast.AST) -> None:
    """Reject unsafe imports, dunder attribute access, and dangerous builtins."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in _ALLOWED_MODULES:
                    raise SandboxSecurityError(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in _ALLOWED_MODULES:
                raise SandboxSecurityError(f"Disallowed import from: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise SandboxSecurityError(f"Disallowed attribute access: {node.attr}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise SandboxSecurityError(f"Disallowed identifier: {node.id}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Disallowed call: {node.func.id}")


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root_mod = name.split(".")[0]
    if root_mod not in _ALLOWED_MODULES:
        raise SandboxSecurityError(f"Disallowed import: {name}")
    return __import__(name, globals_, locals_, fromlist, level)


def _to_exact_int(x: Any) -> int:
    if isinstance(x, int) and not isinstance(x, bool):
        return x
    if isinstance(x, (Decimal, Fraction, float)):
        ix = int(x)
        if x == ix:
            return ix
    raise TypeError(f"Expected an exact integer, got {x!r}")


def _safe_isqrt(x: Any) -> int:
    return math.isqrt(_to_exact_int(x))


def _safe_gcd(*args: Any) -> int:
    return math.gcd(*(_to_exact_int(a) for a in args))


def _safe_lcm(*args: Any) -> int:
    return math.lcm(*(_to_exact_int(a) for a in args))


def _build_safe_globals() -> dict[str, Any]:
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "print": print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "__import__": _safe_import,
    }
    return {
        "__builtins__": safe_builtins,
        "math": math,
        "fractions": fractions,
        "decimal": decimal,
        "statistics": statistics,
        "itertools": itertools,
        "functools": functools,
        "Fraction": Fraction,
        "Decimal": Decimal,
        "ROUND_HALF_UP": ROUND_HALF_UP,
        "gcd": _safe_gcd,
        "lcm": _safe_lcm,
        "sqrt": math.sqrt,
        "isqrt": _safe_isqrt,
        "round_half_up": round_half_up,
    }


def execute_python(code: str, timeout_seconds: int = 2) -> ExecResult:
    """Safely execute model-generated Python code and normalize its output."""
    if not code or not code.strip():
        return ExecResult(ok=False, answer=None, raw_output="", error="Empty code", code=code)

    try:
        tree = ast.parse(code, mode="exec")
        _validate_ast(tree)
    except (SyntaxError, SandboxSecurityError) as exc:
        return ExecResult(ok=False, answer=None, raw_output="", error=f"{type(exc).__name__}: {exc}", code=code)

    # Guard against runaway exponentiation in constant expressions
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 1000:
                    return ExecResult(
                        ok=False,
                        answer=None,
                        raw_output="",
                        error="Exponent exceeds safe limit (1000)",
                        code=code,
                    )

    # REPL-style capture: if the final statement is a bare expression (not print),
    # capture its evaluated value in `_last_expr_value` so scripts like `Decimal('5.7') + Decimal('9.5')` work.
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body[-1].value
        is_print_call = (
            isinstance(last_expr, ast.Call)
            and isinstance(last_expr.func, ast.Name)
            and last_expr.func.id == "print"
        )
        if not is_print_call:
            assign = ast.Assign(
                targets=[ast.Name(id="_last_expr_value", ctx=ast.Store())],
                value=last_expr,
            )
            tree.body[-1] = ast.copy_location(assign, tree.body[-1])
            ast.fix_missing_locations(tree)

    env = _build_safe_globals()
    stdout_buf = io.StringIO()

    use_alarm = (
        hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
        and timeout_seconds > 0
    )

    def _alarm_handler(_signum: int, _frame: Any) -> None:
        raise SandboxTimeoutError(f"Execution exceeded {timeout_seconds}s timeout")

    old_handler = None
    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout_seconds)
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(tree, "<model_code>", "exec"), env, env)
    except Exception as exc:  # noqa: BLE001
        return ExecResult(
            ok=False,
            answer=None,
            raw_output=stdout_buf.getvalue().strip(),
            error=f"{type(exc).__name__}: {exc}",
            code=code,
        )
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    raw_stdout = stdout_buf.getvalue().strip()

    # Priority 1: Last non-empty line printed to stdout
    if raw_stdout:
        lines = [ln.strip() for ln in raw_stdout.splitlines() if ln.strip()]
        for ln in reversed(lines):
            ans = normalize_answer(ln)
            if ans is not None:
                return ExecResult(ok=True, answer=ans, raw_output=raw_stdout, error=None, code=code)

    # Priority 2: Captured final bare expression or explicit answer variable
    for var_name in ("_last_expr_value", "answer", "result", "ans", "res"):
        if var_name in env:
            ans = normalize_answer(env[var_name])
            if ans is not None:
                return ExecResult(ok=True, answer=ans, raw_output=str(env[var_name]), error=None, code=code)

    return ExecResult(
        ok=False,
        answer=None,
        raw_output=raw_stdout,
        error="Code executed but produced no parseable numeric answer",
        code=code,
    )


def execute_model_response(response_text: str, timeout_seconds: int = 2) -> ExecResult:
    """Extract Python code block from model response and execute it safely."""
    code = extract_python_code(response_text)
    if code is None:
        return ExecResult(
            ok=False,
            answer=None,
            raw_output="",
            error="No fenced Python code block found",
            code=None,
        )
    return execute_python(code, timeout_seconds=timeout_seconds)
