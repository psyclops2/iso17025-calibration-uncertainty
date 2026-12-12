#!/usr/bin/env python3
"""Lightweight calibration uncertainty budget estimator (design phase).

Ported core evaluation, RSS, and contribution-rate logic from
CalibrationUncertaintyTool (src/utils/calculation_utils.py and
src/utils/uncertainty_calculator.py) using Python standard library only.

Computes:
- Output value y from one or more model equations
- Standard uncertainty u(x_i) from direct u or (distribution, half_width)
- Sensitivity coefficients c_i via central finite difference
- Individual contributions c_i * u(x_i) and contribution rates (%)
- Combined standard uncertainty u_c (RSS)
- Expanded uncertainty U = k * u_c (default k = 2.0)

Usage:
    python budget_calc.py input.json [--format markdown|json] [--k 2.0]
    cat input.json | python budget_calc.py - [--format markdown|json]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import sys
from decimal import Decimal, getcontext
from pathlib import Path
from typing import Any

getcontext().prec = 28

BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

MATH_FUNCS = {
    name: getattr(math, name)
    for name in (
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "exp", "log", "log10", "log2",
        "sqrt", "fabs", "floor", "ceil", "degrees", "radians",
    )
}

DISTRIBUTION_DIVISORS = {
    "normal": 2.0,
    "rectangular": math.sqrt(3.0),
    "uniform": math.sqrt(3.0),
    "triangular": math.sqrt(6.0),
    "u_shaped": math.sqrt(2.0),
    "u-shaped": math.sqrt(2.0),
    "arcsine": math.sqrt(2.0),
}


def evaluate_formula(formula: str, variables: dict[str, Decimal | float | int]) -> Decimal:
    """Safely evaluate a mathematical expression using AST and Decimal."""
    expr = formula.strip().replace("^", "**")
    if not expr:
        raise ValueError("Empty formula expression")

    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            segment = ast.get_source_segment(expr, node)
            if segment is not None:
                return Decimal(segment.replace("_", ""))
            return Decimal(str(node.value))
        if isinstance(node, ast.Name):
            if node.id in variables:
                val = variables[node.id]
                return val if isinstance(val, Decimal) else Decimal(str(val))
            if node.id in ("pi", "e", "tau"):
                return Decimal(str(getattr(math, node.id)))
            raise ValueError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPS:
            return BINARY_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _eval(node.operand)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "math" and node.attr in ("pi", "e", "tau"):
                return Decimal(str(getattr(math, node.attr)))
        if isinstance(node, ast.Call) and not node.keywords:
            func = node.func
            if isinstance(func, ast.Name):
                if func.id == "abs" and len(node.args) == 1:
                    return abs(_eval(node.args[0]))
                if func.id in MATH_FUNCS:
                    args = [_eval(arg) for arg in node.args]
                    if func.id == "sqrt" and len(args) == 1:
                        return args[0].sqrt()
                    return Decimal(str(MATH_FUNCS[func.id](*[float(a) for a in args])))
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "math"
                and func.attr in MATH_FUNCS
            ):
                args = [_eval(arg) for arg in node.args]
                if func.attr == "sqrt" and len(args) == 1:
                    return args[0].sqrt()
                return Decimal(str(MATH_FUNCS[func.attr](*[float(a) for a in args])))
        raise ValueError(f"Unsupported expression node: {ast.dump(node)}")

    return _eval(tree.body)


def parse_equations(equation_text: str) -> list[tuple[str | None, str]]:
    """Split single or multi-line/semicolon equations into (lhs, rhs) pairs."""
    raw_lines: list[str] = []
    for line in equation_text.splitlines():
        for part in line.split(";"):
            cleaned = part.strip()
            if cleaned:
                raw_lines.append(cleaned)
    if not raw_lines:
        raise ValueError("No equations provided")

    parsed: list[tuple[str | None, str]] = []
    for item in raw_lines:
        if "=" in item:
            lhs, rhs = item.split("=", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            if not lhs or not rhs:
                raise ValueError(f"Invalid equation syntax: {item}")
            parsed.append((lhs, rhs))
        else:
            parsed.append((None, item))
    return parsed


def evaluate_model(
    equations: list[tuple[str | None, str]],
    input_values: dict[str, Decimal],
    target_output: str | None = None,
) -> tuple[str, Decimal]:
    """Evaluate sequential equations and return (output_name, output_value)."""
    env = dict(input_values)
    last_name = "Y"
    last_val: Decimal | None = None
    for lhs, rhs in equations:
        val = evaluate_formula(rhs, env)
        if lhs is not None:
            env[lhs] = val
            last_name = lhs
        last_val = val

    if target_output is not None:
        if target_output not in env:
            raise ValueError(f"Target output '{target_output}' not found in equations")
        return target_output, env[target_output]

    assert last_val is not None
    return last_name, last_val


TBD_DISTRIBUTION_LABELS = {"tbd", "pending", "unknown"}


def format_decimal_clean(val: Decimal) -> str:
    """Format a Decimal without losing significant digits (e.g. 100.0005 stays 100.0005)."""
    if val == 0:
        return "0"
    abs_val = abs(val)
    if abs_val >= Decimal("1e-4") and abs_val < Decimal("1e12"):
        text = format(val.normalize(), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    return f"{float(val):.10g}"


def is_tbd_variable(spec: dict[str, Any]) -> bool:
    """Return True when a variable is explicitly marked as TBD / unconfirmed."""
    if spec.get("tbd") is True:
        return True
    status = str(spec.get("status", "")).strip().lower()
    if status in TBD_DISTRIBUTION_LABELS:
        return True
    dist = str(spec.get("distribution", "")).strip().lower()
    return dist in TBD_DISTRIBUTION_LABELS


FIXED_DISTRIBUTION_LABELS = {"fixed", "constant"}
NON_NORMAL_DOMINANT_DISTS = {"rectangular", "uniform", "u_shaped", "u-shaped", "arcsine"}
BUILTIN_CONSTANTS = {"pi", "e", "tau", "math"}


def extract_used_variables(equations: list[tuple[str | None, str]]) -> set[str]:
    """Return all external variable names referenced in the RHS of equations."""
    used: set[str] = set()
    defined_lhs: set[str] = set()
    for lhs, rhs in equations:
        tree = ast.parse(rhs.strip().replace("^", "**"), mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                # Exclude function call targets (e.g. log10, sqrt, abs)
                if node.id in MATH_FUNCS or node.id == "abs" or node.id in BUILTIN_CONSTANTS:
                    continue
                if node.id not in defined_lhs:
                    used.add(node.id)
        if lhs is not None:
            defined_lhs.add(lhs)
    return used


def _safe_eval(
    equations: list[tuple[str | None, str]],
    env: dict[str, Decimal],
    target_output: str | None,
) -> float | None:
    try:
        _, val = evaluate_model(equations, env, target_output)
        fval = float(val)
        return fval if math.isfinite(fval) else None
    except Exception:
        return None


def diagnose_model(
    equations: list[tuple[str | None, str]],
    base_values: dict[str, Decimal],
    rows: list[dict[str, Any]],
    raw_vars: dict[str, dict[str, Any]],
    y0_float: float,
    u_c: float,
    target_output: str | None = None,
) -> list[dict[str, Any]]:
    """Detect common modeling pitfalls (zero-sensitivity, 0x0 products, TBD masking, non-linearity, dominant non-normal)."""
    warnings: list[dict[str, Any]] = []
    used_vars = extract_used_variables(equations)
    scale_eps = 1e-12 * max(1.0, abs(y0_float))

    # 1. Unused variables in model equations
    for row in rows:
        name = row["name"]
        if name not in used_vars:
            warnings.append(
                {
                    "code": "unused_variable",
                    "severity": "warning",
                    "variables": [name],
                    "message": f"`{name}` はモデル式に未使用です（変数名のタイポまたは式への組み込み漏れを確認してください）。",
                }
            )

    # 2. Implicit k=2.0 divisor for normal distribution
    for row in rows:
        name = row["name"]
        spec = raw_vars[name]
        if (
            not row["tbd"]
            and row["distribution"] == "normal"
            and "half_width" in spec
            and spec["half_width"] is not None
            and ("divisor" not in spec or spec["divisor"] is None)
        ):
            warnings.append(
                {
                    "code": "implicit_normal_divisor",
                    "severity": "info",
                    "variables": [name],
                    "message": f"`{name}` は `normal` で `divisor` 未指定のため既定 `k = 2.0` を適用しました（証明書の包含係数 $k \\neq 2$ に注意）。",
                }
            )

    # 3. Zero-sensitivity detection (u > 0 but c_i == 0) and root-cause diagnosis
    active_uncertain = [r for r in rows if (not r["tbd"]) and r["u"] > 0 and r["name"] in used_vars]
    tbd_zero_vars = [r["name"] for r in rows if r["tbd"] and r["name"] in used_vars and base_values[r["name"]] == 0]
    reported_pairs: set[tuple[str, str]] = set()

    for row in active_uncertain:
        name = row["name"]
        u_i = row["u"]
        c_i = row["c_i"]
        contrib = abs(c_i * u_i)

        if abs(c_i) <= 1e-15 or contrib == 0.0:
            diagnosed = False

            # 3a. Single-variable 2nd-order / extremum check (e.g. cos(theta) at theta=0)
            du_i = Decimal(str(u_i))
            env_p = dict(base_values)
            env_m = dict(base_values)
            env_p[name] = base_values[name] + du_i
            env_m[name] = base_values[name] - du_i
            yp = _safe_eval(equations, env_p, target_output)
            ym = _safe_eval(equations, env_m, target_output)
            if yp is not None and ym is not None:
                second_diff = abs(yp + ym - 2.0 * y0_float)
                if second_diff > scale_eps:
                    diagnosed = True
                    warnings.append(
                        {
                            "code": "second_order_only",
                            "severity": "warning",
                            "variables": [name],
                            "message": (
                                f"`{name}` は一次感度 $c_i = 0$ ですが二次変化が検出されました（極値点・偶関数項の疑い、"
                                f"$\\pm u$ 二次差分 ≈ `{second_diff:.4g}`）。一次近似では寄与が消えるため JCGM 101 MC 検証または式見直しが必要です。"
                            ),
                        }
                    )

            # 3b. Pairwise joint perturbation check (e.g. C_T * (T_use - T_ref) at delta_T = 0)
            for other in active_uncertain:
                other_name = other["name"]
                if other_name == name:
                    continue
                pair_key = tuple(sorted((name, other_name)))
                if pair_key in reported_pairs:
                    diagnosed = True
                    continue
                du_j = Decimal(str(other["u"]))
                env_ij = dict(base_values)
                env_ij[name] = base_values[name] + du_i
                env_ij[other_name] = base_values[other_name] + du_j
                env_i = dict(base_values)
                env_i[name] = base_values[name] + du_i
                env_j = dict(base_values)
                env_j[other_name] = base_values[other_name] + du_j
                y_ij = _safe_eval(equations, env_ij, target_output)
                y_i = _safe_eval(equations, env_i, target_output)
                y_j = _safe_eval(equations, env_j, target_output)
                if y_ij is not None and y_i is not None and y_j is not None:
                    cross = abs(y_ij - y_i - y_j + y0_float)
                    if cross > scale_eps:
                        diagnosed = True
                        reported_pairs.add(pair_key)
                        warnings.append(
                            {
                                "code": "zero_product_coupling",
                                "severity": "warning",
                                "variables": [name, other_name],
                                "message": (
                                    f"`{name}` と `{other_name}` の積で偏差ゼロ等により一次感度が消失しています"
                                    f"（交差項 $|\\Delta_{{ij}}|$ ≈ `{cross:.4g}`）。基準温度一致（$\\Delta T = 0$）等の場合は、"
                                    "独立誤差項への置き換え・許容幅端での試算、または JCGM 101 MC 検証が必要です。"
                                ),
                            }
                        )

            # 3c. Masked by a TBD variable set to 0 (e.g. alpha=0 masking temperature sensitivity)
            masked_by: list[str] = []
            for tbd_name in tbd_zero_vars:
                probe_env = dict(base_values)
                probe_env[tbd_name] = Decimal("1e-3")
                try:
                    c_probe = calculate_sensitivity(equations, probe_env, name, u_i, target_output)
                    if abs(c_probe) > 1e-15:
                        masked_by.append(tbd_name)
                except Exception:
                    pass
            if masked_by:
                diagnosed = True
                tbd_str = ", ".join(f"`{t}`" for t in masked_by)
                warnings.append(
                    {
                        "code": "tbd_masks_sensitivity",
                        "severity": "warning",
                        "variables": [name] + masked_by,
                        "message": (
                            f"未確定変数（{tbd_str}）を 0 と仮置きしているため、確定変数 `{name}` の感度係数が 0 になっています。"
                            "係数確定後に再試算してください。"
                        ),
                    }
                )

            if not diagnosed:
                warnings.append(
                    {
                        "code": "zero_sensitivity",
                        "severity": "warning",
                        "variables": [name],
                        "message": f"`{name}` は `u > 0` ですが感度係数 $c_i = 0$ です（式の構造・定数 0 乗算・入力値を確認してください）。",
                    }
                )
        else:
            # 4. Strong non-linearity check (when c_i != 0)
            du_i = Decimal(str(u_i))
            env_p = dict(base_values)
            env_m = dict(base_values)
            env_p[name] = base_values[name] + du_i
            env_m[name] = base_values[name] - du_i
            yp = _safe_eval(equations, env_p, target_output)
            ym = _safe_eval(equations, env_m, target_output)
            if yp is not None and ym is not None:
                nl_ratio = abs(yp + ym - 2.0 * y0_float) / (2.0 * contrib)
                if nl_ratio > 0.05:
                    warnings.append(
                        {
                            "code": "strong_nonlinearity",
                            "severity": "warning",
                            "variables": [name],
                            "message": (
                                f"`{name}` に強い非線形性が検出されました（$\\pm u$ での二次ズレ比 {nl_ratio * 100:.1f}% > 5%）。"
                                "正式計算では JCGM 101 モンテカルロ検証を推奨します。"
                            ),
                        }
                    )

    # 5. Dominant non-normal distribution check (u_rest / u_dom <= 0.70)
    if u_c > 0:
        non_normal_rows = [
            r for r in rows if (not r["tbd"]) and r["distribution"].lower() in NON_NORMAL_DOMINANT_DISTS and abs(r["contribution"]) > 0
        ]
        if non_normal_rows:
            dom = max(non_normal_rows, key=lambda r: abs(r["contribution"]))
            u_dom = abs(dom["contribution"])
            u_rest_sq = max(0.0, u_c ** 2 - u_dom ** 2)
            u_rest = math.sqrt(u_rest_sq)
            ratio = u_rest / u_dom if u_dom > 0 else float("inf")
            if ratio <= 0.70:
                warnings.append(
                    {
                        "code": "dominant_non_normal",
                        "severity": "warning",
                        "variables": [dom["name"]],
                        "message": (
                            f"非正規分布 `{dom['name']}`（{dom['distribution']}、寄与率 {dom['contribution_rate_pct']:.1f}%）が支配的です"
                            f"（$u_{{\\text{{rest}}}} / u_{{\\text{{dom}}}} = {ratio:.2f} \\le 0.70$）。"
                            "中心極限定理が崩れるため、$k = 2$ ではなく畳み込みまたは JCGM 101 MC 検証が必要です。"
                        ),
                    }
                )

    return warnings


def resolve_standard_uncertainty(spec: dict[str, Any], var_name: str = "") -> tuple[float, str, bool]:
    """Resolve standard uncertainty u(x_i), distribution label, and TBD flag."""
    tbd = is_tbd_variable(spec)
    if tbd:
        return 0.0, "tbd", True

    if "u" in spec and spec["u"] is not None:
        u_val = abs(float(spec["u"]))
        dist = str(spec.get("distribution", "direct"))
        return u_val, dist, False

    if "half_width" in spec and spec["half_width"] is not None:
        half_width = abs(float(spec["half_width"]))
        dist = str(spec.get("distribution", "rectangular")).strip().lower()
        if "divisor" in spec and spec["divisor"] is not None:
            divisor = float(spec["divisor"])
        elif dist in DISTRIBUTION_DIVISORS:
            divisor = DISTRIBUTION_DIVISORS[dist]
        else:
            raise ValueError(f"Unsupported distribution '{dist}' without explicit divisor")
        if divisor <= 0:
            raise ValueError(f"Divisor must be positive, got {divisor}")
        return half_width / divisor, dist, False

    raw_dist = str(spec.get("distribution", "")).strip().lower()
    if raw_dist and raw_dist not in FIXED_DISTRIBUTION_LABELS:
        label = f" '{var_name}'" if var_name else ""
        raise ValueError(
            f"Variable{label} specifies distribution '{raw_dist}' without 'u' or 'half_width' "
            "(provide uncertainty, or set status='tbd' if unconfirmed, or distribution='fixed' for exact constants)"
        )

    return 0.0, "fixed", False


def calculate_sensitivity(
    equations: list[tuple[str | None, str]],
    base_values: dict[str, Decimal],
    var_name: str,
    u_val: float,
    target_output: str | None = None,
) -> float:
    """Compute partial derivative dy/dx_i by central finite difference."""
    x0 = base_values[var_name]
    abs_x0 = abs(float(x0))
    if u_val > 0:
        step_float = max(u_val * 1e-4, abs_x0 * 1e-8, 1e-12)
    else:
        step_float = max(abs_x0 * 1e-7, 1e-10)
    h = Decimal(str(step_float))

    plus_env = dict(base_values)
    minus_env = dict(base_values)
    plus_env[var_name] = x0 + h
    minus_env[var_name] = x0 - h

    _, y_plus = evaluate_model(equations, plus_env, target_output)
    _, y_minus = evaluate_model(equations, minus_env, target_output)
    return float((y_plus - y_minus) / (Decimal(2) * h))


def calculate_combined_uncertainty(contributions: list[float]) -> float:
    """RSS of individual contributions (ported from UncertaintyCalculator)."""
    total = sum(c ** 2 for c in contributions if c)
    return math.sqrt(total) if total > 0 else 0.0


def calculate_contribution_rates(contributions: list[float]) -> list[float]:
    """Percentage variance contribution of each input (ported from UncertaintyCalculator)."""
    total = sum(c ** 2 for c in contributions if c)
    if total <= 0:
        return [0.0] * len(contributions)
    return [((c ** 2) / total) * 100.0 if c else 0.0 for c in contributions]


def run_budget(data: dict[str, Any], k_override: float | None = None) -> dict[str, Any]:
    """Run full design-phase budget calculation."""
    equation_text = data.get("equation") or data.get("equations")
    if not equation_text or not isinstance(equation_text, str):
        raise ValueError("Input JSON must contain an 'equation' string")

    raw_vars = data.get("variables")
    if not raw_vars or not isinstance(raw_vars, dict):
        raise ValueError("Input JSON must contain a 'variables' object")

    equations = parse_equations(equation_text)
    target_output = data.get("output")
    k_factor = float(k_override if k_override is not None else data.get("k", 2.0))
    if k_factor <= 0:
        raise ValueError("Coverage factor k must be positive")

    base_values: dict[str, Decimal] = {}
    var_meta: list[tuple[str, dict[str, Any], float, str, bool]] = []
    tbd_variables: list[str] = []
    for name, spec in raw_vars.items():
        if not isinstance(spec, dict) or "value" not in spec:
            raise ValueError(f"Variable '{name}' must be an object containing 'value'")
        base_values[name] = Decimal(str(spec["value"]))
        u_val, dist, is_tbd = resolve_standard_uncertainty(spec, name)
        if is_tbd:
            tbd_variables.append(name)
        var_meta.append((name, spec, u_val, dist, is_tbd))

    output_name, y_val = evaluate_model(equations, base_values, target_output)

    rows: list[dict[str, Any]] = []
    contributions: list[float] = []
    for name, spec, u_val, dist, is_tbd in var_meta:
        c_i = calculate_sensitivity(equations, base_values, name, u_val, target_output)
        contrib = c_i * u_val
        if contrib == 0:
            contrib = 0.0
        contributions.append(contrib)
        rows.append(
            {
                "name": name,
                "value": float(base_values[name]),
                "value_str": format_decimal_clean(base_values[name]),
                "unit": str(spec.get("unit", "")),
                "distribution": dist,
                "tbd": is_tbd,
                "u": u_val,
                "c_i": c_i,
                "contribution": contrib,
            }
        )

    rates = calculate_contribution_rates(contributions)
    for row, rate in zip(rows, rates):
        row["contribution_rate_pct"] = rate

    u_c = calculate_combined_uncertainty(contributions)
    expanded_u = k_factor * u_c
    warnings = diagnose_model(
        equations=equations,
        base_values=base_values,
        rows=rows,
        raw_vars=raw_vars,
        y0_float=float(y_val),
        u_c=u_c,
        target_output=target_output,
    )

    return {
        "equation": equation_text,
        "output_name": output_name,
        "output_value": float(y_val),
        "output_value_str": format_decimal_clean(y_val),
        "output_unit": str(data.get("output_unit", "")),
        "u_c": u_c,
        "k": k_factor,
        "U": expanded_u,
        "has_tbd": bool(tbd_variables),
        "tbd_variables": tbd_variables,
        "warnings": warnings,
        "variables": rows,
    }


def format_markdown(result: dict[str, Any]) -> str:
    """Format budget calculation result as a readable Markdown report."""
    out_unit = f" {result['output_unit']}" if result["output_unit"] else ""
    out_val_str = result.get("output_value_str") or f"{result['output_value']:.10g}"
    lines = [
        f"### 試算結果（設計フェーズ概算 / k = {result['k']:g} 固定）",
        "",
    ]
    if result.get("has_tbd"):
        tbd_list = ", ".join(f"`{name}`" for name in result.get("tbd_variables", []))
        lines.extend(
            [
                f"> **注意（未確定変数を含む暫定試算）**: 未確定変数（{tbd_list}）を `u = 0` として算出した暫定値です。"
                "独立な加法項のみが未確定なら設計下限になりますが、非線形モデルの未確定係数や暫定仕様値を含む場合は下限とは限りません。"
                "実機仕様・実測値を確定するまで最終 CMC として使用できません。",
                "",
            ]
        )
    lines.extend(
        [
            f"- **モデル式**: `{result['equation']}`",
            f"- **出力値 ({result['output_name']})**: `{out_val_str}`{out_unit}",
            f"- **合成標準不確かさ ($u_c$)**: `{result['u_c']:.6g}`{out_unit}",
            f"- **拡張不確かさ ($U$, $k={result['k']:g}$)**: `{result['U']:.6g}`{out_unit}",
            "",
            "| 変数 | 値 | 単位 | 分布 | $u(x_i)$ | 感度係数 $c_i$ | 寄与 $c_i u(x_i)$ | 寄与率 (%) |",
            "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["variables"]:
        val_str = row.get("value_str") or f"{row['value']:.10g}"
        if row.get("tbd"):
            dist_str = "`[要確認/TBD]`"
            u_str = "TBD"
            contrib_str = "TBD"
            rate_str = "TBD"
        else:
            dist_str = row["distribution"]
            u_str = f"{row['u']:.4g}"
            contrib_str = f"{row['contribution']:.4g}"
            rate_str = f"{row['contribution_rate_pct']:.2f}%"
        lines.append(
            f"| `{row['name']}` | {val_str} | {row['unit']} | {dist_str} "
            f"| {u_str} | {row['c_i']:.4g} | {contrib_str} | {rate_str} |"
        )
    warnings = result.get("warnings") or []
    if warnings:
        lines.extend(["", "#### モデル診断アラート"])
        for w in warnings:
            tag = "WARNING" if w.get("severity") == "warning" else "INFO"
            lines.append(f"- **[{tag}: `{w['code']}`]** {w['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lightweight design-phase calibration uncertainty estimator (RSS + sensitivity + contribution rate)."
    )
    parser.add_argument(
        "input",
        help="Path to input JSON file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--k",
        type=float,
        default=None,
        help="Override coverage factor k (default: value in JSON or 2.0).",
    )
    args = parser.parse_args(argv)

    if args.input == "-":
        raw_text = sys.stdin.read()
    else:
        raw_text = Path(args.input).read_text(encoding="utf-8")

    data = json.loads(raw_text)
    result = run_budget(data, k_override=args.k)

    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
