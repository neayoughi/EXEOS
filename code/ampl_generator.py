# ampl_generator.py
import argparse
import os
import json
import subprocess
import sys
import textwrap
import time
import re
import shlex
from llm_utils import get_llm
from langchain_core.messages import HumanMessage, AIMessage
from llm_utils import llm_call

PROMPT_DIR = os.getenv("EXEOS_PROMPT_DIR", "prompt")
_NAME_RE = r"[A-Za-z_][A-Za-z0-9_]*"
_NUMBER_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def _solution_result(
    status,
    objective_value=None,
    objective_name=None,
    variables=None,
    error_message="",
    error_type="None",
    runtime=0,
    compile=0,
    solve_result=None,
    solve_message="",
):
    return {
        "status": status,
        "objective_value": objective_value,
        "objective_name": objective_name,
        "variables": variables,
        "error_message": error_message,
        "error_type": error_type,
        "runtime": runtime,
        "compile": compile,
        "solve_result": solve_result,
        "solve_message": solve_message,
    }


def _parse_float(text):
    if text is None:
        return None
    try:
        return float(str(text).strip())
    except Exception:
        return None


def _parse_ampl_index(text):
    tokens = re.findall(r"'([^']*)'|\"([^\"]*)\"|(\S+)", str(text).strip())
    labels = [(single or double or bare).strip().strip(",") for single, double, bare in tokens]
    labels = [label for label in labels if label and not label.lower().startswith("index")]
    return ", ".join(labels)


def _parse_ampl_variables(raw_content):
    variables = {}
    variable_matches = list(re.finditer(r"(?im)^\s*Variable:\s*([^\r\n]+)\s*$", raw_content or ""))
    for idx, match in enumerate(variable_matches):
        variable_name = match.group(1).strip()
        block_end = variable_matches[idx + 1].start() if idx + 1 < len(variable_matches) else len(raw_content)
        block = raw_content[match.end():block_end]
        if "\nSTDERR:" in block:
            block = block.split("\nSTDERR:", 1)[0]

        values = {}
        scalar_value = None
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped:
                continue

            if "|" in stripped:
                index_text, value_text = stripped.rsplit("|", 1)
                value = _parse_float(value_text.split()[0] if value_text.split() else None)
                index = _parse_ampl_index(index_text)
                if value is not None and index:
                    values[index] = value
                continue

            equals_match = re.match(rf"^\s*(.+?)\s*=\s*({_NUMBER_RE})\s*$", stripped)
            if equals_match:
                index = _parse_ampl_index(equals_match.group(1))
                value = _parse_float(equals_match.group(2))
                if value is not None and index:
                    values[index] = value
                continue

            value = _parse_float(stripped)
            if value is not None:
                scalar_value = value

        if values:
            variables[variable_name] = values
        elif scalar_value is not None:
            variables[variable_name] = scalar_value

    return variables or None


def _missing_objective_value(value):
    return value is None or str(value).strip().upper() == "N/A"


def _solution_refinement_reasons(solution):
    status = (solution.get("status") or "").lower()
    objective_value = solution.get("objective_value")
    solve_result = solution.get("solve_result")
    solve_result_text = str(solve_result).strip() if solve_result is not None else ""
    reasons = []

    if _missing_objective_value(objective_value):
        reasons.append("missing objective value")

    if status != "optimal":
        reasons.append(
            "solver status not solved"
            f" (status={status or 'missing'}, solve_result={solve_result_text or 'missing'})"
        )

    error_message = (solution.get("error_message") or "").strip()
    if error_message and (
        status in {"error", "syntax_error", "unknown", "infeasible", "unbounded", "limit", "failure", "license_error"}
        or "error" in error_message.lower()
        or "exception" in error_message.lower()
    ):
        reasons.append("AMPL error text:\n" + error_message[:4000])

    return reasons


def _solution_needs_refinement(solution):
    retry_statuses = {"error", "syntax_error", "unknown", "infeasible", "unbounded", "limit", "failure", "license_error"}
    status = (solution.get("status") or "").lower()
    objective_value = solution.get("objective_value")
    if status in {"param-index-mismatch", "data-set-label-mismatch"}:
        return False
    if status in retry_statuses:
        return True
    if _missing_objective_value(objective_value):
        return True
    return False

def _read_prompt(filename, default=""):
    p1 = os.path.join(PROMPT_DIR, filename)
    if os.path.exists(p1):
        return _safe_read(p1, default)
    return _safe_read(filename, default)

def _safe_read(path, default=""):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return default

def _load_targets(input_dir):
    """Load structured_description.json if present, else fall back to raw description."""
    p = os.path.join(input_dir, "structured_description.json")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    desc_text = _safe_read(os.path.join(input_dir, "description.txt"), "")
    return {"description": desc_text, "objective": "", "constraints": [], "parameter": []}

def _select_data_for_solve(input_dir: str, log_dir: str) -> str:
    """
    Choose the .dat used for solving. Prefer input/data.dat, else input/ampl_data.txt.
    Copy the chosen text into logs/.../ampl/data.dat and return that path.
    """
    dst = os.path.join(log_dir, "data.dat")
    p_dat = os.path.join(input_dir, "data.dat")
    p_txt = os.path.join(input_dir, "ampl_data.txt")
    if os.path.exists(p_dat):
        with open(p_dat, "r", encoding="utf-8") as fsrc, open(dst, "w", encoding="utf-8") as fdst:
            fdst.write(fsrc.read())
        return dst
    if os.path.exists(p_txt):
        with open(p_txt, "r", encoding="utf-8") as fsrc, open(dst, "w", encoding="utf-8") as fdst:
            fdst.write(fsrc.read())
        return dst
    # No user data present; create empty .dat so model can compile
    open(dst, "w", encoding="utf-8").close()
    return dst

def _repair_data_for_generated_model(input_dir: str, dat_file_path: str, target: dict, model_text: str) -> str:
    """
    Run the deterministic data repair again after AMPL code generation so
    scalar range symbols introduced by the model, such as 1..N, are validated
    against the same structured schema/data bundle.
    """
    try:
        from data_transfer import repair_data_against_schema

        data_json_path = os.path.join(input_dir, "data.json")
        if not os.path.exists(data_json_path):
            return _safe_read(dat_file_path, "")

        with open(data_json_path, "r", encoding="utf-8") as f:
            data_obj = json.load(f)

        dat_text = _safe_read(dat_file_path, "")
        repaired_json, repaired_dat, repair_report = repair_data_against_schema(
            structured=target,
            normalized_json=data_obj,
            dat_text=dat_text,
            model_text=model_text,
        )

        if repaired_json != data_obj:
            with open(data_json_path, "w", encoding="utf-8") as f:
                json.dump(repaired_json, f, indent=2)

        if repaired_dat != dat_text:
            with open(dat_file_path, "w", encoding="utf-8") as f:
                f.write(repaired_dat)
            input_dat_path = os.path.join(input_dir, "data.dat")
            with open(input_dat_path, "w", encoding="utf-8") as f:
                f.write(repaired_dat)

        report_path = os.path.join(input_dir, "data_transfer_report.json")
        report = {}
        if os.path.exists(report_path):
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
            except Exception:
                report = {}
        report["ampl_model_repair"] = repair_report
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return repaired_dat
    except Exception as e:
        print(f"[DEBUG] AMPL model data repair skipped: {e}")
        return _safe_read(dat_file_path, "")

def clean_code(code, is_model=False):
    code = (code or "").strip()

    if is_model:
        fenced_blocks = re.findall(r"```\s*(?:ampl|AMPL|mod)?\s*(.*?)```", code, re.DOTALL)
        if fenced_blocks:
            code = max(fenced_blocks, key=len).strip()

        # Strip any explicit markers if present
        if "---MODEL---" in code:
            code = code.split("---MODEL---", 1)[1]
        if "---DATA---" in code:
            code = code.split("---DATA---", 1)[0]

        lines = [ln.rstrip() for ln in code.splitlines() if ln.strip()]

        ampl_starts = ("set ", "param ", "var ", "dvar ", "maximize", "minimize",
                       "subject to", "s.t.")

        kept = []
        started = False
        for ln in lines:
            t = ln.lstrip()
            if not started:
                if any(t.lower().startswith(k) for k in ampl_starts):
                    started = True
                    kept.append(t)
                else:
                    # Drop leading prose / explanations
                    continue
            else:
                kept.append(t)

        code = "\n".join(kept)
    else:
        lines = [ln.rstrip() for ln in code.splitlines() if ln.strip()]
        code = "\n".join(lines)

    # Do NOT strip the final semicolon globally; AMPL needs semicolons.
    return code


def _find_incomplete_declarations(model_text: str) -> list:
    issues = []
    lines = (model_text or "").splitlines()
    declaration_re = re.compile(r"^(maximize|minimize|subject\s+to|s\.t\.)\b", re.IGNORECASE)
    new_statement_re = re.compile(
        r"^(set|param|var|dvar|maximize|minimize|subject\s+to|s\.t\.)\b",
        re.IGNORECASE,
    )

    for idx, line in enumerate(lines):
        text = line.split("#", 1)[0].strip()
        if not text or not declaration_re.match(text):
            continue
        if ":" not in text:
            issues.append(f"line {idx + 1}: missing ':' in declaration: {text}")
            continue

        statement_parts = [text]
        found_semicolon = ";" in text
        cursor = idx + 1
        while not found_semicolon and cursor < len(lines):
            next_text = lines[cursor].split("#", 1)[0].strip()
            if not next_text:
                cursor += 1
                continue
            if new_statement_re.match(next_text):
                break
            statement_parts.append(next_text)
            if ";" in next_text:
                found_semicolon = True
                break
            cursor += 1

        statement = " ".join(statement_parts)
        body = statement.split(":", 1)[1].strip()
        if body in {"", ";"}:
            issues.append(f"line {idx + 1}: incomplete declaration has no body: {text}")
        elif not found_semicolon:
            issues.append(f"line {idx + 1}: declaration is missing a terminating semicolon: {text}")

    return issues


def _write_validation_solution(
    log_dir: str,
    solution_file: str,
    issues: list,
    label: str = "MODEL_VALIDATION_ERROR",
    summary: str = "The generated AMPL model was incomplete and was not sent to the solver.",
) -> str:
    path = os.path.join(log_dir, solution_file)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{label}\n")
        f.write(f"{summary}\n")
        for issue in issues:
            f.write(f"- {issue}\n")
    return path


def _write_model_stub(path: str, issues: list):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# AMPL model generation failed validation.\n")
        f.write("# The raw invalid candidate is saved next to this file.\n")
        for issue in issues:
            f.write(f"# {issue}\n")


def _write_validated_model(path: str, model_text: str, invalid_path: str = None) -> list:
    issues = _find_incomplete_declarations(model_text)
    if issues:
        if invalid_path:
            with open(invalid_path, "w", encoding="utf-8") as f:
                f.write(model_text)
        _write_model_stub(path, issues)
        return issues
    with open(path, "w", encoding="utf-8") as f:
        f.write(model_text)
    return []


def _strip_ampl_comments(text: str) -> str:
    cleaned = []
    for line in (text or "").splitlines():
        cleaned.append(line.split("#", 1)[0])
    return "\n".join(cleaned)


def _tokenize_ampl_atoms(text: str) -> list:
    try:
        return shlex.split(text.replace("\n", " "), comments=False, posix=True)
    except ValueError:
        return re.findall(r"'[^']*'|\"[^\"]*\"|\S+", text or "")


def _parse_data_sets(dat_text: str) -> dict:
    sets = {}
    no_comments = _strip_ampl_comments(dat_text)
    for match in re.finditer(rf"(?ims)^\s*set\s+({_NAME_RE})\s*:=\s*(.*?);", no_comments):
        sets[match.group(1)] = _tokenize_ampl_atoms(match.group(2))
    return sets


def _parse_explicit_set_values(expr: str) -> list:
    expr = (expr or "").strip()
    if not expr or ".." in expr:
        return []

    if "{" in expr and "}" in expr:
        expr = expr[expr.find("{") + 1 : expr.rfind("}")]

    expr = expr.replace("{", " ").replace("}", " ").replace(",", " ")
    tokens = _tokenize_ampl_atoms(expr)
    ignored = {"default", ":=", "within", "ordered", "circular", "by"}
    values = [token for token in tokens if token.lower() not in ignored]
    return values


def _parse_model_set_defaults(model_text: str) -> dict:
    defaults = {}
    no_comments = _strip_ampl_comments(model_text)
    for match in re.finditer(rf"(?ims)^\s*set\s+({_NAME_RE})\b(.*?);", no_comments):
        name = match.group(1)
        body = match.group(2) or ""
        values = []

        default_match = re.search(r"(?is)\bdefault\b\s+(.*)$", body)
        if default_match:
            values = _parse_explicit_set_values(default_match.group(1))
        elif ":=" in body:
            values = _parse_explicit_set_values(body.split(":=", 1)[1])

        defaults[name] = values
    return defaults


def _parse_model_sets_with_safe_defaults(model_text: str) -> set:
    safe_defaults = set()
    no_comments = _strip_ampl_comments(model_text)
    for match in re.finditer(rf"(?ims)^\s*set\s+({_NAME_RE})\b(.*?);", no_comments):
        name = match.group(1)
        body = match.group(2) or ""
        if re.search(r"(?is)\bdefault\b|(?<![<>=!]):=|(?<![<>=!])=(?!=)", body):
            safe_defaults.add(name)
    return safe_defaults


def _parse_model_param_declarations(model_text: str) -> dict:
    declarations = {}
    no_comments = _strip_ampl_comments(model_text)
    for match in re.finditer(
        rf"(?ims)^\s*param\s+({_NAME_RE})\s*(?:\{{([^}}]*)\}})?[^;]*(?:;|$)",
        no_comments,
    ):
        name = match.group(1)
        dim_text = match.group(2) or ""
        dims = []
        for raw_dim in dim_text.split(","):
            raw_dim = raw_dim.strip()
            if not raw_dim:
                continue
            if " in " in raw_dim:
                raw_dim = raw_dim.rsplit(" in ", 1)[1].strip()
            if ".." in raw_dim:
                continue
            dim_match = re.search(_NAME_RE, raw_dim)
            if dim_match:
                dims.append(dim_match.group(0))
        declarations[name] = dims
    return declarations


def _parse_data_param_keys(dat_text: str, param_name: str, arity: int) -> list:
    if arity <= 0:
        return []
    no_comments = _strip_ampl_comments(dat_text)
    escaped_name = re.escape(param_name)

    table_pattern = rf"(?ims)^\s*param\s+{escaped_name}\s*:(?!=)\s*(.*?)\s*:=\s*(.*?);"
    table_match = re.search(table_pattern, no_comments)
    if table_match:
        columns = _tokenize_ampl_atoms(table_match.group(1))
        keys = []
        for raw_line in table_match.group(2).splitlines():
            tokens = _tokenize_ampl_atoms(raw_line)
            if not tokens:
                continue
            row_key = tokens[0]
            if arity == 1:
                keys.append((row_key,))
            elif arity == 2:
                for col_key in columns[: max(0, len(tokens) - 1)]:
                    keys.append((row_key, col_key))
            else:
                keys.append(tuple(tokens[:arity]))
        return keys

    simple_pattern = rf"(?ims)^\s*param\s+{escaped_name}\s*:=\s*(.*?);"
    simple_match = re.search(simple_pattern, no_comments)
    if not simple_match:
        return []

    keys = []
    for raw_line in simple_match.group(1).splitlines():
        tokens = _tokenize_ampl_atoms(raw_line)
        if len(tokens) >= arity + 1:
            keys.append(tuple(tokens[:arity]))
    return keys


def _validate_model_data_indices(model_text: str, dat_text: str) -> list:
    data_sets = _parse_data_sets(dat_text)
    model_set_defaults = _parse_model_set_defaults(model_text)
    safe_default_sets = _parse_model_sets_with_safe_defaults(model_text)
    set_domains = dict(data_sets)
    for set_name, values in model_set_defaults.items():
        if set_name not in set_domains and values:
            set_domains[set_name] = values

    model_params = _parse_model_param_declarations(model_text)
    issues = []

    for param_name, dims in model_params.items():
        if not dims:
            continue

        for dim in dims:
            if dim not in set_domains and dim not in safe_default_sets:
                issues.append(
                    f"{param_name}: model uses set {dim}, but data.dat does not define set {dim}."
                )

        keys = _parse_data_param_keys(dat_text, param_name, len(dims))
        if not keys:
            continue
        for key_tuple in keys:
            if len(key_tuple) != len(dims):
                issues.append(
                    f"{param_name}: key {key_tuple} has arity {len(key_tuple)}, expected {len(dims)}."
                )
                continue
            for axis, (key, dim) in enumerate(zip(key_tuple, dims), start=1):
                allowed_values = set_domains.get(dim)
                if not allowed_values:
                    continue
                if str(key) not in {str(value) for value in allowed_values}:
                    axis_text = "" if len(dims) == 1 else f" on axis {axis}"
                    issues.append(
                        f"{param_name}: index {key}{axis_text} is not in set {dim}."
                    )
                    break
    return issues


def _write_index_validation_solution(log_dir: str, solution_file: str, issues: list) -> str:
    return _write_validation_solution(
        log_dir,
        solution_file,
        issues,
        label="PARAM-INDEX-MISMATCH",
        summary=(
            "AMPL solve skipped because data.dat parameter keys do not match the symbolic "
            "set labels declared by model.mod."
        ),
    )

def parse_ampl_solution(solution_path):
    """
    Parse AMPL solution file to determine status and extract relevant information.
    """
    try:
        with open(solution_path, 'r', encoding="utf-8") as f:
            raw_content = f.read()
    except FileNotFoundError:
        return _solution_result(
            "error",
            error_message=f"Solution file {solution_path} not found.",
            error_type="Runtime",
            runtime=1,
        )

    variables = _parse_ampl_variables(raw_content)
    content = raw_content.lower()
    if "param-index-mismatch" in content or "data-set-label-mismatch" in content:
        return _solution_result(
            "PARAM-INDEX-MISMATCH",
            variables=variables,
            error_message=raw_content,
            error_type="DataValidation",
            compile=1,
        )

    if "model_validation_error" in content:
        return _solution_result(
            "syntax_error",
            variables=variables,
            error_message=raw_content,
            error_type="Compilation",
            compile=1,
        )

    solve_result_match = re.search(r"(?im)^\s*solve_result\s*[:=]?\s*([^\r\n]+)", raw_content)
    solve_result = solve_result_match.group(1).strip() if solve_result_match else None
    solve_result_lower = (solve_result or "").lower()

    solve_message_match = re.search(r"(?im)^\s*solve_message\s*[:=]?\s*([^\r\n]*)", raw_content)
    solve_message = solve_message_match.group(1).strip() if solve_message_match else ""

    objective_match = re.search(
        rf"(?im)^\s*objective(?:_value|\s+value)?\s*[:=]?\s*({_NUMBER_RE})\b",
        raw_content,
    ) or re.search(
        rf"(?i)\bobjective(?:_value|\s+value)?\s*[:=]?\s*({_NUMBER_RE})\b",
        raw_content,
    )
    objective_value = _parse_float(objective_match.group(1)) if objective_match else None
    objective_name_match = re.search(r"(?im)^\s*objective_name\s*[:=]?\s*([^\r\n]+)", raw_content)
    objective_name = objective_name_match.group(1).strip() if objective_name_match else None

    if "license" in content and "expired" in content:
        return _solution_result(
            "license_error",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message="AMPL license has expired. Please renew the license.",
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if (
        "syntax error" in content
        or "expected number" in content
        or "no variables declared" in content
        or "not a param" in content
    ):
        return _solution_result(
            "syntax_error",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Compilation",
            compile=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if any(token in solve_result_lower for token in ("infeasible", "no feasible")) or (
        not solve_result and ("infeasible" in content or " no feasible" in content)
    ):
        return _solution_result(
            "infeasible",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if "unbounded" in solve_result_lower or (not solve_result and "unbounded" in content):
        return _solution_result(
            "unbounded",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if any(token in solve_result_lower for token in ("limit", "timelimit", "time limit", "iteration")) or (
        not solve_result and any(token in content for token in ("limit", "timelimit", "time limit", "iteration limit"))
    ):
        return _solution_result(
            "limit",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if any(token in solve_result_lower for token in ("failure", "failed")) or (
        not solve_result and any(token in content for token in ("failure", "failed"))
    ):
        return _solution_result(
            "failure",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if any(token in solve_result_lower for token in ("error", "exception", "solver error")):
        return _solution_result(
            "error",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if solve_result_lower in {"solved", "optimal"} or solve_result_lower.startswith("solved"):
        if objective_value is None:
            return _solution_result(
                "unknown",
                objective_value=None,
                objective_name=objective_name,
                variables=variables,
                error_message="Missing objective value in AMPL solution output.\n\n" + raw_content,
                error_type="Runtime",
                runtime=1,
                solve_result=solve_result,
                solve_message=solve_message,
            )
        return _solution_result(
            "optimal",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if "error" in content or "exception" in content:
        return _solution_result(
            "error",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message=raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=solve_result,
            solve_message=solve_message,
        )

    if not solve_result:
        return _solution_result(
            "unknown",
            objective_value=objective_value,
            objective_name=objective_name,
            variables=variables,
            error_message="Missing solve_result in AMPL solution output.\n\n" + raw_content,
            error_type="Runtime",
            runtime=1,
            solve_result=None,
            solve_message=solve_message,
        )

    return _solution_result(
        "unknown",
        objective_value=objective_value,
        objective_name=objective_name,
        variables=variables,
        error_message=raw_content,
        error_type="Runtime",
        runtime=1,
        solve_result=solve_result,
        solve_message=solve_message,
    )

def solve_ampl(log_dir, model_file='model.mod', data_file='data.dat', solution_file='ampl_solution.txt'):
    ampl_exec = os.path.join(log_dir, 'execute_ampl.py')
    ampl_code = textwrap.dedent(f"""\
    #!/usr/bin/env python
    # -*- coding: utf-8 -*-
    from amplpy import AMPL
    import sys

    def _safe_text(value):
        return "" if value is None else str(value)

    def _get_current_objective(ampl):
        try:
            objective = ampl.get_current_objective()
            if objective is not None:
                return objective
        except Exception:
            pass
        try:
            objectives = ampl.getObjectives()
            for objective_tuple in objectives:
                return objectives[objective_tuple[0]]
        except Exception:
            pass
        return None

    def _get_solve_result(ampl):
        try:
            return _safe_text(ampl.solve_result)
        except Exception:
            pass
        try:
            return _safe_text(ampl.get_value("solve_result"))
        except Exception:
            return ""

    def _get_solve_message(ampl, objective):
        try:
            return _safe_text(ampl.get_value("solve_message"))
        except Exception:
            pass
        if objective is not None:
            try:
                return _safe_text(objective.message())
            except Exception:
                pass
        return ""

    def _is_solved_result(solve_result):
        normalized = _safe_text(solve_result).strip().lower()
        return normalized in {{"solved", "optimal"}} or normalized.startswith("solved")

    ampl = AMPL()
    ampl.reset()
    ampl.set_option('reset_initial_guesses', True)
    ampl.set_option('send_statuses', False)
    ampl.read('{model_file}')
    ampl.read_data('{data_file}')
    ampl.set_option('solver', 'gurobi')
    try:
        ampl.solve()
        solve_result = _get_solve_result(ampl)
        objective = _get_current_objective(ampl)
        solve_message = _get_solve_message(ampl, objective)

        print(f"solve_result: {{solve_result}}")
        print(f"solve_message: {{solve_message}}")

        if objective is None:
            print("objective_error: no AMPL objective found", file=sys.stderr)
        else:
            try:
                print(f"objective_name: {{objective.name()}}")
            except Exception:
                pass
            try:
                print(f"objective {{objective.value()}}")
            except Exception as objective_error:
                print("objective_error:", str(objective_error), file=sys.stderr)

        if _is_solved_result(solve_result):
            print("optimal solution")

        variables = ampl.getVariables()
        result_str = ""
        for var_tuple in variables:
            var_name = var_tuple[0]
            var = variables[var_name]
            result_str += f"Variable: {{var_name}}\\n"
            try:
                values = var.getValues()
                result_str += values.toString() + "\\n\\n"
            except Exception as _:
                try:
                    result_str += str(var.value()) + "\\n\\n"
                except Exception as __:
                    pass
        print(result_str)
    except Exception as e:
        print("Error:", str(e), file=sys.stderr)
        sys.exit(1)
    """)
    with open(ampl_exec, 'w', encoding="utf-8") as f:
        f.write(ampl_code)

    result_file_path = os.path.join(log_dir, solution_file)
    try:
        ar = subprocess.run(
            [sys.executable, 'execute_ampl.py'],
            capture_output=True, text=True,
            timeout=1800, cwd=log_dir
        )
        raw_ampl = ar.stdout or ""
        if ar.stderr:
            if raw_ampl and not raw_ampl.endswith("\n"):
                raw_ampl += "\n"
            raw_ampl += "STDERR:\n" + ar.stderr
        if ar.returncode != 0 and not ar.stderr:
            if raw_ampl and not raw_ampl.endswith("\n"):
                raw_ampl += "\n"
            raw_ampl += f"Error: AMPL subprocess exited with return code {ar.returncode}."
    except subprocess.TimeoutExpired:
        raw_ampl = "Error: AMPL script execution timed out."
    except Exception as e:
        raw_ampl = f"AMPL execution failed: {e}"

    with open(result_file_path, "w", encoding="utf-8") as result_file:
        result_file.write(raw_ampl)

    return result_file_path

def generate_ampl_files(input_dir, model, log_dir, use_logprobs=False, run_number=None, refinement=False, max_refine=1):
    # Load targets prepared by backend
    target = _load_targets(input_dir)

    # Always use user-supplied data for solving
    dat_file_path = _select_data_for_solve(input_dir, log_dir)
    ampl_snippet = _safe_read(os.path.join(input_dir, "data.dat"), "").strip()

    instruction = _read_prompt("ampl_instruction.txt")
    guideline  = _read_prompt("ampl_guideline.txt")
    ampl_refine_template = _read_prompt(
        "ampl_refinement_prompt.txt",
        "Refine the AMPL model based on this error:\n{ERROR_MESSAGE}\n"
        "Return only the model section."
    )

    description_target = target.get("description", "")
    objective_target = target.get("objective", "")
    constraints_target = target.get("constraints", [])
    parameters_target = target.get("parameter", [])


    initial_prompt = (
        f"Instructions:\n{instruction}\n\n"
        f"Ampl Guideline:\n{guideline}\n\n"
        f"Problem Description:\n{description_target}\n\n"
        f"Parameters:\n{json.dumps(parameters_target, indent=2)}\n\n"
        f"Objective:\n{objective_target}\n\n"
        f"Constraints:\n{json.dumps(constraints_target, indent=2)}\n\n"
        f"Run Number: {run_number}\n\n"
        "Generate only the AMPL model file (.mod). "
        "Output raw AMPL code. No data section."
    )
    if ampl_snippet:
        initial_prompt += (
                "\n\nREAD-ONLY DATA CONTEXT: Generate a fully-functional AMPL model (.mod) **and** matching data file (.dat) for the optimization problem. (do not reprint; do not generate a .dat):\n"
                + ampl_snippet[:4000]  # guard size if large
        )

    llm = get_llm(model)

    messages = []
    conversation_log = []
    llm_call_count = 0

    def send_message(prompt):
        nonlocal llm_call_count
        conversation_log.append({"role": "user", "content": prompt})
        messages.append(HumanMessage(content=prompt))
        # content = llm_call(llm, messages, use_logprobs=use_logprobs, log_dir=log_dir, use_thinking=True)
        content = llm_call(llm, messages, use_logprobs=use_logprobs, log_dir=log_dir)
        llm_call_count += 1
        conversation_log.append({"role": "assistant", "content": content})
        messages.append(AIMessage(content=content))
        return content

    # Initial model generation
    generated_code = send_message(initial_prompt)

    model_part_only = generated_code.split("---DATA---")[0].replace("---MODEL---", "").strip()
    model_part_only = clean_code(model_part_only, is_model=True)

    mod_file_path = os.path.join(log_dir, "model.mod")
    os.makedirs(os.path.dirname(mod_file_path), exist_ok=True)
    validation_issues = _write_validated_model(
        mod_file_path,
        model_part_only,
        invalid_path=os.path.join(log_dir, "model-invalid_attempt_0.mod"),
    )

    if validation_issues:
        solution_result = _write_validation_solution(log_dir, "initial_solution.txt", validation_issues)
    else:
        repaired_dat_text = _repair_data_for_generated_model(
            input_dir=input_dir,
            dat_file_path=dat_file_path,
            target=target,
            model_text=model_part_only,
        )
        if repaired_dat_text:
            ampl_snippet = repaired_dat_text.strip()

        index_issues = _validate_model_data_indices(model_part_only, _safe_read(dat_file_path, ""))
        if index_issues:
            solution_result = _write_index_validation_solution(log_dir, "initial_solution.txt", index_issues)
        else:
            # Solve using the selected user data
            solution_result = solve_ampl(log_dir, model_file='model.mod', data_file=os.path.basename(dat_file_path), solution_file='initial_solution.txt')
    initial_solution = parse_ampl_solution(solution_result)
    final_solution_path = solution_result
    refinement_attempts = 0


    if refinement and _solution_needs_refinement(initial_solution):
        current_solution = initial_solution
        for attempt in range(1, max_refine + 1):
            refinement_attempts = attempt
            with open(solution_result, 'r', encoding="utf-8") as f:
                error_message = f.read()
            refinement_reasons = _solution_refinement_reasons(current_solution)
            refinement_reason_text = "\n".join(f"- {reason}" for reason in refinement_reasons)
            if not refinement_reason_text:
                refinement_reason_text = "- solver status not solved"
            error_message_with_reason = (
                "REFINEMENT REASON:\n"
                f"{refinement_reason_text}\n\n"
                "AMPL OUTPUT:\n"
                f"{error_message}"
            )

            refine_prompt = ampl_refine_template.format(
                PREVIOUS_MODEL=model_part_only,
                ERROR_MESSAGE=error_message_with_reason,
                ATTEMPT=attempt,
                AMPL_GUIDELINE_GIST=guideline,
                DESCRIPTION=description_target,
                PARAMETERS=json.dumps(parameters_target, indent=2),
                OBJECTIVE=objective_target,
                CONSTRAINTS=json.dumps(constraints_target, indent=2),
                REFINEMENT_REASON=refinement_reason_text,
            )
            if ampl_snippet:
                refine_prompt += (
                        "\n\nREAD-ONLY DATA CONTEXT (do not reprint; do not generate a .dat):\n"
                        + ampl_snippet[:4000]  # guard size if large
                )

            generated_code = send_message(refine_prompt)
            corrected_model = generated_code.split("---DATA---")[0].replace("---MODEL---", "").strip()
            corrected_model = clean_code(corrected_model, is_model=True)

            refine_mod_path = os.path.join(log_dir, f'model-refinement_attempt_{attempt}.mod')
            validation_issues = _write_validated_model(
                refine_mod_path,
                corrected_model,
                invalid_path=os.path.join(log_dir, f"model-invalid_attempt_{attempt}.mod"),
            )
            if validation_issues:
                refine_solution_path = _write_validation_solution(
                    log_dir,
                    f'refinement_solution_attempt_{attempt}.txt',
                    validation_issues,
                )
                refine_solution = parse_ampl_solution(refine_solution_path)
                final_solution_path = refine_solution_path
                solution_result = refine_solution_path
                current_solution = refine_solution
                model_part_only = corrected_model
                continue

            with open(mod_file_path, "w", encoding="utf-8") as f:
                f.write(corrected_model)

            repaired_dat_text = _repair_data_for_generated_model(
                input_dir=input_dir,
                dat_file_path=dat_file_path,
                target=target,
                model_text=corrected_model,
            )
            if repaired_dat_text:
                ampl_snippet = repaired_dat_text.strip()

            index_issues = _validate_model_data_indices(corrected_model, _safe_read(dat_file_path, ""))
            if index_issues:
                refine_solution_path = _write_index_validation_solution(
                    log_dir,
                    f'refinement_solution_attempt_{attempt}.txt',
                    index_issues,
                )
            else:
                refine_solution_path = solve_ampl(
                    log_dir,
                    model_file=os.path.basename(refine_mod_path),
                    data_file=os.path.basename(dat_file_path),
                    solution_file=f'refinement_solution_attempt_{attempt}.txt'
                )
            refine_solution = parse_ampl_solution(refine_solution_path)
            final_solution_path = refine_solution_path

            if not _solution_needs_refinement(refine_solution):
                break
            solution_result = refine_solution_path
            current_solution = refine_solution
            model_part_only = corrected_model  # carry forward best-known model

    final_solution_file = os.path.join(log_dir, 'final_solution.txt')
    with open(final_solution_path, 'r', encoding="utf-8") as src, open(final_solution_file, 'w', encoding="utf-8") as dst:
        dst.write(src.read())

    with open(os.path.join(log_dir, "conversation_log.json"), "w", encoding="utf-8") as f:
        json.dump(conversation_log, f, indent=2)

    print(f"Number of LLM calls: {llm_call_count}")

    return mod_file_path, dat_file_path, final_solution_file, refinement_attempts, llm_call_count

def main():
    parser = argparse.ArgumentParser(
        description="Generate AMPL model and solve using user data."
    )
    parser.add_argument("--input_dir", required=True, help="Path to the problem instance directory")
    parser.add_argument("--model", default="gpt-4-1106-preview", help="Model name")
    parser.add_argument("--logprob", action="store_true", help="Turn on log probability output")
    parser.add_argument("--logs", default=None, help="Directory to save output logs")
    parser.add_argument("--refinement", action="store_true", help="Turn on refinement loop")
    parser.add_argument("--max_refine", type=int, default=1, help="Maximum number of refinement attempts")
    args = parser.parse_args()

    log_dir = args.logs or os.path.join("logs", f"log_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(log_dir, exist_ok=True)

    mod_path, dat_path, final_solution_path, refinement_attempts, llm_call_count = generate_ampl_files(
        args.input_dir, args.model, log_dir, args.logprob, run_number=1,
        refinement=args.refinement, max_refine=args.max_refine
    )

    print("AMPL files generated:")
    print("Model file:", mod_path)
    print("Data file used for solve:", dat_path)
    print("Final solution file:", final_solution_path)
    print("Refinement attempts:", refinement_attempts)
    print("LLM calls:", llm_call_count)

if __name__ == "__main__":
    main()
