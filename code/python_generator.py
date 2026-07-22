import json
import os
import subprocess
import shutil
import time
import argparse
import re
import sys
from llm_utils import get_llm, llm_call
from langchain_core.messages import HumanMessage, AIMessage

PROMPT_DIR = os.getenv("EXEOS_PROMPT_DIR", "prompt")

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


def _safe_read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _first_present(mapping, *keys, default=None):
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        if key not in mapping:
            continue
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return default


def _as_list(value):
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _normalize_structured_problem(raw, fallback_description=""):
    raw = raw if isinstance(raw, dict) else {}
    return {
        "description": str(
            _first_present(raw, "description", "problem_description", default=fallback_description) or ""
        ),
        "sets": _as_list(_first_present(raw, "sets", "set", default=[])),
        "parameter": _as_list(_first_present(raw, "parameter", "parameters", default=[])),
        "variables": _as_list(
            _first_present(raw, "variables", "variable", "decision_variables", default=[])
        ),
        "objective": _first_present(raw, "objective", "objectives", default=""),
        "constraints": _as_list(_first_present(raw, "constraints", "constraint", default=[])),
    }


def _load_current_structured_problem(input_dir):
    desc_text = _safe_read(os.path.join(input_dir, "description.txt"), "")

    structured_path = os.path.join(input_dir, "structured_description.json")
    structured = _safe_read_json(structured_path)
    if isinstance(structured, dict):
        return _normalize_structured_problem(structured, fallback_description=desc_text)

    input_targets_path = os.path.join(input_dir, "input_targets.json")
    input_targets = _safe_read_json(input_targets_path)
    if isinstance(input_targets, dict):
        return _normalize_structured_problem(input_targets, fallback_description=desc_text)

    return _normalize_structured_problem({"description": desc_text}, fallback_description=desc_text)


def _maybe_structure(input_dir, model, log_dir, use_structuring):
    it_path = os.path.join(input_dir, "input_targets.json")
    desc_path = os.path.join(input_dir, "description.txt")

    if use_structuring:
        struct_log = os.path.join(log_dir, "struct")
        os.makedirs(struct_log, exist_ok=True)
        data_path = os.path.join(input_dir, "data.json")
        subprocess.run(
            [sys.executable, "nl_to_structured.py",
             "--description", desc_path,
             "--data", data_path,
             "--model", model,
             "--logs", struct_log],
            check=True,
            cwd="."
        )
        out_json = os.path.join(struct_log, "structured_description.json")
        with open(out_json, "r", encoding="utf-8") as f:
            s = json.load(f)
        targets = _normalize_structured_problem(s, fallback_description=_safe_read(desc_path, ""))
        with open(it_path, "w", encoding="utf-8") as f:
            json.dump(targets, f, indent=2)
        with open(os.path.join(input_dir, "structured_description.json"), "w", encoding="utf-8") as f:
            json.dump(targets, f, indent=2)
        return targets

    return _load_current_structured_problem(input_dir)

def clean_code(code):
    code = re.sub(r'```python\s*\n|```(?:\s*\n|$)', '', code)
    lines = code.splitlines()
    cleaned_lines = [line.rstrip() for line in lines if line.strip()]
    return '\n'.join(cleaned_lines)


def _fill_prompt_template(template, replacements):
    text = template
    for key, value in replacements.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def _format_prompt_value(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2)


def _structured_problem_prompt_sections(target):
    return (
        f"Problem Description:\n{target.get('description', '')}\n\n"
        f"Sets:\n{_format_prompt_value(target.get('sets', []))}\n\n"
        f"Parameters:\n{_format_prompt_value(target.get('parameter', []))}\n\n"
        f"Variables:\n{_format_prompt_value(target.get('variables', []))}\n\n"
        f"Objective:\n{_format_prompt_value(target.get('objective', ''))}\n\n"
        f"Constraints:\n{_format_prompt_value(target.get('constraints', []))}"
    )


def build_python_generation_prompt(target, data_context_text="", instruction="", guidelines="", example=""):
    prompt = (
        f"Instructions:\n{instruction}\n\n"
        f"Gurobi Guidelines:\n{guidelines}\n\n"
        f"Example Gurobi Code:\n{example}\n\n"
        "CURRENT STRUCTURED PROBLEM (source of truth for the Python model):\n"
        f"{_structured_problem_prompt_sections(target)}\n\n"
        "Generate a complete Python script using the Gurobi Python API to formulate and solve the optimization problem. "
        "Output only the raw Python code without code fences. "
        "The script must load data from 'input.json', define the model, variables, objective, constraints, optimize, "
        "print results as 'Optimal Objective Value: <value>' and '<var_name>: <value>' lines, and export an MPS file."
    )
    if data_context_text:
        prompt += (
            "\n\nREAD-ONLY DATA CONTEXT (do not reprint; do not generate a .json):\n"
            + data_context_text[:4000]
        )
    return prompt


def _solution_needs_refinement(solution):
    return (solution or {}).get("status") in {
        "error",
        "syntax_error",
        "unknown",
        "infeasible",
        "unbounded",
        "limit",
        "license_error",
        "invalid",
    }


def parse_solution(output_text, error_text):
    solution = {
        "status": "unknown",
        "objective_value": None,
        "variables": None,
        "error_message": "",
        "error_type": "None",
        "runtime": 0,
        "compile": 0
    }

    combined = f"{output_text}\n{error_text}".lower()

    if "syntaxerror" in error_text.lower():
        solution["status"] = "syntax_error"
        solution["error_message"] = error_text
        solution["error_type"] = "Compilation"
        solution["compile"] = 1
        return solution

    if "license" in combined and ("error" in combined or "expired" in combined):
        solution["status"] = "license_error"
        solution["error_message"] = output_text or error_text
        solution["error_type"] = "Runtime"
        solution["runtime"] = 1
        return solution

    if "infeasible" in combined or "no feasible solution" in combined:
        solution["status"] = "infeasible"
        solution["error_message"] = output_text or error_text
        solution["error_type"] = "Runtime"
        solution["runtime"] = 1
        return solution

    if "unbounded" in combined:
        solution["status"] = "unbounded"
        solution["error_message"] = output_text or error_text
        solution["error_type"] = "Runtime"
        solution["runtime"] = 1
        return solution

    if "time limit" in combined or "timelimit" in combined or "iteration limit" in combined:
        solution["status"] = "limit"
        solution["error_message"] = output_text or error_text
        solution["error_type"] = "Runtime"
        solution["runtime"] = 1
        return solution

    if error_text:
        solution["status"] = "error"
        solution["error_message"] = error_text
        solution["error_type"] = "Runtime"
        solution["runtime"] = 1
        return solution

    lines = output_text.strip().split("\n")
    for i, line in enumerate(lines):
        if line.startswith("Optimal Objective Value:"):
            try:
                solution["status"] = "optimal"
                solution["objective_value"] = float(line.split(":", 1)[1].strip())
                solution["variables"] = {}
                for var_line in lines[i + 1:]:
                    var_line = var_line.strip()
                    if var_line and ":" in var_line:
                        parts = var_line.rsplit(":", 1)
                        var_name = parts[0].strip()
                        var_value = float(parts[1].strip())
                        solution["variables"][var_name] = var_value
                break
            except (ValueError, IndexError):
                solution["status"] = "error"
                solution["error_message"] = "Failed to parse objective or variable values"
                solution["error_type"] = "Runtime"
                solution["runtime"] = 1
    if solution["status"] == "unknown" and output_text.strip():
        solution["error_message"] = "Python/Gurobi script finished without a parseable optimal solution.\n\n" + output_text
        solution["error_type"] = "Runtime"
        solution["runtime"] = 1

    return solution


def _canonical_variable_symbol(value):
    text = str(value or "").strip()
    text = re.sub(r"\\var\{([^}]+)\}", r"\1", text)
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", text)
    return match.group(0).lower() if match else ""


def _structured_variable_symbol(item):
    if isinstance(item, dict):
        value = _first_present(
            item,
            "symbol",
            "name",
            "variable",
            "variable_name",
            "decision_variable",
            default="",
        )
    else:
        value = item
    text = str(value or "").strip()
    match = re.search(r"[A-Za-z_][A-Za-z0-9_]*", text)
    return match.group(0) if match else text


def _required_variable_symbols(target):
    variables = _as_list(_first_present(target, "variables", "variable", "decision_variables", default=[]))
    symbols = []
    for item in variables:
        symbol = _structured_variable_symbol(item)
        if symbol:
            symbols.append(symbol)
    return symbols


def _solution_claims_success(solution):
    status = str((solution or {}).get("status") or "").strip().lower()
    solve_result = str((solution or {}).get("solve_result") or "").strip().lower()
    return status in {"optimal", "solved", "feasible"} or solve_result in {"optimal", "solved"}


def _observed_python_variable_symbols(solution, generated_code=""):
    observed = set()

    variables = (solution or {}).get("variables")
    if isinstance(variables, dict):
        for name, value in variables.items():
            observed.add(_canonical_variable_symbol(name))
            if isinstance(value, dict):
                observed.add(_canonical_variable_symbol(name))

    code = generated_code or ""
    for match in re.finditer(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*model\.addVar(?:s)?\s*\(", code, re.MULTILINE):
        observed.add(_canonical_variable_symbol(match.group(1)))

    for match in re.finditer(r"model\.addVar(?:s)?\s*\((.*?)\)", code, re.DOTALL):
        body = match.group(1)
        name_match = re.search(r"\bname\s*=\s*([\"'])(.*?)\1", body, re.DOTALL)
        if name_match:
            observed.add(_canonical_variable_symbol(name_match.group(2)))

    return {name for name in observed if name}


def validate_python_model_completeness(solution, structured_problem, generated_code=""):
    if not _solution_claims_success(solution):
        return solution

    required_symbols = _required_variable_symbols(structured_problem)
    if not required_symbols:
        return solution

    observed_symbols = _observed_python_variable_symbols(solution, generated_code=generated_code)
    if not observed_symbols:
        return solution

    missing = [
        symbol
        for symbol in required_symbols
        if _canonical_variable_symbol(symbol) not in observed_symbols
    ]
    if not missing:
        return solution

    invalid = dict(solution or {})
    if invalid.get("objective_value") is not None:
        invalid["stale_objective_value"] = invalid.get("objective_value")
    if invalid.get("variables") is not None:
        invalid["stale_variables"] = invalid.get("variables")
    invalid.update(
        {
            "status": "invalid",
            "objective_value": None,
            "variables": None,
            "error_type": "PYTHON_MODEL_MISMATCH",
            "error_message": (
                "Python solution does not contain required variables from current structured problem: "
                + ", ".join(missing)
            ),
        }
    )
    return invalid


def _clear_stale_python_outputs(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    for name in ("generated_code.py", "solution.json", "conversation_log.json", "current_problem_context.json"):
        path = os.path.join(log_dir, name)
        if os.path.exists(path) and os.path.isfile(path):
            os.remove(path)
    for filename in os.listdir(log_dir):
        if re.fullmatch(r"generated_code_attempt_\d+\.py", filename):
            os.remove(os.path.join(log_dir, filename))


def _write_current_problem_context(input_dir, log_dir, target, data):
    context = {
        "description": target.get("description", ""),
        "sets": target.get("sets", []),
        "parameters": target.get("parameter", []),
        "variables": target.get("variables", []),
        "objective": target.get("objective", ""),
        "constraints": target.get("constraints", []),
        "data": data,
    }
    for path in (
        os.path.join(input_dir, "current_problem_context.json"),
        os.path.join(log_dir, "current_problem_context.json"),
    ):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(context, f, indent=2)
    return context


def generate_gurobi_code(input_dir, model, log_dir, use_logprobs, run_number=None, refinement=False, max_refine=1, structure=False):
    target = _maybe_structure(input_dir, model, log_dir, use_structuring=structure)
    _clear_stale_python_outputs(log_dir)

    with open(os.path.join(input_dir, "data.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    py_snippet = _safe_read(os.path.join(input_dir, "data.json"), "").strip()
    _write_current_problem_context(input_dir, log_dir, target, data)

    guidelines  = _read_prompt("gurobi_guidelines.txt", "")
    instruction = _read_prompt(
        "gurobi_instruction.txt",
        "Write a complete Python script using Gurobi. Load JSON from 'input.json'. "
        "Build model, variables, objective, constraints. Optimize. "
        "Print 'Optimal Objective Value: <value>' then one '<var>: <value>' per line."
    )
    example     = _read_prompt("example.txt", "# Example omitted.")
    refine_tmpl = _read_prompt(
        "Python_refinement_prompt.txt",
        "The Python optimization script failed.\n\n"
        "Problem description:\n{DESCRIPTION}\n\n"
        "Parameters:\n{PARAMETERS}\n\n"
        "Objective:\n{OBJECTIVE}\n\n"
        "Constraints:\n{CONSTRAINTS}\n\n"
        "Previous model:\n{PREVIOUS_MODEL}\n\n"
        "Error log:\n{ERROR_MESSAGE}\n\n"
        "Attempt {ATTEMPT}\n\n"
        "{GUIDELINE}\n"
    )

    description_target = target.get("description", "")
    objective_target = target.get("objective", "")
    constraints_target = target.get("constraints", [])
    parameters_target = target.get("parameter", [])

    initial_prompt = build_python_generation_prompt(
        target,
        data_context_text=py_snippet,
        instruction=instruction,
        guidelines=guidelines,
        example=example,
    )

    llm = get_llm(model)
    messages = []
    conversation_log = []
    llm_call_count = 0

    def send_message(prompt):
        nonlocal llm_call_count, conversation_log
        conversation_log.append({"role": "user", "content": prompt})
        messages.append(HumanMessage(content=prompt))
        # content = llm_call(llm, messages, use_logprobs=use_logprobs, log_dir=log_dir,use_thinking=True)
        content = llm_call(llm, messages, use_logprobs=use_logprobs, log_dir=log_dir)
        llm_call_count += 1
        conversation_log.append({"role": "assistant", "content": content})
        messages.append(AIMessage(content=content))
        return content

    generated_code = send_message(initial_prompt)
    generated_code = clean_code(generated_code)

    code_path = os.path.join(log_dir, "generated_code.py")
    if refinement:
        code_path = os.path.join(log_dir, "generated_code_attempt_0.py")
    with open(code_path, "w", encoding="utf-8") as f:
        f.write(generated_code)

    response_log_path = os.path.join(log_dir, f"response_log_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    with open(response_log_path, "w", encoding="utf-8") as f:
        f.write(generated_code)

    shutil.copy(os.path.join(input_dir, "data.json"), os.path.join(log_dir, "input.json"))

    solution = None
    attempt = 0
    max_attempts = max_refine if refinement else 0
    while attempt <= max_attempts:
        current_code_path = code_path if attempt == 0 else os.path.join(log_dir, f"generated_code_attempt_{attempt}.py")
        try:
            result = subprocess.run(
                [sys.executable, os.path.basename(current_code_path)],
                cwd=log_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=1800
            )
            output_text = result.stdout if result.returncode == 0 else ""
            error_text = "" if result.returncode == 0 else result.stderr
            solution = parse_solution(output_text, error_text)
            solution = validate_python_model_completeness(solution, target, generated_code=generated_code)

            if _solution_needs_refinement(solution) and refinement and attempt < max_refine:
                refine_prompt = _fill_prompt_template(
                    refine_tmpl,
                    {
                        "DESCRIPTION": description_target,
                        "PARAMETERS": json.dumps(parameters_target, indent=2),
                        "OBJECTIVE": objective_target,
                        "CONSTRAINTS": json.dumps(constraints_target, indent=2),
                        "PREVIOUS_MODEL": generated_code,
                        "ERROR_MESSAGE": solution.get("error_message") or error_text or output_text or "Unknown error",
                        "ERROR": solution.get("error_message") or error_text or output_text or "Unknown error",
                        "CODE": generated_code,
                        "ATTEMPT": attempt + 1,
                        "GUIDELINE": guidelines,
                        "Gurobi GUIDELINE": guidelines,
                    },
                )
                refine_prompt += (
                    "\n\nCURRENT STRUCTURED PROBLEM (source of truth for the Python model):\n"
                    + _structured_problem_prompt_sections(target)
                )
                if py_snippet:
                    refine_prompt += (
                        "\n\nREAD-ONLY DATA CONTEXT (do not reprint; do not generate a .json):\n"
                        + py_snippet[:4000]
                        )
                generated_code = send_message(refine_prompt)
                generated_code = clean_code(generated_code)
                new_code_path = os.path.join(log_dir, f"generated_code_attempt_{attempt + 1}.py")
                with open(new_code_path, "w", encoding="utf-8") as f:
                    f.write(generated_code)
                attempt += 1
                continue

            break
        except subprocess.TimeoutExpired:
            solution = {"status": "error", "error_message": "Execution timed out after 1800 seconds", "error_type": "Runtime", "runtime": 1}
            break
        except Exception as e:
            solution = {"status": "error", "error_message": str(e), "error_type": "Runtime", "runtime": 1}
            break

    solution_json_path = os.path.join(log_dir, "solution.json")
    with open(solution_json_path, "w", encoding="utf-8") as f:
        json.dump(solution, f, indent=2)

    with open(os.path.join(log_dir, "conversation_log.json"), "w", encoding="utf-8") as f:
        json.dump(conversation_log, f, indent=2)

    final_code_path = (
    os.path.join(log_dir, f"generated_code_attempt_{attempt}.py")
    if refinement
    else code_path
    )
    return final_code_path, solution_json_path, attempt, llm_call_count

    # return code_path, solution_json_path, attempt, llm_call_count

def main():
    parser = argparse.ArgumentParser(description="Generate Gurobi code and solve optimization problem")
    parser.add_argument("--input_dir", required=True, help="Path to input directory")
    parser.add_argument("--model", default="gpt-4-1106-preview", help="LLM model name")
    parser.add_argument("--log_dir", required=True, help="Directory to save logs and outputs")
    parser.add_argument("--use_logprobs", action="store_true", help="Enable log probabilities")
    parser.add_argument("--refinement", action="store_true", help="Turn on refinement loop")
    parser.add_argument("--max_refine", type=int, default=1, help="Maximum number of refinement attempts")
    parser.add_argument("--structure", action="store_true", help="First structure the NL description")
    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    code_path, solution_path, attempts, llm_calls = generate_gurobi_code(
        args.input_dir, args.model, args.log_dir, args.use_logprobs,
        refinement=args.refinement, max_refine=args.max_refine, structure=args.structure
    )
    print(f"Generated code saved to: {code_path}")
    print(f"Solution saved to: {solution_path}")
    print(f"Refinement attempts: {attempts}")
    print(f"LLM calls: {llm_calls}")

if __name__ == "__main__":
    main()
