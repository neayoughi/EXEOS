
# data_transfer.py  [LLM-only version]
import json
import os
import re
import shutil
import shlex
from typing import Any, Dict, List, Optional, Set, Tuple

from llm_utils import get_llm, llm_call
from langchain_core.messages import HumanMessage

# =========================
# LLM prompt
# =========================
# _PROMPT_TEMPLATE = """
# You will match user-provided data parameter names to symbols used in a target schema of parameters.

# ### TARGET STRUCTURE (read-only)
# {structured}

# ### USER DATA JSON (read-only; keys and shapes may not match target)
# {data_json}

# ### AMPL DATA TEMPLATE (read-only)
# {ampl_text}

# TASK

# 1) Produce a JSON object where:
#    - The top-level keys are exactly the parameter symbols from TARGET STRUCTURE.
#    - The values come from USER DATA JSON.
#    - You keep every numeric value, index shape, and ordering from USER DATA JSON.
#    - You only move data between keys when the meaning matches a symbol from TARGET STRUCTURE.

# 2) Produce an AMPL data text for the `.dat` file where:
#    - You start from the AMPL DATA TEMPLATE.
#    - You keep all numeric values, all indices, all dates, all line breaks, and the order of blocks exactly as in the template.
#    - You only change parameter and set names so they match the symbols and set names from TARGET STRUCTURE where that mapping is clear.
#    - You must not introduce new parameters, remove parameters, or change any numeric literal.
#    - You must not re-index or compress tables; every line after each parameter name must stay identical except for the renamed identifier at the beginning.

# 3) Parameters or sets that do not appear in TARGET STRUCTURE stay unchanged in both JSON and AMPL.

# OUTPUT FORMAT (strict):
# ---JSON---
# {{json here}}
# ---DAT---
# {{dat here}}
# """
_PROMPT_TEMPLATE = """
You will match user-provided data parameter names to symbols used in a target schema of parameters.

### TARGET STRUCTURE (read-only)
{structured}

### USER DATA JSON (read-only; keys and shapes may not match target)
{data_json}

### AMPL DATA TEMPLATE (read-only)
{ampl_text}

TASK

1) Produce a JSON object where:
   - The top-level keys are exactly the parameter symbols from TARGET STRUCTURE for which you can find data in USER DATA JSON.
   - The values come from USER DATA JSON.
   - You keep every numeric value, index shape, and ordering from USER DATA JSON. Do not change signs, scales, or magnitudes.
   - Preserve label/index columns from record data. For example, if records contain Product or Component labels, keep those labels with the parameter values.
   - You only move data between keys when the meaning matches a symbol from TARGET STRUCTURE.

2) Produce an AMPL data text for the `.dat` file where:
   - You start from the AMPL DATA TEMPLATE.
   - You keep all numeric values, all indices, all dates, all line breaks, and the order of blocks exactly as in the template.
   - You only change parameter and set names so they match the symbols and set names from TARGET STRUCTURE where that mapping is clear.
   - Emit explicit set declarations for label-based entity sets present in TARGET STRUCTURE or USER DATA JSON.
   - Do not replace meaningful labels such as product, component, plant, customer, or time-period names with 1..n numeric indices.
   - If a parameter declaration in the template has no corresponding symbol in TARGET STRUCTURE, you remove that entire parameter block from the AMPL output.
   - You keep set declarations even when the set name does not appear in TARGET STRUCTURE.
   - You must not introduce new parameters, remove parameters that do correspond to TARGET STRUCTURE, or change any numeric literal.
   - You must not re-index or compress tables; every line after each parameter name must stay identical except for the renamed identifier at the beginning.

3) Parameters that do not appear in TARGET STRUCTURE must be omitted from the AMPL output.
   Sets that do not appear in TARGET STRUCTURE stay unchanged in AMPL.

STRUCTURAL SIZE PARAMETERS

The TARGET STRUCTURE may contain scalar size parameters such as N, K, NumYears, NumProducts, NumPlants, etc. These may appear either as explicit scalar parameters with dimension [] or as dimension symbols used by other parameters.

You must ensure every scalar size parameter and every dimension symbol used in TARGET STRUCTURE is included in both outputs when its value is known or exactly derivable.

Rules:
1. If a dimension symbol appears as a scalar key in USER DATA JSON, copy it into normalized JSON and DAT.
2. If a dimension symbol is not explicit but can be derived from array or matrix shape, derive it exactly:
   - If P has dimension ["N"] and P has length 5, set N = 5.
   - If P has dimension ["M", "N"] and P is a 3 x 5 matrix, set M = 3 and N = 5.
3. If multiple parameters imply the same dimension, all inferred values must agree.
4. If values disagree, do not guess. Keep the data unchanged and report the conflict.
5. Add scalar declarations at the top of AMPL DAT:
   param N := 5;
   param NumYears := 3;
   param K := 3;
6. Do not change numeric values of business parameters.

OUTPUT FORMAT (strict):
---JSON---
{{json here}}
---DAT---
{{dat here}}
"""


# =========================
# IO helpers
# =========================
def _safe_read(path: str, default: str = "") -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return default

def _safe_read_json(path: str, default: Dict[str, Any]) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

# =========================
# Cleaner
# =========================
def _strip_code_fences(s: str) -> str:  # [NEW]
    s = s.strip()
    # remove common fences like ```json ... ```
    s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _extract_json_object(s: str) -> Optional[str]:  # [NEW]
    """Return the first valid top-level JSON object substring, or None."""
    start = s.find("{")
    if start == -1:
        return None
    # scan with a simple stack for braces
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = s[start : i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except Exception:
                    # keep scanning for another balanced block
                    pass
    return None

# def _clean_dat(s: str) -> str:  # [NEW]
#     """
#     Keep only AMPL-like param blocks.
#     Rules:
#       - Drop code fences, markdown, prose.
#       - Keep from first 'param ' onward.
#       - Remove leading non-param lines.
#       - Remove trailing non-; junk.
#     """
#     s = _strip_code_fences(s)
#     # If sections exist, we already isolated; else find from first 'param '
#     idx = s.lower().find("param ")
#     if idx >= 0:
#         s = s[idx:]
#     # Remove obvious markdown bullets and headings
#     lines = [ln for ln in s.splitlines() if not ln.strip().startswith(("#", "-", "*"))]
#     # Keep lines that look like AMPL param content or blank separators
#     kept = []
#     for ln in lines:
#         t = ln.strip()
#         if not t:
#             kept.append("")
#             continue
#         if t.lower().startswith("param ") or re.match(r"^\d+(\s+\S+)*;?$", t) or t.endswith(";") or ":" in t:
#             kept.append(ln)
#         # else drop
#     cleaned = "\n".join(kept).strip()
#     # Ensure it ends after the last semicolon if any
#     last_semi = cleaned.rfind(";")
#     if last_semi != -1:
#         cleaned = cleaned[: last_semi + 1]
#     return cleaned.strip()

def _clean_dat(s: str) -> str:
    """
    Keep AMPL-style set/param blocks.
    Rules:
      - Drop code fences, markdown, prose.
      - Keep from the first 'set ' or 'param ' onward.
      - Keep lines that look like AMPL set/param content.
    """
    s = _strip_code_fences(s)

    # Start from earliest occurrence of 'set ' or 'param '
    lower = s.lower()
    idx_set = lower.find("set ")
    idx_param = lower.find("param ")
    starts = [i for i in (idx_set, idx_param) if i >= 0]
    if starts:
        s = s[min(starts):]

    # Remove obvious markdown bullets and headings
    lines = [ln for ln in s.splitlines()
             if not ln.strip().startswith(("#", "-", "*"))]

    kept = []
    for ln in lines:
        t = ln.strip()
        if not t:
            kept.append("")
            continue

        # Keep set and param declarations
        if t.lower().startswith("set ") or t.lower().startswith("param "):
            kept.append(ln)
            continue

        # Keep rows that look like AMPL data or headers
        if re.match(r"^\S+(\s+\S+)*;?$", t) or ":" in t or t.endswith(";"):
            kept.append(ln)

    cleaned = "\n".join(kept).strip()

    # Truncate after last semicolon, if any
    last_semi = cleaned.rfind(";")
    if last_semi != -1:
        cleaned = cleaned[: last_semi + 1]

    return cleaned.strip()


def _split_sections(text: str) -> Tuple[str, str]:  # [NEW]
    """
    Return (json_str, dat_str) with aggressive sanitation.
    Priority: explicit markers. Fallback: best-effort extraction.
    """
    text = text.strip()
    # Fast path: explicit markers
    if "---JSON---" in text and "---DAT---" in text:
        a = text.split("---JSON---", 1)[1]
        json_part, dat_part = a.split("---DAT---", 1)
        json_part = _strip_code_fences(json_part).strip()
        dat_part = _strip_code_fences(dat_part).strip()
        # Validate JSON; if invalid, try to salvage
        try:
            json.loads(json_part)
        except Exception:
            salvaged = _extract_json_object(json_part) or ""
            json_part = salvaged
        dat_part = _clean_dat(dat_part)
        return json_part, dat_part

    # Fallback: salvage from raw
    json_part = _extract_json_object(text) or ""
    # For DAT, take content after JSON and clean
    dat_raw = text
    if json_part:
        end = text.find(json_part) + len(json_part)
        dat_raw = text[end:]
    dat_part = _clean_dat(dat_raw)
    return json_part, dat_part


# =========================
# Deterministic schema repair
# =========================
_NAME_RE = r"[A-Za-z_][A-Za-z0-9_]*"


def _structured_items(structured: Dict[str, Any], *keys: str) -> List[Dict[str, Any]]:
    if not isinstance(structured, dict):
        return []

    items: List[Dict[str, Any]] = []
    for key in keys:
        value = structured.get(key)
        if isinstance(value, list):
            items.extend(item for item in value if isinstance(item, dict))
    return items


def _target_sets(structured: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for item in _structured_items(structured, "sets", "set"):
        symbol = item.get("symbol")
        if isinstance(symbol, str) and re.fullmatch(_NAME_RE, symbol.strip()):
            out.append({"symbol": symbol.strip(), "definition": item.get("definition", "")})
    return out


def _target_parameters(structured: Dict[str, Any]) -> List[Dict[str, Any]]:
    params = _structured_items(structured, "parameter", "parameters")

    out = []
    for item in params:
        symbol = item.get("symbol")
        if not isinstance(symbol, str) or not re.fullmatch(_NAME_RE, symbol.strip()):
            continue
        dims = item.get("dimension") or []
        if not isinstance(dims, list):
            dims = []
        clean_dims = []
        for dim in dims:
            if isinstance(dim, str) and re.fullmatch(_NAME_RE, dim.strip()):
                clean_dims.append(dim.strip())
        out.append({"symbol": symbol.strip(), "dimension": clean_dims})
    return out


def _dimension_symbols(params: List[Dict[str, Any]]) -> List[str]:
    seen: Set[str] = set()
    dims: List[str] = []
    for param in params:
        for dim in param.get("dimension", []):
            if dim not in seen:
                seen.add(dim)
                dims.append(dim)
    return dims


def _is_scalar(value: Any) -> bool:
    return not isinstance(value, (list, dict))


def _is_int_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, float):
        return value.is_integer() and value >= 0
    return False


def _as_size(value: Any) -> Optional[int]:
    if _is_int_like(value):
        return int(value)
    return None


def _numeric_index_size(keys) -> Optional[int]:
    ints = []
    for key in keys:
        try:
            s = str(key).strip()
            if not re.fullmatch(r"\d+", s):
                return None
            ints.append(int(s))
        except Exception:
            return None
    if not ints:
        return None
    unique = sorted(set(ints))
    if len(unique) != len(ints):
        return None
    if unique == list(range(1, len(unique) + 1)):
        return len(unique)
    if unique == list(range(0, len(unique))):
        return len(unique)
    return None


def _shape_of_value(value: Any) -> Tuple[Optional[List[int]], Optional[str]]:
    """
    Return a deterministic shape for list/dict data, or an error if ragged/unclear.
    Scalars have shape [].
    """
    if isinstance(value, list):
        if not value:
            return [0], "empty_list"
        child_shapes = []
        for child in value:
            child_shape, child_error = _shape_of_value(child)
            if child_error:
                return None, child_error
            child_shapes.append(child_shape or [])
        first = child_shapes[0]
        if any(shape != first for shape in child_shapes):
            return None, "ragged_list"
        return [len(value)] + first, None

    if isinstance(value, dict):
        size = _numeric_index_size(value.keys())
        if size is None:
            return None, "unclear_dict_index"
        values = list(value.values())
        if not values:
            return [0], "empty_dict"
        child_shapes = []
        for child in values:
            child_shape, child_error = _shape_of_value(child)
            if child_error:
                return None, child_error
            child_shapes.append(child_shape or [])
        first = child_shapes[0]
        if any(shape != first for shape in child_shapes):
            return None, "ragged_dict"
        return [size] + first, None

    return [], None


def _strip_dat_comments(dat_text: str) -> str:
    cleaned = []
    for line in dat_text.splitlines():
        cleaned.append(line.split("#", 1)[0])
    return "\n".join(cleaned)


def _collect_dat_bindings(dat_text: str) -> Tuple[Set[str], Set[str]]:
    no_comments = _strip_dat_comments(dat_text)
    params: Set[str] = set()
    sets: Set[str] = set()

    for match in re.finditer(rf"(?im)^\s*set\s+({_NAME_RE})\b", no_comments):
        sets.add(match.group(1))

    for match in re.finditer(rf"(?im)^\s*param\s+({_NAME_RE})\b", no_comments):
        params.add(match.group(1))

    for line in no_comments.splitlines():
        text = line.strip()
        match = re.match(r"param\s*:\s*(.*?)\s*:=", text, re.IGNORECASE)
        if not match:
            continue
        descriptor = match.group(1).strip()
        if ":" in descriptor:
            descriptor = descriptor.rsplit(":", 1)[1].strip()
        for token in re.findall(_NAME_RE, descriptor):
            params.add(token)

    return params, sets


def _extract_model_range_symbols(model_text: Optional[str]) -> Set[str]:
    if not model_text:
        return set()
    return set(
        re.findall(rf"\b(?:\d+|{_NAME_RE})\s*\.\.\s*({_NAME_RE})\b", model_text)
    )


def _format_scalar_for_ampl(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return json.dumps(value)


def _prepend_scalar_params(dat_text: str, scalars: Dict[str, Any]) -> str:
    if not scalars:
        return dat_text
    prefix = "\n".join(
        f"param {name} := {_format_scalar_for_ampl(value)};"
        for name, value in scalars.items()
    )
    body = dat_text.strip()
    return f"{prefix}\n\n{body}" if body else prefix


def _is_numeric_atom(value: Any) -> bool:
    return bool(re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", str(value).strip()))


def _format_ampl_atom(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return repr(value)
    text = str(value).strip()
    if _is_numeric_atom(text):
        return text
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", text):
        return text
    return "'" + text.replace("'", "''") + "'"


def _model_declarations(model_text: Optional[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    if not model_text:
        return [], {}

    no_comments = _strip_dat_comments(model_text)
    sets: List[str] = []
    params: Dict[str, List[str]] = {}

    for match in re.finditer(rf"(?im)^\s*set\s+({_NAME_RE})\b", no_comments):
        name = match.group(1)
        if name not in sets:
            sets.append(name)

    for match in re.finditer(
        rf"(?ims)^\s*param\s+({_NAME_RE})\s*(?:\{{([^}}]*)\}})?[^;]*(?:;|$)",
        no_comments,
    ):
        name = match.group(1)
        dim_text = match.group(2) or ""
        dims: List[str] = []
        for raw_dim in dim_text.split(","):
            raw_dim = raw_dim.strip()
            if not raw_dim:
                continue
            if " in " in raw_dim:
                raw_dim = raw_dim.rsplit(" in ", 1)[1].strip()
            dim_match = re.search(_NAME_RE, raw_dim)
            if dim_match:
                dims.append(dim_match.group(0))
        params[name] = dims

    return sets, params


def _scalar_sequence(value: Any) -> Optional[List[Any]]:
    if isinstance(value, list) and all(_is_scalar(v) for v in value):
        return value
    if isinstance(value, list) and all(isinstance(v, dict) for v in value):
        sequence: List[Any] = []
        for item in value:
            if len(item) != 1:
                return None
            only_value = next(iter(item.values()))
            if not _is_scalar(only_value):
                return None
            sequence.append(only_value)
        return sequence
    return None


def _normalize_symbol_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _symbol_aliases(symbol: str) -> Set[str]:
    normalized = _normalize_symbol_text(symbol)
    aliases = {normalized} if normalized else set()
    if normalized.endswith("s"):
        aliases.add(normalized[:-1])
    elif normalized:
        aliases.add(normalized + "s")

    if normalized.startswith("prod") or normalized.startswith("good") or normalized in {
        "p",
        "fg",
        "finishedgood",
        "finishedgoods",
        "good",
        "goods",
    }:
        aliases.update(
            {
                "prod",
                "prods",
                "product",
                "products",
                "fg",
                "finishedgood",
                "finishedgoods",
                "good",
                "goods",
            }
        )
    if normalized.startswith("comp") or normalized in {"c", "part", "parts", "material", "materials"}:
        aliases.update({"comp", "comps", "component", "components", "part", "parts", "material", "materials"})
    return aliases


def _matches_symbol(symbol: str, candidate: Any) -> bool:
    left = _symbol_aliases(symbol)
    right = _symbol_aliases(str(candidate))
    if left & right:
        return True
    for item in left:
        for other in right:
            if len(item) >= 3 and len(other) >= 3 and (
                item.startswith(other) or other.startswith(item) or item in other or other in item
            ):
                return True
    return False


def _data_value_for_symbol(data: Dict[str, Any], symbol: str) -> Any:
    if symbol in data:
        return data[symbol]

    matches = [value for key, value in data.items() if _matches_symbol(symbol, key)]
    return matches[0] if len(matches) == 1 else None


def _numeric_set_labels_from_parameter_shapes(
    data: Dict[str, Any],
    model_params: Dict[str, List[str]],
    existing_labels: Dict[str, List[Any]],
) -> Dict[str, List[Any]]:
    sizes: Dict[str, Set[int]] = {}
    for symbol, dimensions in model_params.items():
        value = _data_value_for_symbol(data, symbol)
        shape, error = _shape_of_value(value)
        if error or not shape:
            continue
        for axis, dimension in enumerate(dimensions):
            if axis < len(shape) and shape[axis] > 0:
                sizes.setdefault(dimension, set()).add(shape[axis])

    labels = dict(existing_labels)
    for dimension, candidates in sizes.items():
        if dimension not in labels and len(candidates) == 1:
            labels[dimension] = list(range(1, next(iter(candidates)) + 1))
    return labels


def _dedupe_scalars(values: List[Any]) -> List[Any]:
    seen: Set[str] = set()
    out: List[Any] = []
    for value in values:
        if not _is_scalar(value):
            continue
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def _tokenize_ampl_atoms(text: str) -> List[str]:
    try:
        return shlex.split(text.replace("\n", " "), comments=False, posix=True)
    except ValueError:
        return re.findall(r"'[^']*'|\"[^\"]*\"|\S+", text)


def _parse_dat_set_values(dat_text: str) -> Dict[str, List[Any]]:
    values: Dict[str, List[Any]] = {}
    no_comments = _strip_dat_comments(dat_text or "")
    for match in re.finditer(rf"(?ims)^\s*set\s+({_NAME_RE})\s*:=\s*(.*?);", no_comments):
        values[match.group(1)] = _tokenize_ampl_atoms(match.group(2))
    return values


def _records(value: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(value, list) and value and all(isinstance(row, dict) for row in value):
        return value
    return None


def _record_column_for_dimension(
    records: List[Dict[str, Any]],
    dimension: str,
    labels: Optional[List[Any]] = None,
    exclude: Optional[Set[str]] = None,
) -> Optional[str]:
    exclude = exclude or set()
    label_values = {str(label) for label in labels or []}
    keys = list(records[0].keys())
    best_key = None
    best_score = -1
    for key in keys:
        if key in exclude:
            continue
        values = [row.get(key) for row in records]
        if any(not _is_scalar(value) for value in values):
            continue
        score = 0
        if _matches_symbol(dimension, key):
            score += 2
        if label_values and any(str(value) in label_values for value in values):
            score += 3
        if score > best_score:
            best_key = key
            best_score = score
    return best_key if best_score > 0 else None


def _numeric_column(records: List[Dict[str, Any]], exclude: Optional[Set[str]] = None) -> Optional[str]:
    exclude = exclude or set()
    numeric_keys = []
    for key in records[0]:
        if key in exclude:
            continue
        if all(
            key in row and isinstance(row[key], (int, float)) and not isinstance(row[key], bool)
            for row in records
        ):
            numeric_keys.append(key)
    if len(numeric_keys) == 1:
        return numeric_keys[0]
    if numeric_keys:
        for key in numeric_keys:
            if re.search(r"(value|price|cost|inventory|quantity|amount|required|demand|supply|profit)", key, re.I):
                return key
    return None


def _infer_set_values_from_data(data: Dict[str, Any], symbol: str) -> Optional[List[Any]]:
    for key, value in data.items():
        if _matches_symbol(symbol, key):
            sequence = _scalar_sequence(value)
            if sequence:
                return _dedupe_scalars(sequence)

    inferred: List[Any] = []
    for value in data.values():
        records = _records(value)
        if not records:
            continue
        column = _record_column_for_dimension(records, symbol)
        if column:
            inferred.extend(row[column] for row in records if column in row and _is_scalar(row[column]))
    inferred = _dedupe_scalars(inferred)
    return inferred or None


def _label_map_for_sets(model_sets: List[str], data: Dict[str, Any], dat_text: str) -> Dict[str, List[Any]]:
    existing = _parse_dat_set_values(dat_text)
    labels: Dict[str, List[Any]] = {}
    for symbol in model_sets:
        inferred = _infer_set_values_from_data(data, symbol)
        current = existing.get(symbol)
        if inferred and any(not _is_numeric_atom(value) for value in inferred):
            labels[symbol] = inferred
        elif current:
            labels[symbol] = current
        elif inferred:
            labels[symbol] = inferred
    return labels


def _one_dimensional_values(value: Any) -> Optional[List[Any]]:
    scalars = _scalar_sequence(value)
    if scalars is not None:
        return scalars
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        return None
    numeric_keys = []
    for key in value[0]:
        if all(key in row and isinstance(row[key], (int, float)) and not isinstance(row[key], bool) for row in value):
            numeric_keys.append(key)
    if len(numeric_keys) == 1:
        return [row[numeric_keys[0]] for row in value]
    return None


def _index_values_for_dimension(
    data: Dict[str, Any],
    dimension: str,
    size: int,
    set_labels: Optional[Dict[str, List[Any]]] = None,
) -> List[Any]:
    if set_labels and dimension in set_labels and len(set_labels[dimension]) == size:
        return set_labels[dimension]

    for key, value in data.items():
        if key == dimension or _matches_symbol(dimension, key):
            values = _scalar_sequence(value)
            if values is not None and len(values) == size:
                return values
    return list(range(1, size + 1))


def _format_set_statement(symbol: str, value: Any) -> Optional[str]:
    values_list = _scalar_sequence(value)
    if values_list is None:
        return None
    values = " ".join(_format_ampl_atom(v) for v in values_list)
    return f"set {symbol} := {values};"


def _format_1d_rows(keys: List[Any], values: List[Any]) -> str:
    return "\n".join(
        f"  {_format_ampl_atom(k)} {_format_ampl_atom(v)}"
        for k, v in zip(keys, values)
    )


def _records_to_1d_map(
    value: Any,
    dimension: str,
    set_labels: Dict[str, List[Any]],
) -> Optional[Dict[str, Any]]:
    records = _records(value)
    if not records:
        return None
    label_column = _record_column_for_dimension(records, dimension, set_labels.get(dimension))
    if not label_column:
        return None
    value_column = _numeric_column(records, exclude={label_column})
    if not value_column:
        return None
    return {
        str(row[label_column]): row[value_column]
        for row in records
        if label_column in row and value_column in row and _is_scalar(row[label_column])
    }


def _format_matrix_from_records(
    symbol: str,
    dims: List[str],
    value: Any,
    data: Dict[str, Any],
    set_labels: Dict[str, List[Any]],
) -> Optional[str]:
    records = _records(value)
    if not records:
        return None

    row_labels = set_labels.get(dims[0]) or _infer_set_values_from_data(data, dims[0])
    col_labels = set_labels.get(dims[1]) or _infer_set_values_from_data(data, dims[1])
    if not row_labels or not col_labels:
        return None

    row_column = _record_column_for_dimension(records, dims[0], row_labels)
    col_column = _record_column_for_dimension(records, dims[1], col_labels, exclude={row_column} if row_column else None)
    if not row_column or not col_column or row_column == col_column:
        return None
    value_column = _numeric_column(records, exclude={row_column, col_column})
    if not value_column:
        return None

    cells: Dict[Tuple[str, str], Any] = {}
    for row in records:
        if row_column not in row or col_column not in row or value_column not in row:
            continue
        cells[(str(row[row_column]), str(row[col_column]))] = row[value_column]

    header = " ".join(_format_ampl_atom(label) for label in col_labels)
    rows = []
    for row_label in row_labels:
        values = [cells.get((str(row_label), str(col_label)), 0) for col_label in col_labels]
        rows.append(
            "  "
            + _format_ampl_atom(row_label)
            + " "
            + " ".join(_format_ampl_atom(v) for v in values)
        )
    return f"param {symbol} : {header} :=\n" + "\n".join(rows) + "\n;"


def _nested_scalar_matrix(value: Any) -> Optional[List[List[Any]]]:
    if (
        isinstance(value, list)
        and value
        and all(isinstance(row, list) for row in value)
        and all(all(_is_scalar(v) for v in row) for row in value)
    ):
        col_count = len(value[0])
        if col_count and all(len(row) == col_count for row in value):
            return value
    return None


def _transpose_matrix(matrix: List[List[Any]]) -> List[List[Any]]:
    return [list(row) for row in zip(*matrix)]


def _format_matrix_from_nested(
    symbol: str,
    dims: List[str],
    value: Any,
    data: Dict[str, Any],
    set_labels: Dict[str, List[Any]],
) -> Optional[str]:
    matrix = _nested_scalar_matrix(value)
    if not matrix:
        return None

    row_count = len(matrix)
    col_count = len(matrix[0])
    declared_rows = set_labels.get(dims[0])
    declared_cols = set_labels.get(dims[1])

    if declared_rows and declared_cols:
        if len(declared_rows) == row_count and len(declared_cols) == col_count:
            row_keys = declared_rows
            col_keys = declared_cols
            oriented = matrix
        elif len(declared_rows) == col_count and len(declared_cols) == row_count:
            row_keys = declared_rows
            col_keys = declared_cols
            oriented = _transpose_matrix(matrix)
        else:
            return None
    else:
        row_keys = _index_values_for_dimension(data, dims[0], row_count, set_labels)
        col_keys = _index_values_for_dimension(data, dims[1], col_count, set_labels)
        oriented = matrix

    header = " ".join(_format_ampl_atom(k) for k in col_keys)
    rows = "\n".join(
        "  "
        + _format_ampl_atom(row_key)
        + " "
        + " ".join(_format_ampl_atom(v) for v in row)
        for row_key, row in zip(row_keys, oriented)
    )
    return f"param {symbol} : {header} :=\n{rows}\n;"


_ZERO_DEFAULT_PARAM_NAMES = {"holdingcost", "holdingcosts", "purchasecost", "purchasecosts"}


def _default_param_statement(symbol: str, dims: List[str], set_labels: Dict[str, List[Any]]) -> Optional[str]:
    if len(dims) != 1:
        return None
    if _normalize_symbol_text(symbol) not in _ZERO_DEFAULT_PARAM_NAMES:
        return None
    labels = set_labels.get(dims[0])
    if not labels:
        return None
    rows = _format_1d_rows(labels, [0] * len(labels))
    return f"param {symbol} :=\n{rows}\n;"


def _format_param_statement(
    symbol: str,
    dims: List[str],
    value: Any,
    data: Dict[str, Any],
    set_labels: Dict[str, List[Any]],
) -> Optional[str]:
    if not dims:
        if _is_scalar(value):
            return f"param {symbol} := {_format_ampl_atom(value)};"
        return None

    if len(dims) == 1:
        labels = set_labels.get(dims[0])
        mapped_values = _records_to_1d_map(value, dims[0], set_labels)
        if mapped_values and labels:
            values = [mapped_values.get(str(label), 0) for label in labels]
            rows = _format_1d_rows(labels, values)
            return f"param {symbol} :=\n{rows}\n;"

        values_1d = _one_dimensional_values(value)
        if values_1d is None:
            if isinstance(value, dict):
                rows = "\n".join(
                    f"  {_format_ampl_atom(k)} {_format_ampl_atom(v)}"
                    for k, v in value.items()
                    if _is_scalar(v)
                )
                if rows:
                    return f"param {symbol} :=\n{rows}\n;"
            return None
        keys = _index_values_for_dimension(data, dims[0], len(values_1d), set_labels)
        rows = _format_1d_rows(keys, values_1d)
        return f"param {symbol} :=\n{rows}\n;"

    if len(dims) == 2:
        return (
            _format_matrix_from_records(symbol, dims, value, data, set_labels)
            or _format_matrix_from_nested(symbol, dims, value, data, set_labels)
        )

    return None


def _split_dat_blocks(dat_text: str) -> List[str]:
    blocks: List[str] = []
    current: List[str] = []
    for line in (dat_text or "").splitlines():
        stripped = line.strip()
        if not stripped and not current:
            continue
        current.append(line)
        if ";" in stripped:
            blocks.append("\n".join(current).strip())
            current = []
    if current:
        blocks.append("\n".join(current).strip())
    return [block for block in blocks if block]


def _dat_block_symbols(block: str) -> Set[str]:
    symbols: Set[str] = set()
    text = block.strip()
    set_match = re.match(rf"(?is)^set\s+({_NAME_RE})\b", text)
    if set_match:
        symbols.add(set_match.group(1))
        return symbols

    param_match = re.match(rf"(?is)^param\s+({_NAME_RE})\b", text)
    if param_match:
        symbols.add(param_match.group(1))
        return symbols

    table_match = re.match(r"(?is)^param\s*:\s*(.*?)\s*:=", text)
    if table_match:
        for token in re.findall(_NAME_RE, table_match.group(1)):
            symbols.add(token)
    return symbols


def _align_dat_to_model_declarations(
    data: Dict[str, Any],
    dat_text: str,
    model_text: Optional[str],
) -> Tuple[str, Dict[str, Any]]:
    model_sets, model_params = _model_declarations(model_text)
    for symbol in sorted(_extract_model_range_symbols(model_text)):
        model_params.setdefault(symbol, [])
    if not model_sets and not model_params:
        return dat_text, {"applied": False, "reason": "no_model_declarations"}

    synthesized: Dict[str, str] = {}
    set_labels = _label_map_for_sets(model_sets, data, dat_text or "")
    set_labels = _numeric_set_labels_from_parameter_shapes(data, model_params, set_labels)
    for symbol in model_sets:
        if symbol in set_labels:
            statement = _format_set_statement(symbol, set_labels[symbol])
            if statement:
                synthesized[symbol] = statement

    for symbol, dims in model_params.items():
        value = _data_value_for_symbol(data, symbol)
        if value is not None:
            statement = _format_param_statement(symbol, dims, value, data, set_labels)
            if statement:
                synthesized[symbol] = statement
        else:
            statement = _default_param_statement(symbol, dims, set_labels)
            if statement:
                synthesized[symbol] = statement

    declared_symbols = set(model_sets) | set(model_params)
    kept_set_blocks: List[str] = []
    kept_param_blocks: List[str] = []
    dropped_symbols: Set[str] = set()
    replaced_symbols: Set[str] = set()

    for block in _split_dat_blocks(dat_text):
        symbols = _dat_block_symbols(block)
        if not symbols:
            continue
        if symbols & set(synthesized):
            replaced_symbols.update(symbols & set(synthesized))
            continue
        if symbols <= declared_symbols:
            if re.match(r"(?is)^\s*set\b", block):
                kept_set_blocks.append(block)
            else:
                kept_param_blocks.append(block)
        else:
            dropped_symbols.update(symbols - declared_symbols)

    ordered_blocks: List[str] = []
    for symbol in model_sets:
        if symbol in synthesized:
            ordered_blocks.append(synthesized[symbol])
    ordered_blocks.extend(kept_set_blocks)
    for symbol in model_params:
        if symbol in synthesized:
            ordered_blocks.append(synthesized[symbol])
    ordered_blocks.extend(kept_param_blocks)

    aligned_dat = "\n\n".join(block for block in ordered_blocks if block).strip()
    report = {
        "applied": True,
        "model_sets": model_sets,
        "model_params": sorted(model_params),
        "set_labels": {key: [str(value) for value in values] for key, values in set_labels.items()},
        "synthesized_symbols": sorted(synthesized),
        "replaced_symbols": sorted(replaced_symbols),
        "dropped_undeclared_symbols": sorted(dropped_symbols),
    }
    return aligned_dat, report


def repair_data_against_schema(
    structured: Dict[str, Any],
    normalized_json: Dict[str, Any],
    dat_text: str,
    model_text: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """
    Deterministically add only structural scalar bindings required by the
    structured schema. Existing arrays/matrices/business parameters are not
    reordered or changed.
    """
    params = _target_parameters(structured)
    scalar_targets = [p["symbol"] for p in params if not p.get("dimension")]
    dimension_symbols = _dimension_symbols(params)
    model_range_symbols = sorted(_extract_model_range_symbols(model_text))
    required_symbols = list(dict.fromkeys(dimension_symbols + model_range_symbols))
    dimension_symbol_set = set(dimension_symbols)

    repaired_json = dict(normalized_json or {})
    declared_params, declared_sets = _collect_dat_bindings(dat_text or "")

    candidates: Dict[str, List[Dict[str, Any]]] = {dim: [] for dim in required_symbols}
    shape_errors: List[Dict[str, Any]] = []

    for symbol in list(dict.fromkeys(scalar_targets + model_range_symbols)):
        if symbol in repaired_json and (
            symbol in dimension_symbol_set or symbol in model_range_symbols
        ):
            size = _as_size(repaired_json[symbol])
            if size is None:
                shape_errors.append(
                    {
                        "symbol": symbol,
                        "source": symbol,
                        "reason": "dimension_scalar_is_not_nonnegative_integer",
                        "value": repaired_json[symbol],
                    }
                )
            else:
                candidates.setdefault(symbol, []).append(
                    {"source": symbol, "axis": "scalar", "value": size}
                )

    for param in params:
        symbol = param["symbol"]
        dims = param.get("dimension", [])
        if not dims or symbol not in repaired_json:
            continue
        shape, error = _shape_of_value(repaired_json[symbol])
        if error:
            shape_errors.append({"symbol": symbol, "reason": error, "dimensions": dims})
            continue
        if shape is None or len(shape) < len(dims):
            shape_errors.append(
                {
                    "symbol": symbol,
                    "reason": "shape_has_fewer_axes_than_schema",
                    "shape": shape or [],
                    "dimensions": dims,
                }
            )
            continue
        for axis, dim in enumerate(dims):
            size = shape[axis]
            if size <= 0:
                shape_errors.append(
                    {
                        "symbol": symbol,
                        "reason": "nonpositive_dimension_size",
                        "dimension": dim,
                        "value": size,
                    }
                )
                continue
            candidates.setdefault(dim, []).append(
                {"source": symbol, "axis": axis, "value": size}
            )

    inferred_values: Dict[str, int] = {}
    conflicts: List[Dict[str, Any]] = []
    for dim in required_symbols:
        values = sorted({item["value"] for item in candidates.get(dim, [])})
        if len(values) == 1:
            inferred_values[dim] = values[0]
        elif len(values) > 1:
            conflicts.append(
                {
                    "symbol": dim,
                    "values": values,
                    "sources": candidates.get(dim, []),
                }
            )

    json_added_scalars: Dict[str, Any] = {}
    for dim, value in inferred_values.items():
        if dim not in repaired_json:
            repaired_json[dim] = value
            json_added_scalars[dim] = value

    missing_values: List[Dict[str, Any]] = []
    for symbol in scalar_targets:
        if symbol not in repaired_json:
            if symbol in inferred_values:
                repaired_json[symbol] = inferred_values[symbol]
                json_added_scalars[symbol] = inferred_values[symbol]
            else:
                missing_values.append(
                    {
                        "symbol": symbol,
                        "reason": "scalar_target_missing_and_not_derivable",
                    }
                )

    scalar_values_for_dat: Dict[str, Any] = {}
    for symbol in required_symbols + scalar_targets:
        if symbol in scalar_values_for_dat:
            continue
        if symbol in repaired_json and _is_scalar(repaired_json[symbol]):
            scalar_values_for_dat[symbol] = repaired_json[symbol]

    dat_added_scalars: Dict[str, Any] = {}
    conflict_symbols = {item["symbol"] for item in conflicts}
    for symbol, value in scalar_values_for_dat.items():
        if symbol in conflict_symbols:
            continue
        if symbol not in declared_params and symbol not in declared_sets:
            dat_added_scalars[symbol] = value

    repaired_dat = _prepend_scalar_params(dat_text or "", dat_added_scalars)
    repaired_dat, model_alignment_report = _align_dat_to_model_declarations(
        repaired_json,
        repaired_dat,
        model_text,
    )
    final_params, final_sets = _collect_dat_bindings(repaired_dat)

    required_bindings = required_symbols
    unbound_symbols = [
        symbol
        for symbol in required_bindings
        if symbol not in final_params and symbol not in final_sets
    ]

    report = {
        "json_added_scalars": json_added_scalars,
        "dat_added_scalars": dat_added_scalars,
        "dimension_values_inferred_from_shape": inferred_values,
        "dimension_inference_sources": candidates,
        "conflicts": conflicts,
        "missing_values": missing_values,
        "shape_errors": shape_errors,
        "completeness": {
            "passed": not conflicts and not missing_values and not unbound_symbols,
            "unbound_dimension_symbols": unbound_symbols,
            "declared_params": sorted(final_params),
            "declared_sets": sorted(final_sets),
            "model_range_symbols": model_range_symbols,
        },
        "model_data_alignment": model_alignment_report,
    }
    return repaired_json, repaired_dat, report

# =========================
# Main (LLM-only)
# =========================
def data_transfer(input_dir: str, model_name: str = "gpt-4-1106-preview", log_dir: Optional[str] = None):
    """
    LLM-only normalization.
    Emit:
      - <input_dir>/data.json
      - <input_dir>/data.dat
      - <input_dir>/data_transfer_report.json
    """
    structured_path = os.path.join(input_dir, "structured_description.json")
    data_path       = os.path.join(input_dir, "data.json")
    ampl_txt_path   = os.path.join(input_dir, "ampl_data.txt")
    dat_out_path    = os.path.join(input_dir, "data.dat")
    report_path     = os.path.join(input_dir, "data_transfer_report.json")

    structured = _safe_read_json(structured_path, {"parameter": []})
    user_data  = _safe_read_json(data_path, {})
    ampl_text  = _safe_read(ampl_txt_path, "")

    # If the run has no structuring targets (no parameters in structured_description.json),
    # keep inputs unchanged and only ensure data.dat exists as a copy of ampl_data.txt.
    params = _target_parameters(structured)
    sets = _target_sets(structured)
    if not params and not sets:
        dat_written = False

        # Prefer an existing non-empty data.dat, otherwise copy ampl_data.txt if present.
        try:
            if os.path.exists(dat_out_path) and os.stat(dat_out_path).st_size > 0:
                dat_written = True
            elif os.path.exists(ampl_txt_path) and os.stat(ampl_txt_path).st_size > 0:
                shutil.copy(ampl_txt_path, dat_out_path)
                dat_written = True
        except Exception:
            dat_written = False

        report = {
            "llm_used": False,
            "reason": "empty_target_structure",
            "json_extracted": False,
            "json_keys": [],
            "dat_nonempty": dat_written,
            "deterministic_repair": {
                "json_added_scalars": {},
                "dat_added_scalars": {},
                "dimension_values_inferred_from_shape": {},
                "dimension_inference_sources": {},
                "conflicts": [],
                "missing_values": [],
                "shape_errors": [],
                "completeness": {
                    "passed": dat_written,
                    "unbound_dimension_symbols": [],
                    "declared_params": [],
                    "declared_sets": [],
                    "model_range_symbols": [],
                },
            },
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return

    # Build prompt
    prompt = _PROMPT_TEMPLATE.format(
        structured=json.dumps(structured, indent=2),
        data_json=json.dumps(user_data, indent=2),
        ampl_text=ampl_text[:6000]
    )

    # Call LLM
    llm = get_llm(model_name)
    llm_raw = llm_call(llm, [HumanMessage(content=prompt)], use_logprobs=False, log_dir=log_dir)

    # Clean and extract
    json_part, dat_part = _split_sections(llm_raw)
    parsed_json: Dict[str, Any] = {}

    # Parse JSON if possible
    json_ok = False
    if json_part:
        try:
            parsed_json = json.loads(json_part)
            json_ok = True
        except Exception:
            json_ok = False

    working_json = parsed_json if json_ok else user_data
    working_dat = dat_part
    if not working_dat and os.path.exists(ampl_txt_path) and os.stat(ampl_txt_path).st_size > 0:
        working_dat = ampl_text

    repaired_json, repaired_dat, repair_report = repair_data_against_schema(
        structured=structured,
        normalized_json=working_json,
        dat_text=working_dat,
    )

    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(repaired_json, f, indent=2)

    dat_written = False
    if repaired_dat:
        with open(dat_out_path, "w", encoding="utf-8") as f:
            f.write(repaired_dat)
        dat_written = True

    # Report
    report = {
        "llm_used": True,
        "json_extracted": json_ok,
        "json_keys": sorted(list(repaired_json.keys())) if repaired_json else [],
        "dat_nonempty": dat_written,
        "llm_raw_preview": llm_raw[:1000],
        "deterministic_repair": repair_report,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


# def data_transfer(input_dir: str, model_name: str = "gpt-4-1106-preview", log_dir: Optional[str] = None):
#     """
#     LLM-only normalization.
#     Emit:
#       - <input_dir>/data.json
#       - <input_dir>/data.dat
#       - <input_dir>/data_transfer_report.json
#     """
#     structured_path = os.path.join(input_dir, "structured_description.json")
#     data_path       = os.path.join(input_dir, "data.json")
#     ampl_txt_path   = os.path.join(input_dir, "ampl_data.txt")
#     dat_out_path    = os.path.join(input_dir, "data.dat")
#     report_path     = os.path.join(input_dir, "data_transfer_report.json")

#     structured = _safe_read_json(structured_path, {"parameter": []})
#     user_data  = _safe_read_json(data_path, {})
#     ampl_text  = _safe_read(ampl_txt_path, "")

#     # Build prompt
#     prompt = _PROMPT_TEMPLATE.format(
#         structured=json.dumps(structured, indent=2),
#         data_json=json.dumps(user_data, indent=2),
#         ampl_text=ampl_text[:6000]
#     )

#     # Call LLM
#     llm = get_llm(model_name)
#     llm_raw = llm_call(llm, [HumanMessage(content=prompt)], use_logprobs=False, log_dir=log_dir)

#     # Clean and extract
#     json_part, dat_part = _split_sections(llm_raw)
#     parsed_json: Dict[str, Any] = {}

#     # Parse JSON if possible
#     json_ok = False
#     if json_part:
#         try:
#             parsed_json = json.loads(json_part)
#             json_ok = True
#         except Exception:
#             json_ok = False

#     # Write outputs
#     if json_ok:
#         with open(data_path, "w", encoding="utf-8") as f:
#             json.dump(parsed_json, f, indent=2)
#     # If JSON failed, keep original data.json as-is

#     dat_written = False
#     if dat_part:
#         with open(dat_out_path, "w", encoding="utf-8") as f:
#             f.write(dat_part)
#         dat_written = True
#     elif os.path.exists(ampl_txt_path) and os.stat(ampl_txt_path).st_size > 0:
#         shutil.copy(ampl_txt_path, dat_out_path)
#         dat_written = True

#     # Report
#     report = {
#         "llm_used": True,
#         "json_extracted": json_ok,
#         "json_keys": sorted(list(parsed_json.keys())) if json_ok else [],
#         "dat_nonempty": dat_written,
#         "llm_raw_preview": llm_raw[:1000]
#     }
#     with open(report_path, "w", encoding="utf-8") as f:
#         json.dump(report, f, indent=2)
