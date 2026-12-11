"""Pure-stdlib Gemma 4 native tool formatter, recursive-descent parser, and schema checker.

Zero torch/transformers/halo dependencies so it runs identically on the Mac host (modal CLI / local pytest)
and inside Linux Modal / Halo Docker containers.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

TOOL_OPEN = "<|tool>"
TOOL_CLOSE = "<tool|>"
CALL_OPEN = "<|tool_call>"
CALL_CLOSE = "<tool_call|>"
RESPONSE_OPEN = "<|tool_response>"
RESPONSE_CLOSE = "<tool_response|>"
TOOL_QUOTE = '<|"|>'

_NUM_TOKEN_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_KNOWN_SCHEMA_TYPES = frozenset({"STRING", "INTEGER", "NUMBER", "BOOLEAN", "ARRAY", "OBJECT"})


def format_gemma_tool_value(value: Any) -> str:
    """Format a Python scalar/container into Gemma 4 native tool-call syntax."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite number in tool value: {value!r}")
        return str(value)
    if isinstance(value, list):
        return "[" + ",".join(format_gemma_tool_value(item) for item in value) + "]"
    if isinstance(value, dict):
        parts = [f"{k}:{format_gemma_tool_value(v)}" for k, v in sorted(value.items())]
        return "{" + ",".join(parts) + "}"
    clean = str(value).replace("<", "").replace("\n", " ").replace("\r", " ").strip()
    return f"{TOOL_QUOTE}{clean}{TOOL_QUOTE}"


def format_gemma_tool_declaration(
    name: str,
    description: str,
    properties: Mapping[str, Mapping[str, Any]],
    required: Sequence[str] = (),
) -> str:
    """Build one Gemma 4 native ``<|tool>declaration:...<tool|>`` string."""
    clean_desc = str(description).replace("<", "").replace("\n", " ").strip() or name
    prop_parts: list[str] = []
    for key in sorted(properties):
        spec = properties[key]
        p_desc = str(spec.get("description", key)).replace("<", "").replace("\n", " ").strip() or key
        p_type = str(spec.get("type", "STRING")).upper()
        prop_parts.append(
            f"{key}:{{description:{TOOL_QUOTE}{p_desc}{TOOL_QUOTE},type:{TOOL_QUOTE}{p_type}{TOOL_QUOTE}}}"
        )
    req_parts = ",".join(f"{TOOL_QUOTE}{r}{TOOL_QUOTE}" for r in required)
    return (
        f"{TOOL_OPEN}declaration:{name}{{description:{TOOL_QUOTE}{clean_desc}{TOOL_QUOTE},"
        f"parameters:{{properties:{{{','.join(prop_parts)}}},required:[{req_parts}],type:{TOOL_QUOTE}OBJECT{TOOL_QUOTE}}}}}"
        f"{TOOL_CLOSE}"
    )


def format_gemma_tool_call(name: str, arguments: Mapping[str, Any]) -> str:
    """Build one Gemma 4 native ``<|tool_call>call:name{...}<tool_call|>`` string."""
    arg_parts = [f"{k}:{format_gemma_tool_value(v)}" for k, v in sorted(arguments.items())]
    return f"{CALL_OPEN}call:{name}{{{','.join(arg_parts)}}}{CALL_CLOSE}"


def format_gemma_tool_response(name: str, payload: Mapping[str, Any] | str) -> str:
    """Build one Gemma 4 native ``<|tool_response>response:name{...}<tool_response|>`` string."""
    if isinstance(payload, Mapping):
        body = ",".join(f"{k}:{format_gemma_tool_value(v)}" for k, v in sorted(payload.items()))
    else:
        body = f"result:{format_gemma_tool_value(payload)}"
    return f"{RESPONSE_OPEN}response:{name}{{{body}}}{RESPONSE_CLOSE}"


class _GemmaValueParser:
    def __init__(self, text: str, *, max_depth: int = 16) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0
        self.max_depth = max_depth

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos].isspace():
            self.pos += 1

    def parse_object(self, depth: int = 0) -> dict[str, Any]:
        if depth > self.max_depth:
            raise ValueError("Exceeded maximum Gemma tool nesting depth")
        self._skip_ws()
        if self.pos >= self.n or self.text[self.pos] != "{":
            raise ValueError(f"Expected '{{' at {self.pos}")
        self.pos += 1
        out: dict[str, Any] = {}
        self._skip_ws()
        if self.pos < self.n and self.text[self.pos] == "}":
            self.pos += 1
            return out
        while True:
            self._skip_ws()
            key = self._parse_key()
            if key in out:
                raise ValueError(f"Duplicate key {key!r}")
            self._skip_ws()
            if self.pos >= self.n or self.text[self.pos] != ":":
                raise ValueError(f"Expected ':' after key {key!r} at {self.pos}")
            self.pos += 1
            out[key] = self.parse_value(depth + 1)
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.n and self.text[self.pos] == "}":
                self.pos += 1
                return out
            raise ValueError(f"Expected ',' or '}}' at {self.pos}")

    def _parse_key(self) -> str:
        if self.text.startswith(TOOL_QUOTE, self.pos):
            return self._parse_string()
        start = self.pos
        while self.pos < self.n and (self.text[self.pos].isalnum() or self.text[self.pos] in "_-."):
            self.pos += 1
        if self.pos == start:
            raise ValueError(f"Expected key at {self.pos}")
        return self.text[start : self.pos]

    def _parse_string(self) -> str:
        if not self.text.startswith(TOOL_QUOTE, self.pos):
            raise ValueError(f"Expected {TOOL_QUOTE} at {self.pos}")
        self.pos += len(TOOL_QUOTE)
        end = self.text.find(TOOL_QUOTE, self.pos)
        if end < 0:
            raise ValueError("Unterminated Gemma tool string")
        val = self.text[self.pos : end]
        self.pos = end + len(TOOL_QUOTE)
        return val

    def parse_array(self, depth: int = 0) -> list[Any]:
        if depth > self.max_depth:
            raise ValueError("Exceeded maximum Gemma tool nesting depth")
        if self.pos >= self.n or self.text[self.pos] != "[":
            raise ValueError(f"Expected '[' at {self.pos}")
        self.pos += 1
        out: list[Any] = []
        self._skip_ws()
        if self.pos < self.n and self.text[self.pos] == "]":
            self.pos += 1
            return out
        while True:
            out.append(self.parse_value(depth + 1))
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.n and self.text[self.pos] == "]":
                self.pos += 1
                return out
            raise ValueError(f"Expected ',' or ']' at {self.pos}")

    def parse_value(self, depth: int = 0) -> Any:
        if depth > self.max_depth:
            raise ValueError("Exceeded maximum Gemma tool nesting depth")
        self._skip_ws()
        if self.pos >= self.n:
            raise ValueError("Unexpected end of Gemma tool value")
        ch = self.text[self.pos]
        if self.text.startswith(TOOL_QUOTE, self.pos):
            return self._parse_string()
        if ch == "{":
            return self.parse_object(depth + 1)
        if ch == "[":
            return self.parse_array(depth + 1)
        start = self.pos
        while self.pos < self.n and self.text[self.pos] not in ",}] \t\r\n":
            self.pos += 1
        raw = self.text[start : self.pos]
        if raw == "true":
            return True
        if raw == "false":
            return False
        if raw == "null":
            return None
        if not _NUM_TOKEN_RE.fullmatch(raw):
            raise ValueError(f"Invalid literal {raw!r} at {start}")
        val: int | float = int(raw) if ("." not in raw and "e" not in raw.lower()) else float(raw)
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"Non-finite number {raw!r} at {start}")
        return val


def parse_gemma_native_call(raw_call: str) -> tuple[str, dict[str, Any]]:
    """Parse one ``<|tool_call>call:name{...}<tool_call|>`` strictly using recursive descent."""
    s = raw_call.strip()
    if not (s.startswith(CALL_OPEN) and s.endswith(CALL_CLOSE)):
        raise ValueError(f"Not a Gemma native tool call envelope: {s[:80]!r}")
    inner = s[len(CALL_OPEN) : -len(CALL_CLOSE)].strip()
    if not inner.startswith("call:"):
        raise ValueError(f"Missing 'call:' prefix: {inner[:80]!r}")
    rest = inner[len("call:") :]
    brace = rest.find("{")
    if brace <= 0:
        raise ValueError(f"Missing tool name or '{{' in {inner[:80]!r}")
    name = rest[:brace].strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid tool name {name!r}")
    parser = _GemmaValueParser(rest[brace:])
    args = parser.parse_object()
    parser._skip_ws()
    if parser.pos != parser.n:
        raise ValueError(f"Trailing characters in tool call: {rest[brace + parser.pos :]!r}")
    return name, args


def parse_gemma_tool_declaration(raw_decl: str) -> dict[str, Any]:
    """Parse one ``<|tool>declaration:name{...}<tool|>`` into ``{name, description, properties, required}``."""
    s = raw_decl.strip()
    if not (s.startswith(TOOL_OPEN) and s.endswith(TOOL_CLOSE)):
        raise ValueError(f"Not a Gemma tool declaration: {s[:80]!r}")
    inner = s[len(TOOL_OPEN) : -len(TOOL_CLOSE)].strip()
    if not inner.startswith("declaration:"):
        raise ValueError(f"Missing 'declaration:' prefix: {inner[:80]!r}")
    rest = inner[len("declaration:") :]
    brace = rest.find("{")
    if brace <= 0:
        raise ValueError(f"Missing declaration name or '{{' in {inner[:80]!r}")
    name = rest[:brace].strip()
    parser = _GemmaValueParser(rest[brace:])
    body = parser.parse_object()
    parser._skip_ws()
    if parser.pos != parser.n:
        raise ValueError(f"Trailing characters in declaration {name!r}")
    params = body.get("parameters") or {}
    return {
        "name": name,
        "description": str(body.get("description", "")),
        "properties": dict(params.get("properties") or {}),
        "required": list(params.get("required") or []),
    }


def _check_value_against_schema(value: Any, schema: Mapping[str, Any], path: str) -> list[str]:
    schema_type = str(schema.get("type", "")).upper()
    if schema_type not in _KNOWN_SCHEMA_TYPES:
        return [f"unknown_schema_type:{path}:{schema_type}"]
    if schema_type == "STRING":
        return [] if isinstance(value, str) else [f"wrong_type:{path}:expected_STRING_got_{type(value).__name__}"]
    if schema_type == "INTEGER":
        ok = isinstance(value, int) and not isinstance(value, bool)
        return [] if ok else [f"wrong_type:{path}:expected_INTEGER_got_{type(value).__name__}"]
    if schema_type == "NUMBER":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
        return [] if ok else [f"wrong_type:{path}:expected_NUMBER_got_{type(value).__name__}"]
    if schema_type == "BOOLEAN":
        return [] if isinstance(value, bool) else [f"wrong_type:{path}:expected_BOOLEAN_got_{type(value).__name__}"]
    if schema_type == "ARRAY":
        if not isinstance(value, list):
            return [f"wrong_type:{path}:expected_ARRAY_got_{type(value).__name__}"]
        errs: list[str] = []
        items_schema = schema.get("items")
        if isinstance(items_schema, Mapping):
            for idx, item in enumerate(value):
                errs.extend(_check_value_against_schema(item, items_schema, f"{path}[{idx}]"))
        return errs
    if not isinstance(value, dict):
        return [f"wrong_type:{path}:expected_OBJECT_got_{type(value).__name__}"]
    errs = []
    props = schema.get("properties")
    req = schema.get("required") or []
    for r in req:
        if r not in value:
            errs.append(f"missing_required:{path}.{r}")
    if isinstance(props, Mapping):
        for k, v in value.items():
            if k not in props:
                errs.append(f"unexpected_arg:{path}.{k}")
            else:
                errs.extend(_check_value_against_schema(v, props[k], f"{path}.{k}"))
    return errs


def check_call_against_declarations(
    name: str,
    arguments: Mapping[str, Any],
    tool_declarations: Sequence[str],
) -> list[str]:
    """Check one parsed tool call against declared Gemma schemas; returns list of error strings (empty = valid)."""
    by_name: dict[str, dict[str, Any]] = {}
    for decl in tool_declarations:
        try:
            parsed = parse_gemma_tool_declaration(decl)
        except ValueError as exc:
            return [f"malformed_declaration:{exc}"]
        if parsed["name"] in by_name:
            return [f"duplicate_declaration:{parsed['name']}"]
        by_name[parsed["name"]] = parsed
    if name not in by_name:
        return [f"undeclared_tool:{name}"]
    spec = by_name[name]
    return _check_value_against_schema(
        dict(arguments),
        {"type": "OBJECT", "properties": spec["properties"], "required": spec["required"]},
        name,
    )
