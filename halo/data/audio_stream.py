"""Continuous 200 ms raw-audio stream compilation, single-tool validation, and tick-boundary DPO pairing for Gemma 4."""

import array
import json
import math
import random
import re
import sys
import wave
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, token_logprobs

SAMPLE_RATE = 16_000
TICK_MS = 200
SAMPLES_PER_TICK = SAMPLE_RATE * TICK_MS // 1000
AUDIO_TOKEN_ID = 258881
AUDIO_BOS_TOKEN_ID = 256000
AUDIO_SAMPLES_PER_TOKEN = 640
AUDIO_TOKENS_PER_TICK = SAMPLES_PER_TICK // AUDIO_SAMPLES_PER_TOKEN
STREAM_WAIT_TOKEN = "."
STREAM_SAY_TOKEN = "<say>"
NATIVE_STREAM_FORMAT = "v3"
SINGLE_TOOL_STREAM_FORMAT = "v4"
TOOL_OPEN = "<|tool>"
TOOL_CLOSE = "<tool|>"
CALL_OPEN = "<|tool_call>"
CALL_CLOSE = "<tool_call|>"
RESPONSE_OPEN = "<|tool_response>"
RESPONSE_CLOSE = "<tool_response|>"
TOOL_QUOTE = '<|"|>'

DEFAULT_DPO_QUOTAS: Mapping[str, int] = MappingProxyType(
    {
        "timespeak": 600,
        "hard_neg": 500,
        "cuespeak": 350,
        "general_qa": 350,
        "delegate_bg": 300,
        "text_replay": 250,
    }
)

_PLAIN_ANCHOR_SLICE = "plain_general"

_DPO_MINE_TOP_K: Mapping[str, int] = MappingProxyType(
    {
        "hard_neg": 4,
        "cuespeak": 3,
        "timespeak": 2,
        "general_qa": 2,
        "delegate_bg": 2,
    }
)

_REAL_SPEECH_SOURCES = ("open-yap", "ami", "librispeech")


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class TickPreference:
    """One binary tick-level preference pair at logit index ``logit_idx`` (``tick_pos - 1``)."""

    logit_idx: int
    chosen_id: int
    rejected_id: int
    weight: float
    kind: str


class AudioStreamDataset(Dataset):
    """Map-style dataset indexing JSONL audio-stream and text-replay records by integer position."""

    column_names: tuple[str, ...] = ("record_index",)

    def __init__(self, records: Sequence[dict[str, Any]]):
        self.records: list[dict[str, Any]] = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, int]:
        return {"record_index": index}


def _tool_string(value: str) -> str:
    if not value.strip() or "<" in value or "\n" in value or "\r" in value:
        raise ValueError("Invalid Gemma tool string.")
    return f"{TOOL_QUOTE}{value}{TOOL_QUOTE}"


def format_gemma_tool_value(value: Any) -> str:
    """Format a Python scalar/container into Gemma 4 native tool-call syntax."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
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


_NUM_TOKEN_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")


class _GemmaValueParser:
    """Recursive-descent parser for Gemma 4 native tool objects, arrays, strings, numbers, bools, and null."""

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


_KNOWN_SCHEMA_TYPES = frozenset({"STRING", "INTEGER", "NUMBER", "BOOLEAN", "ARRAY", "OBJECT"})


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
    # OBJECT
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


def _tool_declaration(name: str, description: str, query_description: str) -> str:
    quote = _tool_string
    return (
        f"{TOOL_OPEN}declaration:{name}{{description:{quote(description)},parameters:{{"
        f"properties:{{query:{{description:{quote(query_description)},type:{quote('STRING')}}}}},"
        f"required:[{quote('query')}],type:{quote('OBJECT')}}}}}{TOOL_CLOSE}"
    )


TOOL_DECLARATIONS = (
    _tool_declaration("delegate", "Start background work.", "The background request."),
    _tool_declaration("cancel", "Cancel an active background task.", "The background request to cancel."),
)
SINGLE_TOOL_DECLARATIONS = (
    _tool_declaration(
        "delegate",
        "Start, update, or cancel background work.",
        "The background request, including any update or cancellation.",
    ),
)


def _resolve_manifest_path(raw_path: str) -> Path:
    """Resolve a local JSONL path or ``hf://<repo_id>/<relative_path>`` dataset URI."""
    if raw_path.startswith("hf://"):
        spec = raw_path[len("hf://") :].strip("/")
        parts = spec.split("/")
        if len(parts) < 3:
            raise ValueError(f"Expected hf://<owner>/<repo>/<file>, got {raw_path!r}")
        repo_id = "/".join(parts[:2])
        rel_file = "/".join(parts[2:])
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        snap_dir = Path(snapshot_download(repo_id=repo_id, repo_type="dataset"))
        return snap_dir / rel_file
    return Path(raw_path)


def _resolve_record_audio_paths(record: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve relative ``wav_path`` and ``tick_paths`` entries against the manifest directory."""
    wav_path = record.get("wav_path")
    if isinstance(wav_path, str) and wav_path:
        p = Path(wav_path)
        if not p.is_absolute() and not p.exists():
            candidate = base_dir / p
            if candidate.exists():
                record = dict(record)
                record["wav_path"] = str(candidate)
    tick_paths = record.get("tick_paths")
    if isinstance(tick_paths, list) and tick_paths:
        resolved_ticks: list[str] = []
        changed = False
        for tp in tick_paths:
            p = Path(str(tp))
            if not p.is_absolute() and not p.exists() and (base_dir / p).exists():
                resolved_ticks.append(str(base_dir / p))
                changed = True
            else:
                resolved_ticks.append(str(tp))
        if changed:
            record = dict(record)
            record["tick_paths"] = resolved_ticks
    return record


def load_audio_stream_records(dataset: str | Sequence[str]) -> list[dict[str, Any]]:
    """Read one or more JSONL manifests into raw audio-stream and text-replay records."""
    paths = [dataset] if isinstance(dataset, str) else list(dataset)
    if not paths:
        raise ValueError("audio_stream_mode requires at least one JSONL dataset path.")
    records: list[dict[str, Any]] = []
    for raw_path in paths:
        path = _resolve_manifest_path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio stream manifest not found: {path}")
        # Use path.parent (not path.resolve().parent) so HF Hub snapshot symlinks stay in snapshots/<rev>/ rather than blobs/.
        base_dir = path.parent.resolve()
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(_resolve_record_audio_paths(json.loads(line), base_dir))
    if not records:
        raise ValueError(f"Audio stream manifest is empty: {paths}")
    return records


def verify_native_tool_tokenizer(tokenizer: TokenizerLike) -> dict[str, int]:
    """Verify Gemma 4 native tool tokens each map to a distinct single token id."""
    tokens = (TOOL_OPEN, TOOL_CLOSE, CALL_OPEN, CALL_CLOSE, RESPONSE_OPEN, RESPONSE_CLOSE, TOOL_QUOTE)
    ids = {token: tokenizer.encode(token, add_special_tokens=False) for token in tokens}
    if any(len(parts) != 1 for parts in ids.values()) or len({tuple(parts) for parts in ids.values()}) != len(tokens):
        raise ValueError(f"Gemma 4 tokenizer does not have distinct native tool tokens: {ids}")
    return {token: int(parts[0]) for token, parts in ids.items()}


def resolve_single_token_id(tokenizer: Any, token_text: str) -> int:
    """Resolve a single vocabulary token id in O(1) before falling back to subword encoding."""
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        tid = conv(token_text)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
            return tid
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if token_text in vocab:
            return int(vocab[token_text])
    ids = tokenizer.encode(token_text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected single token for {token_text!r}, got {ids}")
    return int(ids[0])


def encode_text_with_reserved_tokens(
    tokenizer: Any, text: str, reserved_ids: Mapping[str, int] | None = None
) -> list[int]:
    """Encode ``text`` while splicing exact single-token vocab ids for reserved markers like ``<unused0>``."""
    if not reserved_ids:
        return tokenizer.encode(text, add_special_tokens=False)
    active = {tok: tid for tok, tid in reserved_ids.items() if tok and tok in text}
    if not active:
        return tokenizer.encode(text, add_special_tokens=False)
    pattern = re.compile("(" + "|".join(re.escape(tok) for tok in sorted(active, key=len, reverse=True)) + ")")
    out: list[int] = []
    for chunk in pattern.split(text):
        if not chunk:
            continue
        if chunk in active:
            out.append(int(active[chunk]))
        else:
            out.extend(tokenizer.encode(chunk, add_special_tokens=False))
    return out


def resolve_stream_special_ids(tokenizer: Any, *, wait_token: str = STREAM_WAIT_TOKEN) -> tuple[int, int]:
    """Return ``(wait_token_id, newline_token_id)`` and verify both resolve to single tokens."""
    wait_id = resolve_single_token_id(tokenizer, wait_token)
    newline_id = resolve_single_token_id(tokenizer, "\n")
    return wait_id, newline_id


def resolve_say_token_id(tokenizer: Any, *, say_token: str = STREAM_SAY_TOKEN) -> int | None:
    """Return the single token id for a reserved say token, or ``None`` for legacy multi-token ``<say>``."""
    if say_token == STREAM_SAY_TOKEN:
        return None
    return resolve_single_token_id(tokenizer, say_token)


def resolve_dpo_decision_ids(
    tokenizer: Any,
    *,
    wait_token: str = STREAM_WAIT_TOKEN,
    say_token: str = STREAM_SAY_TOKEN,
) -> tuple[int, int, int, int]:
    """Return pairwise-distinct ``(wait_id, newline_id, say_start_id, call_open_id)``."""
    wait_id, newline_id = resolve_stream_special_ids(tokenizer, wait_token=wait_token)
    say_single = resolve_say_token_id(tokenizer, say_token=say_token)
    if say_single is not None:
        say_start_id = say_single
    else:
        say_ids = tokenizer.encode("<say> Hello", add_special_tokens=False)
        say_ids_alt = tokenizer.encode("<say> 42", add_special_tokens=False)
        if not say_ids or say_ids[0] != say_ids_alt[0]:
            raise ValueError(f"Unstable <say> opening token id: {say_ids[:3]} vs {say_ids_alt[:3]}")
        say_start_id = int(say_ids[0])
    call_open_id = resolve_single_token_id(tokenizer, CALL_OPEN)
    if len({wait_id, newline_id, say_start_id, call_open_id}) != 4:
        raise ValueError(
            "Decision token ids must be distinct: "
            f"wait={wait_id}, newline={newline_id}, say={say_start_id}, call={call_open_id}"
        )
    return wait_id, newline_id, say_start_id, call_open_id


def warm_init_stream_tokens(
    model: Any,
    tokenizer: Any,
    *,
    wait_token: str,
    say_token: str,
) -> list[int]:
    """Seed reserved wait/say embedding rows from semantic prototype averages while preserving row norm."""
    targets: list[tuple[int, tuple[str, ...]]] = []
    if wait_token != STREAM_WAIT_TOKEN:
        targets.append((resolve_single_token_id(tokenizer, wait_token), ("wait", "silence", "pause")))
    if say_token != STREAM_SAY_TOKEN:
        targets.append((resolve_single_token_id(tokenizer, say_token), ("speak", "say", "reply")))
    if not targets:
        return []
    emb_weight = model.get_input_embeddings().weight
    seeded_ids: list[int] = []
    with torch.no_grad():
        for target_id, words in targets:
            proto_ids: list[int] = []
            for word in words:
                proto_ids.extend(tokenizer.encode(word, add_special_tokens=False))
            proto_ids = sorted(set(proto_ids))
            if proto_ids:
                proto_mean = emb_weight[proto_ids].float().mean(dim=0)
                target_norm = emb_weight[target_id].float().norm().clamp_min(1e-6)
                seeded = proto_mean * (target_norm / proto_mean.norm().clamp_min(1e-6))
                emb_weight[target_id].copy_(seeded.to(dtype=emb_weight.dtype))
            seeded_ids.append(target_id)
    return seeded_ids


def adapt_system_prompt_for_stream(
    system_prompt: str,
    *,
    wait_token: str = STREAM_WAIT_TOKEN,
    say_token: str = STREAM_SAY_TOKEN,
) -> str:
    """Substitute legacy ``<wait>`` and ``<say>`` markers with the configured stream control tokens."""
    adapted = re.sub(r"<wait>", wait_token, system_prompt)
    if say_token != STREAM_SAY_TOKEN:
        adapted = re.sub(r"<say>", say_token, adapted)
    return adapted


def _read_tick_wav(path: str | Path) -> list[float]:
    with wave.open(str(path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(
                f"Expected mono 16-bit {SAMPLE_RATE} Hz PCM at {path}: "
                f"ch={wf.getnchannels()} sw={wf.getsampwidth()} sr={wf.getframerate()}"
            )
        raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if len(samples) < SAMPLES_PER_TICK:
        samples.extend([0] * (SAMPLES_PER_TICK - len(samples)))
    elif len(samples) > SAMPLES_PER_TICK:
        samples = samples[:SAMPLES_PER_TICK]
    return [value / 32768.0 for value in samples]


def iter_stream_audio(record: Mapping[str, Any]) -> Iterator[list[float]]:
    """Yield 200 ms float32 PCM chunks; only the final continuous chunk is zero-padded."""
    if record.get("tick_paths"):
        for path in record["tick_paths"]:
            yield _read_tick_wav(path)
        return
    path = record["wav_path"]
    with wave.open(str(path), "rb") as wf:
        if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"Expected mono 16-bit {SAMPLE_RATE} Hz PCM at {path}")
        if wf.getnframes() != record["n_frames"]:
            raise ValueError(f"WAV frame count disagrees with metadata at {path}")
        for start in range(0, wf.getnframes(), SAMPLES_PER_TICK):
            remaining = min(SAMPLES_PER_TICK, wf.getnframes() - start)
            samples = array.array("h")
            samples.frombytes(wf.readframes(remaining))
            if len(samples) != remaining:
                raise ValueError(f"Truncated WAV at {path}")
            if sys.byteorder != "little":
                samples.byteswap()
            yield [value / 32768.0 for value in samples] + [0.0] * (SAMPLES_PER_TICK - remaining)


def stream_tick_count(record: Mapping[str, Any]) -> int:
    """Number of 200 ms audio ticks represented by ``record``."""
    if record.get("tick_paths"):
        return len(record["tick_paths"])
    return math.ceil(record.get("n_frames", 0) / SAMPLES_PER_TICK)


def stream_event_tick(record: Mapping[str, Any], time_s: float, tick_ms: int = TICK_MS) -> int:
    """First 0-based tick index whose end is at or after ``time_s``."""
    if record.get("tick_paths"):
        idx = int(math.floor(time_s * 1000.0 / tick_ms + 1e-9))
    else:
        idx = math.ceil(time_s * 1000 / tick_ms - 1e-9) - 1
    return min(max(0, idx), stream_tick_count(record) - 1)


def _stream_bg_by_tick(record: Mapping[str, Any], tick_ms: int = TICK_MS) -> dict[int, list[str]]:
    grouped: dict[int, list[str]] = {}
    for bg in record.get("bg_injections", []):
        tick_idx = stream_event_tick(record, float(bg["t"]), tick_ms)
        grouped.setdefault(tick_idx, []).append(str(bg["text"]).strip())
    return grouped


def build_stream_prefix_ids(
    processor: Any,
    system_prompt: str,
    *,
    native: bool = False,
    single_tool: bool = False,
    tool_declarations: Sequence[str] | None = None,
    history: Sequence[Mapping[str, Any]] | None = None,
    wait_token: str = STREAM_WAIT_TOKEN,
    say_token: str = STREAM_SAY_TOKEN,
) -> list[int]:
    """Build the Gemma 4 prefix token ids up to and including the single ``<|audio>`` opener."""
    adapted = adapt_system_prompt_for_stream(system_prompt, wait_token=wait_token, say_token=say_token)
    if tool_declarations is not None:
        if tool_declarations:
            adapted += "\n" + "".join(tool_declarations)
    elif single_tool:
        adapted += "\n" + "".join(SINGLE_TOOL_DECLARATIONS)
    elif native:
        adapted += "\n" + "".join(TOOL_DECLARATIONS)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": adapted}]},
    ]
    for turn in history or ():
        role = str(turn.get("role", "")).strip()
        content = str(turn.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": [{"type": "text", "text": content}]})
    messages.append({"role": "user", "content": [{"type": "audio"}]})
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    reserved: dict[str, int] = {}
    if wait_token != STREAM_WAIT_TOKEN:
        reserved[wait_token] = resolve_single_token_id(processor.tokenizer, wait_token)
    if say_token != STREAM_SAY_TOKEN:
        reserved[say_token] = resolve_single_token_id(processor.tokenizer, say_token)
    if "<|audio>" in prompt_text:
        prefix_text = prompt_text[: prompt_text.find("<|audio>") + len("<|audio>")]
        ids = encode_text_with_reserved_tokens(processor.tokenizer, prefix_text, reserved)
    elif "<|audio|>" in prompt_text:
        prefix_text = prompt_text[: prompt_text.find("<|audio|>")]
        ids = encode_text_with_reserved_tokens(processor.tokenizer, prefix_text, reserved)
        ids.append(AUDIO_BOS_TOKEN_ID)
    else:
        raise ValueError(f"Expected '<|audio>' or '<|audio|>' in Gemma 4 chat template, got: {prompt_text!r}")
    if not ids or ids[-1] != AUDIO_BOS_TOKEN_ID:
        if AUDIO_BOS_TOKEN_ID in ids:
            ids = ids[: ids.index(AUDIO_BOS_TOKEN_ID) + 1]
        else:
            ids.append(AUDIO_BOS_TOKEN_ID)
    return ids


def build_text_replay_sequence(
    record: Mapping[str, Any],
    processor: Any,
    *,
    action_weight: float,
    wait_token: str = STREAM_WAIT_TOKEN,
    say_token: str = STREAM_SAY_TOKEN,
) -> dict[str, Any]:
    """Compile a text-only replay row sharing the stream system prompt and tool declaration."""
    decls = SINGLE_TOOL_DECLARATIONS if record.get("stream_format") == SINGLE_TOOL_STREAM_FORMAT else TOOL_DECLARATIONS
    adapted = (
        adapt_system_prompt_for_stream(record["system_prompt"], wait_token=wait_token, say_token=say_token)
        + "\n"
        + "".join(decls)
    )
    prompt = processor.apply_chat_template(
        [
            {"role": "system", "content": [{"type": "text", "text": adapted}]},
            {"role": "user", "content": [{"type": "text", "text": record["full_text"]}]},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    reserved: dict[str, int] = {}
    if wait_token != STREAM_WAIT_TOKEN:
        reserved[wait_token] = resolve_single_token_id(processor.tokenizer, wait_token)
    say_single = resolve_say_token_id(processor.tokenizer, say_token=say_token)
    if say_single is not None:
        reserved[say_token] = say_single
    prefix = encode_text_with_reserved_tokens(processor.tokenizer, prompt, reserved)
    if say_single is not None:
        answer = [say_single] + processor.tokenizer.encode(
            record["answer"].lstrip() + "<turn|>", add_special_tokens=False
        )
    else:
        answer = processor.tokenizer.encode("<say> " + record["answer"] + "<turn|>", add_special_tokens=False)
    total_len = len(prefix) + len(answer)
    return {
        "input_ids": prefix + answer,
        "labels": [LABEL_IGNORE_INDEX] * len(prefix) + answer,
        "loss_weights": [0.0] * len(prefix) + [action_weight] * len(answer),
        "mm_token_type_ids": [0] * total_len,
        "tick_positions": [],
        "n_audio_tokens": 0,
    }


def build_plain_text_anchor_sequence(
    record: Mapping[str, Any], processor: Any, *, action_weight: float = 1.0
) -> dict[str, Any]:
    """Compile a plain non-streaming chat, JSON, math, or standard tool-use row without stream tokens."""
    messages = list(record["messages"])
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError(f"Plain text anchor {record.get('clip_id')!r} must end with an assistant message.")
    prompt = processor.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    prefix = processor.tokenizer.encode(prompt, add_special_tokens=False)
    assistant_text = str(messages[-1]["content"])
    if not assistant_text.endswith("<turn|>"):
        assistant_text = assistant_text + "<turn|>"
    answer = processor.tokenizer.encode(assistant_text, add_special_tokens=False)
    total_len = len(prefix) + len(answer)
    return {
        "input_ids": prefix + answer,
        "labels": [LABEL_IGNORE_INDEX] * len(prefix) + answer,
        "loss_weights": [0.0] * len(prefix) + [action_weight] * len(answer),
        "mm_token_type_ids": [0] * total_len,
        "tick_positions": [],
        "n_audio_tokens": 0,
    }


def build_stream_sequence(
    record: Mapping[str, Any],
    tokenizer: TokenizerLike,
    prefix_ids: Sequence[int],
    wait_token_id: int,
    newline_token_id: int,
    *,
    say_token_id: int | None = None,
    audio_token_id: int = AUDIO_TOKEN_ID,
    audio_tokens_per_tick: int = AUDIO_TOKENS_PER_TICK,
    wait_weight: float = 0.30,
    action_weight: float = 1.0,
    tick_ms: int = TICK_MS,
) -> dict[str, Any]:
    """Compile one audio clip record into stripped-wrapper continuous stream token arrays."""
    n_ticks = stream_tick_count(record)
    if n_ticks <= 0:
        raise ValueError(f"Clip {record.get('clip_id')} has no audio ticks.")

    stream_fmt = record.get("stream_format")
    is_native_fmt = stream_fmt in (NATIVE_STREAM_FORMAT, SINGLE_TOOL_STREAM_FORMAT)
    action_by_tick: dict[int, str] = {}
    for event in record.get("events", []):
        tick_idx = stream_event_tick(record, float(event["t"]), tick_ms)
        if tick_idx in action_by_tick and not record.get("tick_paths"):
            raise ValueError(f"Clip {record['clip_id']} has multiple actions on tick {tick_idx}.")
        action = str(event["action"]).strip()
        if is_native_fmt and action.startswith("<delegate>"):
            raise ValueError(f"Legacy tool call in native stream {record['clip_id']}.")
        if (
            stream_fmt == SINGLE_TOOL_STREAM_FORMAT
            and not record.get("tool_declarations")
            and "call:cancel{" in action
        ):
            raise ValueError(f"Forbidden call:cancel in single-tool stream {record['clip_id']}.")
        action_by_tick[tick_idx] = action

    bg_by_tick = _stream_bg_by_tick(record, tick_ms)
    if is_native_fmt and any(
        not (line.startswith(RESPONSE_OPEN) and line.endswith(RESPONSE_CLOSE))
        for lines in bg_by_tick.values()
        for line in lines
    ):
        raise ValueError(f"Legacy background result in native stream {record['clip_id']}.")

    input_ids: list[int] = list(prefix_ids)
    labels: list[int] = [LABEL_IGNORE_INDEX] * len(prefix_ids)
    loss_weights: list[float] = [0.0] * len(prefix_ids)
    mm_token_type_ids: list[int] = [0] * len(prefix_ids)
    tick_positions: list[int] = []

    ignore_wait_ticks = {int(t) for t in record.get("ignore_wait_ticks") or ()}
    n_audio_tokens = 0
    for tick_idx in range(n_ticks):
        input_ids.extend([audio_token_id] * audio_tokens_per_tick)
        labels.extend([LABEL_IGNORE_INDEX] * audio_tokens_per_tick)
        loss_weights.extend([0.0] * audio_tokens_per_tick)
        mm_token_type_ids.extend([3] * audio_tokens_per_tick)
        n_audio_tokens += audio_tokens_per_tick

        if tick_idx in bg_by_tick:
            bg_text = "\n" + "\n".join(bg_by_tick[tick_idx]) + "\n"
            bg_ids = tokenizer.encode(bg_text, add_special_tokens=False)
            input_ids.extend(bg_ids)
            labels.extend([LABEL_IGNORE_INDEX] * len(bg_ids))
            loss_weights.extend([0.0] * len(bg_ids))
            mm_token_type_ids.extend([0] * len(bg_ids))

        tick_positions.append(len(input_ids))
        action_text = action_by_tick.get(tick_idx)
        if not action_text or action_text == "<wait>":
            input_ids.append(wait_token_id)
            if tick_idx in ignore_wait_ticks:
                labels.append(LABEL_IGNORE_INDEX)
                loss_weights.append(0.0)
            else:
                labels.append(wait_token_id)
                loss_weights.append(wait_weight)
            mm_token_type_ids.append(0)
        else:
            if say_token_id is not None and action_text.startswith(STREAM_SAY_TOKEN):
                body = action_text[len(STREAM_SAY_TOKEN) :].lstrip()
                action_ids = [say_token_id] + tokenizer.encode(body, add_special_tokens=False) + [newline_token_id]
            else:
                action_ids = tokenizer.encode(action_text, add_special_tokens=False) + [newline_token_id]
            input_ids.extend(action_ids)
            labels.extend(action_ids)
            loss_weights.extend([action_weight] * len(action_ids))
            mm_token_type_ids.extend([0] * len(action_ids))

    return {
        "input_ids": input_ids,
        "labels": labels,
        "loss_weights": loss_weights,
        "mm_token_type_ids": mm_token_type_ids,
        "tick_positions": tick_positions,
        "n_audio_tokens": n_audio_tokens,
    }


def select_stratified_dpo_records(
    records: Sequence[dict[str, Any]],
    *,
    quotas: Mapping[str, int] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample a stratified calibration subset across stream slices."""
    target = dict(DEFAULT_DPO_QUOTAS if quotas is None else quotas)
    rng = random.Random(seed)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_slice[str(record["slice"])].append(record)

    selected: list[dict[str, Any]] = []
    if quotas is None and _PLAIN_ANCHOR_SLICE in by_slice:
        target[_PLAIN_ANCHOR_SLICE] = min(150, len(by_slice[_PLAIN_ANCHOR_SLICE]))
    for slice_name, quota in target.items():
        pool = list(by_slice.get(slice_name, []))
        if len(pool) < quota:
            raise ValueError(f"Slice {slice_name!r} has only {len(pool)} rows; need {quota}.")
        if slice_name == "hard_neg":
            real_pool = [row for row in pool if any(src in str(row.get("source", "")) for src in _REAL_SPEECH_SOURCES)]
            real_ids = {id(row) for row in real_pool}
            synth_pool = [row for row in pool if id(row) not in real_ids]
            rng.shuffle(real_pool)
            rng.shuffle(synth_pool)
            n_real = min(len(real_pool), int(round(quota * 0.8)))
            n_synth = quota - n_real
            chosen = real_pool[:n_real] + synth_pool[:n_synth]
            if len(chosen) < quota:
                chosen.extend(real_pool[n_real : n_real + (quota - len(chosen))])
        elif slice_name == "timespeak":
            by_delay: dict[float, list[dict[str, Any]]] = defaultdict(list)
            for row in pool:
                by_delay[float(row.get("delay_s", 0.0))].append(row)
            for bucket in by_delay.values():
                rng.shuffle(bucket)
            chosen = []
            delay_keys = sorted(by_delay)
            cursor = 0
            while len(chosen) < quota:
                bucket = by_delay[delay_keys[cursor % len(delay_keys)]]
                if bucket:
                    chosen.append(bucket.pop())
                cursor += 1
        else:
            rng.shuffle(pool)
            chosen = pool[:quota]
        selected.extend(chosen)

    rng.shuffle(selected)
    return selected


def build_static_tick_preferences(
    record: Mapping[str, Any],
    tick_positions: Sequence[int],
    *,
    wait_id: int,
    say_start_id: int,
    call_open_id: int,
    timespeak_pre_ticks: int = 6,
) -> tuple[list[TickPreference], list[int]]:
    """Build deterministic tick preferences and candidate wait-tick indices for online ref mining."""
    slice_name = str(record.get("slice", ""))
    sub_slice = str(record.get("sub_slice", ""))
    action_ticks: dict[int, str] = {}
    for event in record.get("events", []):
        tick_idx = stream_event_tick(record, float(event["t"]))
        action_ticks[tick_idx] = str(event["action"]).strip()

    static_prefs: list[TickPreference] = []
    covered_wait_ticks: set[int] = set()

    for tick_idx, action in sorted(action_ticks.items()):
        logit_idx = tick_positions[tick_idx] - 1
        if action.startswith(CALL_OPEN):
            static_prefs.append(TickPreference(logit_idx, call_open_id, wait_id, 2.0, "positive_trigger"))
        elif action.startswith("<say>"):
            static_prefs.append(TickPreference(logit_idx, say_start_id, wait_id, 2.0, "positive_trigger"))
            if slice_name == "delegate_bg" and sub_slice == "direct_control":
                static_prefs.append(TickPreference(logit_idx, say_start_id, call_open_id, 1.0, "direct_no_delegate"))

    if slice_name == "timespeak" and len(action_ticks) == 1:
        (target_tick,) = action_ticks.keys()
        words = record.get("words") or []
        if words:
            speech_end_tick = stream_event_tick(record, float(words[-1]["end"]))
        elif record.get("speech_end_s") is not None:
            speech_end_tick = stream_event_tick(record, float(record["speech_end_s"]))
        else:
            speech_end_tick = max(0, target_tick - timespeak_pre_ticks)
        start_tick = max(speech_end_tick, target_tick - timespeak_pre_ticks)
        for tick_idx in range(start_tick, target_tick):
            weight = 1.2 if (target_tick - tick_idx) <= 4 else 0.6
            static_prefs.append(
                TickPreference(tick_positions[tick_idx] - 1, wait_id, say_start_id, weight, "timespeak_early")
            )
            covered_wait_ticks.add(tick_idx)

    mine_wait_ticks = [
        tick_idx
        for tick_idx in range(len(tick_positions))
        if tick_idx not in action_ticks and tick_idx not in covered_wait_ticks
    ]
    return static_prefs, mine_wait_ticks


def mine_hard_wait_preferences(
    slice_name: str,
    mine_wait_ticks: Sequence[int],
    tick_positions: Sequence[int],
    ref_wait_logits: Sequence[float],
    ref_say_logits: Sequence[float],
    ref_call_logits: Sequence[float],
    *,
    wait_id: int,
    say_start_id: int,
    call_open_id: int,
) -> list[TickPreference]:
    """Select the top-K wait ticks where the reference policy is most tempted to false-trigger."""
    if not mine_wait_ticks:
        return []
    k_limit = _DPO_MINE_TOP_K.get(slice_name, 2)
    scored: list[tuple[float, int, int]] = []
    for tick_idx in mine_wait_ticks:
        logit_idx = tick_positions[tick_idx] - 1
        wait_logit = ref_wait_logits[logit_idx]
        say_logit = ref_say_logits[logit_idx]
        call_logit = ref_call_logits[logit_idx]
        if say_logit >= call_logit:
            scored.append((say_logit - wait_logit, logit_idx, say_start_id))
        else:
            scored.append((call_logit - wait_logit, logit_idx, call_open_id))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        TickPreference(logit_idx, wait_id, rejected_id, 1.5 if margin > 0.0 else 0.8, "hard_neg_mine")
        for margin, logit_idx, rejected_id in scored[:k_limit]
    ]


def compute_audio_stream_weighted_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    wait_id: int,
    wait_weight: float,
    action_weight: float,
    decision_weight: float | None = None,
    decision_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Chunked fp32 weighted causal-LM loss weighting wait ticks, decision tokens, and payload tokens.

    Divides by the count of supervised tokens (``valid.sum()``) rather than ``weights.sum()`` so that
    wait-only clips with ``batch_size=1`` keep their exact ``wait_weight`` scale instead of cancelling
    ``wait_weight / wait_weight = 1.0``.
    """
    logps, valid = token_logprobs(logits, labels)
    shift_labels = labels[:, 1:]
    prev_labels = labels[:, :-1]
    at_boundary = valid & (prev_labels == LABEL_IGNORE_INDEX)
    is_wait = at_boundary & (shift_labels == wait_id)
    weights = torch.where(
        is_wait,
        logps.new_tensor(wait_weight, dtype=torch.float32),
        logps.new_tensor(action_weight, dtype=torch.float32),
    )
    if decision_weight is not None and decision_token_ids:
        is_decision = torch.zeros_like(is_wait)
        for tok_id in decision_token_ids:
            is_decision = is_decision | (shift_labels == int(tok_id))
        is_decision = at_boundary & is_decision & (~is_wait)
        weights = torch.where(is_decision, logps.new_tensor(decision_weight, dtype=torch.float32), weights)
    weights = weights * valid.to(dtype=torch.float32)
    return (-logps * weights).sum() / valid.to(dtype=torch.float32).sum().clamp_min(1.0)


def build_audio_stream_loss_fn(
    *,
    wait_id: int,
    wait_weight: float,
    action_weight: float,
    decision_weight: float | None = None,
    decision_token_ids: Sequence[int] = (),
) -> Callable[..., torch.Tensor]:
    """Build a ``compute_loss_func`` callback compatible with unmodified :class:`DistributedSFTTrainer`."""

    def _compute_loss(outputs: Any, labels: torch.Tensor, num_items_in_batch: Any = None) -> torch.Tensor:
        del num_items_in_batch
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        return compute_audio_stream_weighted_loss(
            logits,
            labels,
            wait_id=wait_id,
            wait_weight=wait_weight,
            action_weight=action_weight,
            decision_weight=decision_weight,
            decision_token_ids=decision_token_ids,
        )

    return _compute_loss


def compute_tick_dpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    prefs: Sequence[TickPreference],
    *,
    beta: float,
) -> tuple[torch.Tensor, float, float]:
    """Exact 1-token tick-boundary DPO loss, mean log-odds margin, and preference accuracy."""
    if not prefs:
        return policy_logits.new_zeros((), dtype=torch.float32), float("nan"), float("nan")
    device = policy_logits.device
    logit_idx = torch.tensor([pref.logit_idx for pref in prefs], dtype=torch.long, device=device)
    chosen = torch.tensor([pref.chosen_id for pref in prefs], dtype=torch.long, device=device)
    rejected = torch.tensor([pref.rejected_id for pref in prefs], dtype=torch.long, device=device)
    weights = torch.tensor([pref.weight for pref in prefs], dtype=torch.float32, device=device)

    delta_pol = policy_logits[0, logit_idx, chosen].float() - policy_logits[0, logit_idx, rejected].float()
    delta_ref = ref_logits[0, logit_idx, chosen].float() - ref_logits[0, logit_idx, rejected].float()
    per_pair = -F.logsigmoid(beta * (delta_pol - delta_ref))
    loss = (per_pair * weights).sum() / weights.sum().clamp_min(1e-6)
    with torch.no_grad():
        mean_margin = float((delta_pol - delta_ref).mean().item())
        pref_acc = float((delta_pol > 0.0).float().mean().item())
    return loss, mean_margin, pref_acc
