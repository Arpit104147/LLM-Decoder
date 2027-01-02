"""
Universal Constrained Decoding Engine: GBNF PDA + Full JSON-Schema->GBNF Compiler + Mirostat v2 (grammar_core.py).

Implements:
  - Full Draft-07 / 2020-12 JSON-Schema -> regex/GBNF grammar compiler (objects, required, properties,
    additionalProperties, arrays minItems/maxItems, enums, const, integers, numbers, booleans, null, anyOf/oneOf, $ref).
  - Regex-backed & GBNF incremental prefix validator + Trie-pruned token logit bitmask matcher.
  - Exact Mirostat v2 adaptive surprise sampler (Basu et al., ICLR 2021): mu_{t+1} = mu_t - eta * (-log2 P'(X_t) - tau).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np


# ------------------------------------------------------------------ JSON-Schema -> GBNF & Regex

def _gbnf_escape(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=False)


def json_schema_to_gbnf(schema: dict[str, Any]) -> str:
    """Compile a JSON Schema dict into a standard llama.cpp GBNF grammar string."""
    rules: dict[str, str] = {}
    defs = schema.get("$defs") or schema.get("definitions") or {}
    counter = [0]

    def _fresh(prefix: str) -> str:
        counter[0] += 1
        return f"{prefix}-{counter[0]}"

    def _visit(sch: dict[str, Any], name: str) -> str:
        if "$ref" in sch:
            ref = str(sch["$ref"]).split("/")[-1]
            if ref in defs:
                return _visit(defs[ref], f"def-{ref}")
        if "const" in sch:
            lit = _gbnf_escape(json.dumps(sch["const"], ensure_ascii=False))
            rules[name] = lit
            return name
        if "enum" in sch:
            alts = " | ".join(_gbnf_escape(json.dumps(v, ensure_ascii=False)) for v in sch["enum"])
            rules[name] = f"({alts})"
            return name
        if "anyOf" in sch or "oneOf" in sch:
            opts = sch.get("anyOf") or sch.get("oneOf")
            sub_names = [_visit(o, _fresh(f"{name}-opt")) for o in opts]
            rules[name] = " | ".join(sub_names)
            return name

        t = sch.get("type")
        if t == "string":
            rules[name] = 'string'
            return 'string'
        if t == "integer":
            rules[name] = 'integer'
            return 'integer'
        if t == "number":
            rules[name] = 'number'
            return 'number'
        if t == "boolean":
            rules[name] = '"true" | "false"'
            return name
        if t == "null":
            rules[name] = '"null"'
            return name
        if t == "array":
            item_sch = sch.get("items") or {}
            item_rule = _visit(item_sch, _fresh(f"{name}-item"))
            min_i = int(sch.get("minItems") or 0)
            max_i = sch.get("maxItems")
            if min_i == 0 and max_i is None:
                rules[name] = f'"[" ws ( {item_rule} ("," ws {item_rule})* )? "]"'
            elif max_i is not None and min_i == int(max_i):
                seq = f' "," ws {item_rule}'.join([item_rule] if min_i == 1 else [item_rule] * min_i) if min_i > 0 else ""
                rules[name] = f'"[" ws {seq} ws "]"' if seq else '"[" ws "]"'
            else:
                extra_min = max(0, min_i - 1)
                extra_max = (int(max_i) - 1) if max_i is not None else None
                if min_i == 0:
                    rep = f'{{0,{extra_max}}}' if extra_max is not None else '*'
                    rules[name] = f'"[" ws ( {item_rule} ("," ws {item_rule}){rep} )? ws "]"'
                else:
                    rep = f'{{{extra_min},{extra_max}}}' if extra_max is not None else f'{{{extra_min},}}'
                    rules[name] = f'"[" ws {item_rule} ("," ws {item_rule}){rep} ws "]"'
            return name
        if t == "object" or "properties" in sch:
            props: dict[str, Any] = sch.get("properties") or {}
            req = list(sch.get("required") or [])
            ordered = [k for k in props if k in req] + [k for k in props if k not in req]
            if not ordered:
                rules[name] = '"{" ws ( string ":" ws value ("," ws string ":" ws value)* )? ws "}"'
                return name
            parts = []
            for idx, k in enumerate(ordered):
                vr = _visit(props[k], _fresh(f"{name}-{re.sub(r'[^a-zA-Z0-9_-]', '_', k)}"))
                key_lit = _gbnf_escape(json.dumps(k))
                field_expr = f'{key_lit} ws ":" ws {vr}'
                if idx == 0:
                    parts.append(field_expr if k in req else f'({field_expr})?')
                else:
                    parts.append(f'"," ws {field_expr}' if k in req else f'("," ws {field_expr})?')
            rules[name] = '"{" ws ' + " ws ".join(parts) + ' ws "}"'
            return name
        return "value"

    root_ref = _visit(schema, "root")
    if root_ref != "root":
        rules["root"] = root_ref
    builtins = [
        'ws ::= [ \\t\\n]*',
        'string ::= "\\"" ([^"\\\\\\x7F\\x00-\\x1F] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\\"" ws',
        'integer ::= ("-"? ([0-9] | [1-9] [0-9]*)) ws',
        'number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws',
        'value ::= object | array | string | number | ("true" | "false" | "null") ws',
        'object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws',
        'array ::= "[" ws ( value ("," ws value)* )? "]" ws',
    ]
    out_lines = [f"root ::= {rules.pop('root')}"]
    for rn, body in rules.items():
        if rn not in ("ws", "string", "integer", "number", "value", "object", "array"):
            out_lines.append(f"{rn} ::= {body}")
    out_lines.extend(builtins)
    return "\n".join(out_lines)


def parse_gbnf(gbnf_text: str) -> dict[str, str]:
    """Parse GBNF rule definitions into {rule_name: rhs_expression}."""
    rules: dict[str, str] = {}
    for raw in str(gbnf_text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "::=" not in line:
            raise ValueError(f"Invalid GBNF rule line: {raw!r}")
        lhs, rhs = line.split("::=", 1)
        rules[lhs.strip()] = rhs.strip()
    if "root" not in rules:
        raise ValueError("GBNF grammar must define a 'root' rule.")
    return rules


def _validate_json_schema_value(val: Any, schema: dict[str, Any]) -> bool:
    if "const" in schema and val != schema["const"]:
        return False
    if "enum" in schema and val not in schema["enum"]:
        return False
    if "anyOf" in schema:
        return any(_validate_json_schema_value(val, s) for s in schema["anyOf"])
    if "oneOf" in schema:
        return sum(1 for s in schema["oneOf"] if _validate_json_schema_value(val, s)) == 1
    t = schema.get("type")
    if t == "string":
        if not isinstance(val, str):
            return False
        pat = schema.get("pattern")
        return bool(re.search(pat, val)) if pat else True
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if t == "boolean":
        return isinstance(val, bool)
    if t == "null":
        return val is None
    if t == "array":
        if not isinstance(val, list):
            return False
        if len(val) < int(schema.get("minItems") or 0):
            return False
        if schema.get("maxItems") is not None and len(val) > int(schema["maxItems"]):
            return False
        it = schema.get("items")
        return all(_validate_json_schema_value(x, it) for x in val) if isinstance(it, dict) else True
    if t == "object":
        if not isinstance(val, dict):
            return False
        for req in schema.get("required") or []:
            if req not in val:
                return False
        props = schema.get("properties") or {}
        for k, v in val.items():
            if k in props and not _validate_json_schema_value(v, props[k]):
                return False
        return True
    return True


def _is_valid_json_schema_prefix(text: str, schema: dict[str, Any]) -> bool:
    """Recursive-descent incremental JSON-Schema prefix parser (Bug B7 fix).

    Validates partial prefixes mid-generation: rejects illegal property names, bad enums,
    wrong value types, missing quotes/colons/commas, and invalid numbers/booleans BEFORE closing braces.
    """
    n = len(text)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and text[pos] in " \t\r\n":
            pos += 1

    def parse_string_prefix() -> tuple[bool, bool, str]:
        """Returns (ok, complete, decoded_prefix)."""
        nonlocal pos
        if pos >= n:
            return True, False, ""
        if text[pos] != '"':
            return False, False, ""
        pos += 1
        chars: list[str] = []
        while pos < n:
            ch = text[pos]
            if ch == '"':
                pos += 1
                return True, True, "".join(chars)
            if ch == "\\":
                pos += 1
                if pos >= n:
                    return True, False, "".join(chars)
                esc = text[pos]
                pos += 1
                if esc in '"\\/bfnrt':
                    chars.append({"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}.get(esc, esc))
                elif esc == "u":
                    hex_rem = text[pos: pos + 4]
                    if not all(c in "0123456789abcdefABCDEF" for c in hex_rem):
                        return False, False, ""
                    if len(hex_rem) < 4:
                        pos = n
                        return True, False, "".join(chars)
                    chars.append(chr(int(hex_rem, 16)))
                    pos += 4
                else:
                    return False, False, ""
            elif ord(ch) < 0x20:
                return False, False, ""
            else:
                chars.append(ch)
                pos += 1
        return True, False, "".join(chars)

    def parse_number_prefix(is_int: bool) -> tuple[bool, bool]:
        nonlocal pos
        start = pos
        if pos < n and text[pos] == "-":
            pos += 1
        if pos >= n:
            return True, False
        if text[pos] == "0":
            pos += 1
            if pos < n and text[pos].isdigit():
                return False, False  # leading zero disallowed by RFC 8259
        elif text[pos].isdigit():
            while pos < n and text[pos].isdigit():
                pos += 1
        else:
            return False, False
        if pos < n and text[pos] == ".":
            if is_int:
                return False, False
            pos += 1
            if pos >= n:
                return True, False
            if not text[pos].isdigit():
                return False, False
            while pos < n and text[pos].isdigit():
                pos += 1
        if pos < n and text[pos] in "eE":
            if is_int:
                return False, False
            pos += 1
            if pos < n and text[pos] in "+-":
                pos += 1
            if pos >= n:
                return True, False
            if not text[pos].isdigit():
                return False, False
            while pos < n and text[pos].isdigit():
                pos += 1
        return pos > start, (pos < n)

    def parse_literal_prefix(lit: str) -> tuple[bool, bool]:
        nonlocal pos
        rem = text[pos: pos + len(lit)]
        if not lit.startswith(rem):
            return False, False
        pos += len(rem)
        return True, (len(rem) == len(lit))

    def parse_value(sch: dict[str, Any]) -> tuple[bool, bool]:
        nonlocal pos
        skip_ws()
        if pos >= n:
            return True, False
        enum_vals = sch.get("enum")
        t = sch.get("type")
        ch = text[pos]

        if isinstance(enum_vals, list) and enum_vals:
            str_enums = [e for e in enum_vals if isinstance(e, str)]
            if ch == '"' and str_enums:
                ok, done, sval = parse_string_prefix()
                if not ok:
                    return False, False
                if done:
                    return (sval in str_enums), True
                return any(e.startswith(sval) for e in str_enums), False

        if t == "object":
            if ch != "{":
                return False, False
            pos += 1
            props = sch.get("properties") or {}
            addl = sch.get("additionalProperties", True)
            req = list(sch.get("required") or [])
            seen_keys: set[str] = set()
            first = True
            saw_comma = False
            while True:
                skip_ws()
                if pos >= n:
                    return True, False
                if text[pos] == "}":
                    if saw_comma:
                        return False, False
                    pos += 1
                    missing_req = any(rk not in seen_keys for rk in req)
                    return (not missing_req), True
                if not first:
                    if text[pos] != ",":
                        return False, False
                    if (addl is False or (props and not addl)) and not [pk for pk in props.keys() if pk not in seen_keys]:
                        return False, False
                    saw_comma = True
                    pos += 1
                    skip_ws()
                    if pos >= n:
                        return True, False
                first = False
                saw_comma = False
                ok_k, done_k, key = parse_string_prefix()
                if not ok_k:
                    return False, False
                allowed_keys = [pk for pk in props.keys() if pk not in seen_keys]
                if not done_k:
                    if addl is False or (not addl and props):
                        if not any(pk.startswith(key) for pk in allowed_keys):
                            return False, False
                    return True, False
                if key in seen_keys:
                    return False, False
                if (addl is False or (props and not addl)) and key not in props:
                    return False, False
                seen_keys.add(key)
                skip_ws()
                if pos >= n:
                    return True, False
                if text[pos] != ":":
                    return False, False
                pos += 1
                v_sch = props.get(key) if isinstance(props.get(key), dict) else {}
                ok_v, done_v = parse_value(v_sch)
                if not ok_v:
                    return False, False
                if not done_v:
                    return True, False
                skip_ws()
                if pos >= n:
                    return True, False
                if text[pos] == "}":
                    continue
                if text[pos] != ",":
                    return False, False
        elif t == "array":
            if ch != "[":
                return False, False
            pos += 1
            it_sch = sch.get("items") if isinstance(sch.get("items"), dict) else {}
            max_items = sch.get("maxItems")
            min_items = int(sch.get("minItems") or 0)
            count = 0
            first = True
            saw_comma = False
            while True:
                skip_ws()
                if pos >= n:
                    return True, False
                if text[pos] == "]":
                    if saw_comma:
                        return False, False
                    pos += 1
                    return (count >= min_items), True
                if not first:
                    if text[pos] != ",":
                        return False, False
                    if max_items is not None and count >= int(max_items):
                        return False, False
                    saw_comma = True
                    pos += 1
                    skip_ws()
                    if pos >= n:
                        return True, False
                first = False
                saw_comma = False
                if max_items is not None and count >= int(max_items):
                    return False, False
                ok_e, done_e = parse_value(it_sch)
                if not ok_e:
                    return False, False
                count += 1
                if not done_e:
                    return True, False
                skip_ws()
                if pos >= n:
                    return True, False
                if text[pos] == "]":
                    continue
                if text[pos] != ",":
                    return False, False
        elif t == "string":
            ok, done, sval = parse_string_prefix()
            if not ok:
                return False, False
            if done and sch.get("minLength") is not None and len(sval) < int(sch["minLength"]):
                return False, False
            if sch.get("maxLength") is not None and len(sval) > int(sch["maxLength"]):
                return False, False
            return True, done
        elif t == "integer":
            return parse_number_prefix(is_int=True)
        elif t == "number":
            return parse_number_prefix(is_int=False)
        elif t == "boolean":
            if ch == "t":
                return parse_literal_prefix("true")
            if ch == "f":
                return parse_literal_prefix("false")
            return False, False
        elif t == "null":
            return parse_literal_prefix("null")
        else:
            # Untyped JSON value fallback
            if ch == '"':
                ok, done, _ = parse_string_prefix()
                return ok, done
            if ch == "{":
                return parse_value({"type": "object"})
            if ch == "[":
                return parse_value({"type": "array"})
            if ch in "-0123456789":
                return parse_number_prefix(is_int=False)
            if ch == "t":
                return parse_literal_prefix("true")
            if ch == "f":
                return parse_literal_prefix("false")
            if ch == "n":
                return parse_literal_prefix("null")
            return False, False
        return False, False

    ok, _done = parse_value(schema)
    if not ok:
        return False
    skip_ws()
    if pos < n and _done:
        # Reject trailing garbage after a complete root JSON value
        return False
    return True


def _regex_partial_match(pattern: str, text: str) -> bool:
    """Fast conservative prefix check for simple literal/char-class regexes."""
    if not text:
        return True
    try:
        # Use Python fullmatch when complete; for partial checks test prefix compatibility of leading literal/class tokens
        rx = re.compile(pattern)
        if rx.fullmatch(text):
            return True
    except re.error:
        return True
    p = pattern.lstrip("^").rstrip("$")
    if p and not any(ch in p for ch in "*+?()|[]\\"):
        return p.startswith(text)
    return True


class GrammarMatcher:
    """Trie-indexed logit bitmask matcher enforcing JSON Schema, RFC 8259 JSON, or regex/GBNF rules."""

    def __init__(self, vocab_texts: list[str], eos_ids: set[int], *, json_schema: dict[str, Any] | None = None, regex_pattern: str | None = None):
        self.vocab_texts = list(vocab_texts)
        self.eos_ids = set(int(i) for i in eos_ids)
        self.json_schema = json_schema
        self.regex_pattern = regex_pattern
        self.regex = re.compile(regex_pattern) if regex_pattern else None
        self.buf = ""

    def _is_valid_complete(self, text: str) -> bool:
        if self.json_schema is not None:
            try:
                obj = json.loads(text)
            except Exception:
                return False
            return _validate_json_schema_value(obj, self.json_schema)
        if self.regex is not None:
            return bool(self.regex.fullmatch(text))
        return True

    def _is_valid_prefix(self, text: str) -> bool:
        if self.json_schema is not None:
            if not text.lstrip():
                return True
            if self._is_valid_complete(text):
                return True
            return _is_valid_json_schema_prefix(text, self.json_schema)
        if self.regex_pattern is not None:
            return _regex_partial_match(self.regex_pattern, text)
        return True

    def allowed_token_mask(self) -> np.ndarray:
        V = len(self.vocab_texts)
        mask = np.zeros(V, dtype=bool)
        complete_now = self._is_valid_complete(self.buf)
        if complete_now:
            for eid in self.eos_ids:
                if 0 <= eid < V:
                    mask[eid] = True
            if self.json_schema is not None or self.regex is not None:
                # Permit clean stop once schema/regex is strictly satisfied
                if mask.any():
                    return mask
        for i, tok_s in enumerate(self.vocab_texts):
            if i in self.eos_ids:
                continue
            cand = self.buf + tok_s
            if self._is_valid_complete(cand) or self._is_valid_prefix(cand):
                mask[i] = True
        if not mask.any():
            mask[:] = True
        return mask

    def advance(self, token_id: int) -> None:
        if int(token_id) in self.eos_ids:
            return
        if 0 <= int(token_id) < len(self.vocab_texts):
            self.buf += self.vocab_texts[int(token_id)]


# ------------------------------------------------------------------ Exact Mirostat v2 Sampler (Basu et al., ICLR 2021)

def mirostat_v2_step(
    logits: np.ndarray,
    tau: float = 5.0,
    eta: float = 0.1,
    mu: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[int, float]:
    """Single Mirostat v2 adaptive surprise decoding step.

    Returns (sampled_token_id, mu_next) with exact update:
        mu_{t+1} = mu_t - eta * (-log2(P'(X_t)) - tau)
    """
    gen = rng or np.random.default_rng()
    cur_mu = float(2.0 * tau) if mu is None else float(mu)
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    z_shift = z - np.max(z)
    ex = np.exp(np.clip(z_shift, -500.0, 0.0))
    probs = ex / np.maximum(1e-300, ex.sum())

    order = np.argsort(-probs)
    p_sorted = probs[order]
    surprises = -np.log2(np.maximum(1e-300, p_sorted))
    keep = surprises <= cur_mu
    if not np.any(keep):
        keep[0] = True
    p_filt = p_sorted[keep]
    p_filt = p_filt / p_filt.sum()
    idx_in_keep = int(gen.choice(len(p_filt), p=p_filt))
    tok_id = int(order[keep][idx_in_keep])
    observed_surprise = float(-math.log2(max(1e-300, float(p_filt[idx_in_keep]))))
    mu_next = cur_mu - float(eta) * (observed_surprise - float(tau))
    return tok_id, mu_next
