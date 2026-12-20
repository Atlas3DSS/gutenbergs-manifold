#!/usr/bin/env python3
"""
Gutenberg's Manifold: Standalone Reference Implementation (Python 3 stdlib).

Implements a lossless, gauge-free (H(Z|X) = 0) manifold-aware tokenizer pairing:
  - Plato's Crayons (flat exact 'either' anchors & 'nor' raw-byte escape)
  - Plato's Lenses  (Cowan-4 <= 4 factored 'or' tuples: canonical stem p0,
                     signed boundary/case charge p1, 2D morphological spin p2,
                     and Monkey-Digest 1/3/5/12 span-scale lens p3).

Zero third-party dependencies required for standalone verification and fuzzing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

OR_START = 256
N_P1 = 8
N_P2 = 24
N_P3 = 4

SPIN_SUFFIXES: tuple[bytes, ...] = (
    b"", b"s", b"es", b"ed", b"d", b"ing", b"er", b"ers",
    b"est", b"ly", b"tion", b"tions", b"ment", b"ness", b"al", b"ic",
    b"ous", b"ive", b"able", b"ity", b"'s", b"y", b"an", b"ist",
)
assert len(SPIN_SUFFIXES) == N_P2

CHUNK_RE = re.compile(
    rb" ?[A-Za-z]{2,32}(?:'s)?| ?[0-9]{1,8}| ?[^A-Za-z0-9\s\x80-\xff]{1,4}|[ \t\r\n]{1,8}|[\x80-\xff]{1,4}|.",
    re.S,
)

DEFAULT_LEXICON_ROOTS: tuple[bytes, ...] = (
    b"print", b"book", b"type", b"press", b"letter", b"word", b"text", b"read",
    b"write", b"form", b"light", b"sound", b"voice", b"time", b"space", b"map",
    b"learn", b"teach", b"work", b"make", b"build", b"move", b"walk", b"talk",
    b"think", b"know", b"find", b"keep", b"give", b"take", b"play", b"test",
    b"model", b"token", b"layer", b"scale", b"local", b"global", b"exact", b"clean",
    b"phase", b"charge", b"spin", b"orbit", b"field", b"graph", b"state", b"rule",
    b"human", b"culture", b"market", b"policy", b"treaty", b"border", b"proof", b"limit",
)


def lens_scale_1_3_5_12(n_bytes: int) -> int:
    """Deterministic Plato's Lenses (Monkey-Digest 1 / 3 / 5 / 12) span-scale index."""
    if n_bytes <= 1:
        return 0
    if n_bytes <= 3:
        return 1
    if n_bytes <= 5:
        return 2
    return 3


def ucd_prior_vector(span: bytes) -> list[float]:
    """Deterministic 8-dim Unicode UCD & byte-class on-disk prior vector (0 GPU VRAM)."""
    n = max(1, len(span))
    v = [
        (sum(1 for b in span if 65 <= b <= 90 or 97 <= b <= 122) / n) * 2.0 - 1.0,
        (sum(1 for b in span if 48 <= b <= 57) / n) * 2.0 - 1.0,
        (sum(1 for b in span if b in (32, 9, 10, 13)) / n) * 2.0 - 1.0,
        (sum(1 for b in span if b in (60, 62, 47, 91, 93, 123, 125)) / n) * 2.0 - 1.0,
        (sum(1 for b in span if b >= 128) / n) * 2.0 - 1.0,
        (sum(1 for b in span if 65 <= b <= 90) / n) * 2.0 - 1.0,
        0.0,
        min(len(span), 16) / 16.0,
    ]
    try:
        txt = span.decode("utf-8")
        cat0 = unicodedata.category(txt[0])[0] if txt else "C"
        v[6] = {"L": 1.0, "N": 0.5, "P": -0.5, "S": -0.75, "Z": 0.25, "C": -1.0}.get(cat0, 0.0)
    except UnicodeDecodeError:
        v[6] = -1.0
    return [round(x, 6) for x in v]


class GutenbergsManifoldTokenizer:
    """
    Standalone Cowan-4 (<=4 partials) Gutenberg's Manifold tokenizer.

    Layout of p0 IDs:
      - [0 .. 255]:                  'nor' exact single-byte fallback
      - [256 .. or_end - 1]:         'or' canonical linguistic stems (charge p1 x spin p2)
      - [or_end .. vocab_size - 1]:  'either' exact flat structural/frequent anchors

    Hard Invariants:
      1. Lossless UTF-8 bijection: decode(encode(x)) == x for ALL byte sequences x.
      2. Zero gauge ambiguity (H(Z|X) = 0): encode(decode(encode(x))) == encode(x).
      3. Cowan-4 cap: every emitted token has strictly 4 bounded integer partials.
    """

    def __init__(
        self,
        or_roots: list[bytes] | tuple[bytes, ...] = DEFAULT_LEXICON_ROOTS,
        either_anchors: list[bytes] | tuple[bytes, ...] = (b"<page>", b"</page>", b" the", b" of", b" and", b" in"),
    ):
        clean_roots = []
        seen_roots = set()
        for r in or_roots:
            rl = r.lower()
            if len(rl) >= 2 and rl.isascii() and rl.isalpha() and rl not in seen_roots:
                seen_roots.add(rl)
                clean_roots.append(rl)

        self.or_start = OR_START
        self.or_end = OR_START + len(clean_roots)
        self.or_root_to_id = {r: self.or_start + i for i, r in enumerate(clean_roots)}

        clean_either = []
        seen_either = {bytes([i]) for i in range(256)}
        for a in either_anchors:
            if len(a) >= 2 and a not in seen_either:
                seen_either.add(a)
                clean_either.append(a)
        self.either_start = self.or_end
        self.either_to_id = {a: self.either_start + i for i, a in enumerate(clean_either)}
        self.max_either_len = max((len(a) for a in clean_either), default=1)

        self.id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)] + clean_roots + clean_either
        self.vocab_size = len(self.id_to_bytes)
        self.ordered_suffixes = [(0, b"")] + sorted(
            [(idx, suf) for idx, suf in enumerate(SPIN_SUFFIXES) if idx > 0],
            key=lambda x: -len(x[1]),
        )

    @classmethod
    def fit_from_corpus(
        cls,
        corpus_bytes: bytes,
        lexicon_roots: set[bytes] | None = None,
        max_or_roots: int = 512,
        max_either_anchors: int = 512,
    ) -> "GutenbergsManifoldTokenizer":
        chunks = CHUNK_RE.findall(corpus_bytes)
        word_counts: Counter[bytes] = Counter()
        other_counts: Counter[bytes] = Counter()
        for ch in chunks:
            core = ch[1:] if ch.startswith(b" ") else ch
            base = core[:-2] if core.endswith(b"'s") else core
            if len(base) >= 2 and base.isascii() and base.isalpha():
                if base.islower() or base.isupper() or (base[:1].isupper() and base[1:].islower()):
                    word_counts[core.lower()] += 1
                    continue
            other_counts[ch] += 1

        eligible = set(lexicon_roots or DEFAULT_LEXICON_ROOTS) | {
            w for w, c in word_counts.items() if c >= 3 and len(w) >= 3 and w.isalpha()
        }
        ordered_sufs = sorted([(i, s) for i, s in enumerate(SPIN_SUFFIXES) if i > 0], key=lambda x: -len(x[1]))
        root_score: Counter[bytes] = Counter()
        for w, cnt in word_counts.items():
            if w in eligible:
                root_score[w] += cnt * len(w)
            else:
                for _, suf in ordered_sufs:
                    if w.endswith(suf) and len(w) - len(suf) >= 2 and w[:-len(suf)] in eligible:
                        root_score[w[:-len(suf)]] += cnt * len(w)
                        break

        top_roots = [r for r, _ in root_score.most_common(max_or_roots)]
        top_either = [b for b, _ in other_counts.most_common(max_either_anchors) if len(b) >= 2]
        return cls(or_roots=top_roots, either_anchors=top_either)

    def reconstruct_tuple(self, p0: int, p1: int, p2: int) -> bytes:
        if self.or_start <= p0 < self.or_end:
            lead_space = p1 & 1
            case_mode = (p1 >> 1) & 3
            raw = self.id_to_bytes[p0] + SPIN_SUFFIXES[p2]
            if case_mode == 1:
                raw = raw[:1].upper() + raw[1:]
            elif case_mode == 2:
                raw = raw.upper()
            return (b" " + raw) if lead_space else raw
        return self.id_to_bytes[p0]

    def _encode_chunk(self, ch: bytes) -> list[tuple[int, int, int, int]]:
        lead_space = 1 if ch.startswith(b" ") else 0
        core = ch[1:] if lead_space else ch
        if len(core) >= 2 and core.isascii():
            base = core[:-2] if core.endswith(b"'s") else core
            if base.isalpha():
                case_mode = -1
                if base.islower() and (not core.endswith(b"'s") or core[-1:] == b"s"):
                    case_mode = 0
                elif len(base) >= 2 and base[:1].isupper() and base[1:].islower():
                    case_mode = 1
                elif base.isupper():
                    case_mode = 2
                if case_mode >= 0:
                    lower_core = core.lower()
                    p1 = (case_mode << 1) | lead_space
                    p0_hit, p2_hit = -1, 0
                    if lower_core in self.or_root_to_id:
                        p0_hit, p2_hit = self.or_root_to_id[lower_core], 0
                    else:
                        for suf_idx, suf in self.ordered_suffixes[1:]:
                            if lower_core.endswith(suf) and len(lower_core) - len(suf) >= 2:
                                rid = self.or_root_to_id.get(lower_core[:-len(suf)])
                                if rid is not None:
                                    p0_hit, p2_hit = rid, suf_idx
                                    break
                    if p0_hit >= 0 and self.reconstruct_tuple(p0_hit, p1, p2_hit) == ch:
                        return [(p0_hit, p1, p2_hit, lens_scale_1_3_5_12(len(ch)))]

        eid = self.either_to_id.get(ch)
        if eid is not None:
            return [(eid, 0, 0, lens_scale_1_3_5_12(len(ch)))]

        res = []
        i, n = 0, len(ch)
        while i < n:
            matched = False
            for length in range(min(self.max_either_len, n - i), 1, -1):
                sub_id = self.either_to_id.get(ch[i:i + length])
                if sub_id is not None:
                    res.append((sub_id, 0, 0, lens_scale_1_3_5_12(length)))
                    i += length
                    matched = True
                    break
            if not matched:
                res.append((ch[i], 0, 0, 0))
                i += 1
        return res

    def encode(self, data: bytes) -> list[tuple[int, int, int, int]]:
        out: list[tuple[int, int, int, int]] = []
        for ch in CHUNK_RE.findall(data):
            out.extend(self._encode_chunk(ch))
        return out

    def decode(self, tuples: list[tuple[int, int, int, int]]) -> bytes:
        return b"".join(self.reconstruct_tuple(p0, p1, p2) for (p0, p1, p2, _) in tuples)

    def mode_of(self, p0: int) -> str:
        if p0 < self.or_start:
            return "nor"
        if p0 < self.or_end:
            return "or"
        return "either"


def run_smoke() -> dict:
    t0 = time.perf_counter()
    tok = GutenbergsManifoldTokenizer()
    cases = [
        bytes(range(256)),
        b"\xff\xfe\x80\x81\xc0\xaf\xed\xa0\x80 invalid utf8 \x00\x01",
        "Greek: \u03bc\u1fc6\u03bd\u03b9\u03bd | Arabic: \u0645\u0631\u062d\u0628\u0627 | CJK: \u65e5\u672c\u8a9e | Emoji: \U0001f412".encode("utf-8"),
        b"<page>Printing printed PRINTED printer print's models modeling walked WALKING [K:KEV412=9081]</page>",
    ]
    mismatches = 0
    gauge_collisions = 0
    cowan4_violations = 0
    or_hits = 0
    total_toks = 0
    for c in cases:
        tups = tok.encode(c)
        dec = tok.decode(tups)
        if dec != c:
            mismatches += 1
        if tok.encode(dec) != tups:
            gauge_collisions += 1
        for t in tups:
            total_toks += 1
            if len(t) != 4 or not (0 <= t[1] < N_P1 and 0 <= t[2] < N_P2 and 0 <= t[3] < N_P3):
                cowan4_violations += 1
            if tok.mode_of(t[0]) == "or":
                or_hits += 1

    sample_prior = ucd_prior_vector(b"Printing")
    checks = {
        "lossless_utf8_bijection": mismatches == 0,
        "zero_gauge_H_Z_given_X": gauge_collisions == 0,
        "cowan4_bounded_partials": cowan4_violations == 0,
        "or_morph_factoring_active": or_hits >= 8,
        "ucd_disk_prior_valid": len(sample_prior) == 8,
    }
    payload = {
        "schema_version": "gutenbergs-manifold-smoke/v1",
        "checks": checks,
        "all_passed": all(checks.values()),
        "mismatches": mismatches,
        "gauge_collisions": gauge_collisions,
        "cowan4_violations": cowan4_violations,
        "or_factored_tokens_in_smoke": or_hits,
        "total_tokens_in_smoke": total_toks,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    digest_body = dict(payload)
    digest_body.pop("elapsed_ms", None)
    payload["deterministic_sha256"] = hashlib.sha256(
        json.dumps(digest_body, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return payload


def main():
    ap = argparse.ArgumentParser(description="Gutenberg's Manifold standalone reference & smoke verifier.")
    ap.add_argument("--run-smoke", action="store_true", help="Run lossless UTF-8 bijection & Cowan-4 smoke audit.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()
    if args.run_smoke:
        res = run_smoke()
        txt = json.dumps(res, indent=2) + "\n"
        if args.out is not None:
            args.out.write_text(txt, encoding="utf-8")
        print(txt, end="")
        if not res["all_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
