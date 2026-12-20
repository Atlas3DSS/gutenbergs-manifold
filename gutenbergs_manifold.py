#!/usr/bin/env python3
"""Standalone reference implementation of Gutenberg's Manifold tokenizer.

Implements a lossless, gauge-free (H(Z|X) = 0) manifold-aware tokenizer
using only the Python 3 standard library. Each emitted token is a bounded
Cowan-4 tuple (p0, p1, p2, p3) pairing:

- Plato's Crayons: exact flat ``either`` anchors and ``nor`` single-byte
  fallback escapes.
- Plato's Lenses: factored ``or`` tuples combining canonical stem ``p0``,
  signed boundary/case charge ``p1``, 2D morphological spin ``p2``, and
  the 1/3/5/12 span-scale lens ``p3``.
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
    rb" ?[A-Za-z]{2,32}(?:'s)?"
    rb"| ?[0-9]{1,8}"
    rb"| ?[^A-Za-z0-9\s\x80-\xff]{1,4}"
    rb"|[ \t\r\n]{1,8}"
    rb"|[\x80-\xff]{1,4}"
    rb"|.",
    re.S,
)

DEFAULT_LEXICON_ROOTS: tuple[bytes, ...] = (
    b"print", b"book", b"type", b"press", b"letter", b"word", b"text",
    b"read", b"write", b"form", b"light", b"sound", b"voice", b"time",
    b"space", b"map", b"learn", b"teach", b"work", b"make", b"build",
    b"move", b"walk", b"talk", b"think", b"know", b"find", b"keep",
    b"give", b"take", b"play", b"test", b"model", b"token", b"layer",
    b"scale", b"local", b"global", b"exact", b"clean", b"phase",
    b"charge", b"spin", b"orbit", b"field", b"graph", b"state", b"rule",
    b"human", b"culture", b"market", b"policy", b"treaty", b"border",
    b"proof", b"limit",
)


def lens_scale_1_3_5_12(n_bytes: int) -> int:
    """Map a raw byte span length to its 1/3/5/12 span-scale lens index.

    Args:
        n_bytes: Length of the surface byte span.

    Returns:
        Integer lens bucket in ``{0, 1, 2, 3}`` corresponding to spans of
        ``<= 1``, ``2..3``, ``4..5``, and ``>= 6`` bytes.
    """
    if n_bytes <= 1:
        return 0
    if n_bytes <= 3:
        return 1
    if n_bytes <= 5:
        return 2
    return 3


def ucd_prior_vector(span: bytes) -> list[float]:
    """Compute a deterministic 8-dim Unicode UCD and byte-class prior vector.

    Designed for on-disk static prior tables that occupy zero GPU VRAM
    during lookup.

    Args:
        span: Raw byte sequence representing a token surface span.

    Returns:
        List of 8 floats rounded to 6 decimal places encoding ASCII letter,
        digit, whitespace, structural bracket, non-ASCII, uppercase,
        leading Unicode general category, and normalized length features.
    """
    n = max(1, len(span))
    v = [
        (
            sum(1 for b in span if 65 <= b <= 90 or 97 <= b <= 122) / n
        ) * 2.0 - 1.0,
        (sum(1 for b in span if 48 <= b <= 57) / n) * 2.0 - 1.0,
        (sum(1 for b in span if b in (32, 9, 10, 13)) / n) * 2.0 - 1.0,
        (
            sum(1 for b in span if b in (60, 62, 47, 91, 93, 123, 125)) / n
        ) * 2.0 - 1.0,
        (sum(1 for b in span if b >= 128) / n) * 2.0 - 1.0,
        (sum(1 for b in span if 65 <= b <= 90) / n) * 2.0 - 1.0,
        0.0,
        min(len(span), 16) / 16.0,
    ]
    cat_map = {
        "L": 1.0,
        "N": 0.5,
        "P": -0.5,
        "S": -0.75,
        "Z": 0.25,
        "C": -1.0,
    }
    try:
        txt = span.decode("utf-8")
        cat0 = unicodedata.category(txt[0])[0] if txt else "C"
        v[6] = cat_map.get(cat0, 0.0)
    except UnicodeDecodeError:
        v[6] = -1.0
    return [round(x, 6) for x in v]


class GutenbergsManifoldTokenizer:
    """Standalone Cowan-4 (<= 4 partials) Gutenberg's Manifold tokenizer.

    Partitions ``p0`` identifiers into three disjoint routing regions:
      - ``[0 .. 255]``: ``nor`` exact single-byte fallback.
      - ``[256 .. or_end - 1]``: ``or`` canonical linguistic stems factored
        by boundary/case charge ``p1`` and morphological spin ``p2``.
      - ``[or_end .. vocab_size - 1]``: ``either`` exact flat anchors.

    Hard invariants:
      1. Lossless byte bijection: ``decode(encode(x)) == x`` for all ``x``.
      2. Zero gauge ambiguity (``H(Z|X) = 0``):
         ``encode(decode(encode(x))) == encode(x)``.
      3. Cowan-4 cap: every token is a 4-tuple of bounded integers.

    Attributes:
        or_start: First ``p0`` ID allocated to ``or`` roots (256).
        or_end: Exclusive upper bound of ``or`` root ``p0`` IDs.
        or_root_to_id: Mapping from lowercase ASCII stem bytes to ``p0`` ID.
        either_start: First ``p0`` ID allocated to ``either`` anchors.
        either_to_id: Mapping from exact anchor bytes to ``p0`` ID.
        max_either_len: Maximum byte length among configured ``either``
            anchors.
        id_to_bytes: Flat lookup table mapping every ``p0`` ID to bytes.
        vocab_size: Total number of ``p0`` IDs across all three modes.
        ordered_suffixes: Suffix index/byte pairs ordered with empty suffix
            first and remaining suffixes by descending length.
    """

    def __init__(
        self,
        or_roots: list[bytes] | tuple[bytes, ...] = DEFAULT_LEXICON_ROOTS,
        either_anchors: list[bytes] | tuple[bytes, ...] = (
            b"<page>",
            b"</page>",
            b" the",
            b" of",
            b" and",
            b" in",
        ),
    ) -> None:
        """Initialize the tokenizer vocabulary tables.

        Args:
            or_roots: Candidate ASCII alphabetic stems for ``or`` routing.
                Invalid or duplicate entries are filtered deterministically.
            either_anchors: Candidate multi-byte literal anchors for
                ``either`` routing. Single-byte and duplicate entries are
                filtered deterministically.
        """
        clean_roots: list[bytes] = []
        seen_roots: set[bytes] = set()
        for r in or_roots:
            rl = r.lower()
            if (
                len(rl) >= 2
                and rl.isascii()
                and rl.isalpha()
                and rl not in seen_roots
            ):
                seen_roots.add(rl)
                clean_roots.append(rl)

        self.or_start = OR_START
        self.or_end = OR_START + len(clean_roots)
        self.or_root_to_id = {
            r: self.or_start + i for i, r in enumerate(clean_roots)
        }

        clean_either: list[bytes] = []
        seen_either = {bytes([i]) for i in range(256)}
        for a in either_anchors:
            if len(a) >= 2 and a not in seen_either:
                seen_either.add(a)
                clean_either.append(a)
        self.either_start = self.or_end
        self.either_to_id = {
            a: self.either_start + i for i, a in enumerate(clean_either)
        }
        self.max_either_len = max((len(a) for a in clean_either), default=1)

        self.id_to_bytes: list[bytes] = (
            [bytes([i]) for i in range(256)] + clean_roots + clean_either
        )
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
    ) -> GutenbergsManifoldTokenizer:
        """Fit ``or`` stems and ``either`` anchors from a raw byte corpus.

        Args:
            corpus_bytes: Raw UTF-8 or arbitrary bytes used for frequency
                counting.
            lexicon_roots: Optional seed set of canonical ASCII stems.
                Defaults to ``DEFAULT_LEXICON_ROOTS`` when ``None``.
            max_or_roots: Maximum number of ``or`` roots to retain.
            max_either_anchors: Maximum number of ``either`` anchors to
                retain.

        Returns:
            A fitted ``GutenbergsManifoldTokenizer`` instance.
        """
        chunks = CHUNK_RE.findall(corpus_bytes)
        word_counts: Counter[bytes] = Counter()
        other_counts: Counter[bytes] = Counter()
        for ch in chunks:
            core = ch[1:] if ch.startswith(b" ") else ch
            base = core[:-2] if core.endswith(b"'s") else core
            if len(base) >= 2 and base.isascii() and base.isalpha():
                is_canonical_case = (
                    base.islower()
                    or base.isupper()
                    or (base[:1].isupper() and base[1:].islower())
                )
                if is_canonical_case:
                    word_counts[core.lower()] += 1
                    continue
            other_counts[ch] += 1

        eligible = set(lexicon_roots or DEFAULT_LEXICON_ROOTS) | {
            w for w, c in word_counts.items()
            if c >= 3 and len(w) >= 3 and w.isalpha()
        }
        ordered_sufs = sorted(
            [(i, s) for i, s in enumerate(SPIN_SUFFIXES) if i > 0],
            key=lambda x: -len(x[1]),
        )
        root_score: Counter[bytes] = Counter()
        for w, cnt in word_counts.items():
            if w in eligible:
                root_score[w] += cnt * len(w)
            else:
                for _, suf in ordered_sufs:
                    stem_len = len(w) - len(suf)
                    if (
                        w.endswith(suf)
                        and stem_len >= 2
                        and w[:-len(suf)] in eligible
                    ):
                        root_score[w[:-len(suf)]] += cnt * len(w)
                        break

        top_roots = [r for r, _ in root_score.most_common(max_or_roots)]
        top_either = [
            b for b, _ in other_counts.most_common(max_either_anchors)
            if len(b) >= 2
        ]
        return cls(or_roots=top_roots, either_anchors=top_either)

    def reconstruct_tuple(self, p0: int, p1: int, p2: int) -> bytes:
        """Reconstruct the exact surface byte span for a token's partials.

        Args:
            p0: Primary vocabulary identifier (``nor``, ``or``, or
                ``either``).
            p1: Boundary and case charge bitfield (bit 0: leading space,
                bits 1..2: case mode ``0=lower``, ``1=Title``, ``2=UPPER``).
            p2: Morphological spin suffix index into ``SPIN_SUFFIXES``.

        Returns:
            Exact reconstructed surface byte span.

        Raises:
            IndexError: If ``p0`` or ``p2`` is out of bounds for the
                configured vocabulary or suffix table.
        """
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
        """Encode a single pre-segmented chunk into one or more 4-tuples.

        Checks ``or`` root + suffix factoring first (verifying exact
        reconstruction to guarantee zero gauge collisions), then exact
        ``either`` anchors, then greedy longest ``either`` sub-spans with
        ``nor`` single-byte escape.

        Args:
            ch: Raw byte chunk produced by ``CHUNK_RE``.

        Returns:
            List of ``(p0, p1, p2, p3)`` token tuples reconstructing ``ch``.
        """
        lead_space = 1 if ch.startswith(b" ") else 0
        core = ch[1:] if lead_space else ch
        if len(core) >= 2 and core.isascii():
            base = core[:-2] if core.endswith(b"'s") else core
            if base.isalpha():
                case_mode = -1
                if base.islower() and (
                    not core.endswith(b"'s") or core[-1:] == b"s"
                ):
                    case_mode = 0
                elif (
                    len(base) >= 2
                    and base[:1].isupper()
                    and base[1:].islower()
                ):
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
                            stem_len = len(lower_core) - len(suf)
                            if lower_core.endswith(suf) and stem_len >= 2:
                                rid = self.or_root_to_id.get(
                                    lower_core[:-len(suf)]
                                )
                                if rid is not None:
                                    p0_hit, p2_hit = rid, suf_idx
                                    break
                    if (
                        p0_hit >= 0
                        and self.reconstruct_tuple(p0_hit, p1, p2_hit) == ch
                    ):
                        return [
                            (p0_hit, p1, p2_hit, lens_scale_1_3_5_12(len(ch)))
                        ]

        eid = self.either_to_id.get(ch)
        if eid is not None:
            return [(eid, 0, 0, lens_scale_1_3_5_12(len(ch)))]

        res: list[tuple[int, int, int, int]] = []
        i, n = 0, len(ch)
        while i < n:
            matched = False
            max_span = min(self.max_either_len, n - i)
            for length in range(max_span, 1, -1):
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
        """Encode an arbitrary byte sequence into Cowan-4 token tuples.

        Args:
            data: Input byte sequence (valid UTF-8 or arbitrary raw bytes).

        Returns:
            List of ``(p0, p1, p2, p3)`` token tuples.
        """
        out: list[tuple[int, int, int, int]] = []
        for ch in CHUNK_RE.findall(data):
            out.extend(self._encode_chunk(ch))
        return out

    def decode(self, tuples: list[tuple[int, int, int, int]]) -> bytes:
        """Decode a sequence of Cowan-4 token tuples back to raw bytes.

        Args:
            tuples: Sequence of ``(p0, p1, p2, p3)`` token tuples.

        Returns:
            Reconstructed raw byte sequence.

        Raises:
            IndexError: If any tuple contains an out-of-range ``p0`` or
                ``p2`` identifier.
        """
        return b"".join(
            self.reconstruct_tuple(p0, p1, p2)
            for (p0, p1, p2, _) in tuples
        )

    def mode_of(self, p0: int) -> str:
        """Return the routing mode name for a given ``p0`` identifier.

        Args:
            p0: Primary vocabulary identifier.

        Returns:
            ``"nor"`` for raw byte escapes, ``"or"`` for factored stems, or
            ``"either"`` for flat structural/frequent anchors.
        """
        if p0 < self.or_start:
            return "nor"
        if p0 < self.or_end:
            return "or"
        return "either"


def run_smoke() -> dict:
    """Run the offline lossless bijection, zero-gauge, and Cowan-4 audit.

    Exercises all 256 byte values, malformed UTF-8 sequences, multilingual
    Unicode text (Greek, Arabic, CJK, emoji), XML tags, and morphological
    word variants against ``GutenbergsManifoldTokenizer`` and
    ``ucd_prior_vector``.

    Returns:
        Dictionary containing pass/fail booleans, collision counts,
        elapsed milliseconds, and a deterministic SHA-256 digest over all
        non-timing fields.
    """
    t0 = time.perf_counter()
    tok = GutenbergsManifoldTokenizer()
    multilingual = (
        "Greek: \u03bc\u1fc6\u03bd\u03b9\u03bd"
        " | Arabic: \u0645\u0631\u062d\u0628\u0627"
        " | CJK: \u65e5\u672c\u8a9e"
        " | Emoji: \U0001f412"
    ).encode("utf-8")
    cases = [
        bytes(range(256)),
        b"\xff\xfe\x80\x81\xc0\xaf\xed\xa0\x80 invalid utf8 \x00\x01",
        multilingual,
        (
            b"<page>Printing printed PRINTED printer print's models "
            b"modeling walked WALKING [K:KEV412=9081]</page>"
        ),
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
            bounds_ok = (
                len(t) == 4
                and 0 <= t[1] < N_P1
                and 0 <= t[2] < N_P2
                and 0 <= t[3] < N_P3
            )
            if not bounds_ok:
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


def main() -> None:
    """Parse CLI arguments and run requested standalone verification tasks.

    Raises:
        SystemExit: Exits with status code 1 if ``--run-smoke`` fails any
            hard invariant check.
    """
    ap = argparse.ArgumentParser(
        description=(
            "Gutenberg's Manifold standalone reference and smoke verifier."
        )
    )
    ap.add_argument(
        "--run-smoke",
        action="store_true",
        help="Run lossless UTF-8 bijection and Cowan-4 smoke audit.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON output path.",
    )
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
