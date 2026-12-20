"""Offline unit tests for Gutenberg's Manifold reference tokenizer."""

import unittest

from gutenbergs_manifold import (
    GutenbergsManifoldTokenizer,
    N_P1,
    N_P2,
    N_P3,
    run_smoke,
    ucd_prior_vector,
)


class TestGutenbergsManifold(unittest.TestCase):
    """Unit test suite for bijection, zero-gauge, factoring, and smoke runs."""

    def test_lossless_bijection_and_zero_gauge(self) -> None:
        """Verify lossless byte round-trip and H(Z|X) = 0 uniqueness."""
        tok = GutenbergsManifoldTokenizer()
        multilingual = (
            "Multilingual: \u03bc\u1fc6\u03bd\u03b9\u03bd"
            " \u0645\u0631\u062d\u0628\u0627"
            " \u65e5\u672c\u8a9e"
        ).encode("utf-8")
        samples = [
            b"",
            bytes(range(256)),
            b"\xff\xfe\x80\x81\xc0\xaf invalid utf8 \x00",
            multilingual,
            (
                b"<page>Print prints printed printing Printer's "
                b"PRINTED walking Walked</page>"
            ),
            b"[K:KEV412=9081] Q:KEV412=9081;",
        ]
        for raw in samples:
            encoded = tok.encode(raw)
            decoded = tok.decode(encoded)
            self.assertEqual(decoded, raw)
            # H(Z|X) = 0 canonical uniqueness check
            self.assertEqual(tok.encode(decoded), encoded)

    def test_or_root_morphological_factoring(self) -> None:
        """Verify 9 surface variants collapse to 1 canonical ``or`` root."""
        tok = GutenbergsManifoldTokenizer()
        variants = [
            b"print",
            b" print",
            b"Print",
            b" Print",
            b"PRINT",
            b" printed",
            b" printing",
            b" printer",
            b" Print's",
        ]
        roots = set()
        for v in variants:
            tups = tok.encode(v)
            self.assertEqual(
                len(tups),
                1,
                f"Expected single factored tuple for {v!r}, got {tups}",
            )
            p0, p1, p2, p3 = tups[0]
            self.assertEqual(tok.mode_of(p0), "or")
            self.assertTrue(
                0 <= p1 < N_P1 and 0 <= p2 < N_P2 and 0 <= p3 < N_P3
            )
            roots.add(p0)
        # All 9 surface variants collapse to 1 shared canonical root ID.
        self.assertEqual(len(roots), 1)

    def test_fit_from_corpus_bijection(self) -> None:
        """Verify corpus-fitted tokenizers preserve exact bijection."""
        corpus = (
            b"The printer printed books and letters. "
            b"Letters and books moved across borders. "
        ) * 20
        tok = GutenbergsManifoldTokenizer.fit_from_corpus(
            corpus,
            max_or_roots=64,
            max_either_anchors=64,
        )
        tups = tok.encode(corpus)
        self.assertEqual(tok.decode(tups), corpus)
        self.assertEqual(tok.encode(tok.decode(tups)), tups)

    def test_ucd_prior_and_smoke(self) -> None:
        """Verify 8-dim UCD prior output and passing standalone smoke audit."""
        v = ucd_prior_vector(b"Gutenberg1450")
        self.assertEqual(len(v), 8)
        smoke = run_smoke()
        self.assertTrue(smoke["all_passed"])
        self.assertEqual(smoke["mismatches"], 0)
        self.assertEqual(smoke["gauge_collisions"], 0)


if __name__ == "__main__":
    unittest.main()
