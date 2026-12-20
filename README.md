# Gutenberg's Manifold (`gutenbergs-manifold`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

## Plain Overview

- **What breaks without it:** Standard flat BPE tokenizers waste vocabulary slots duplicating case, whitespace, and regular morphological variants of the same root while forcing neural weights to memorize dense linguistic, phonetic, and structural priors inside expensive GPU VRAM. Meanwhile, naive parallel factored heads leak mutual information (`+0.218 bpb`), and branchy per-token GPU KV masks run slower than tiled `Dense Uniform INT4` FlashDecoding.
- **What it does:** Ships a standalone, lossless (`H(Z | X) = 0`, zero gauge collisions) **manifold-aware tokenizer** and empirical falsification log that separates **on-disk dense open-source linguistic priors (`0` GPU VRAM)** (`PanPhon`, `PHOIBLE`, `WikiPron`, `CMUdict`, `WOLD v4.2`, `Lexique 3.83`, `Unicode UCD`) from compact GPU representations via `either`/`or`/`nor` routing and a hard Cowan-4 (`<= 4`) partial cap (`p0` canonical root/anchor, `p1` signed boundary/case charge, `p2` 2D morphological spin, `p3` `1/3/5/12` span-scale lens), paired with a conditional `t > 0` micro-loop that fires only after `p0` lands in `or` mode.
- **How to use it:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` (`4/4` tests), `python3 -B gutenbergs_manifold.py --run-smoke --out smoke_receipt.json`, and `sha256sum -c SHA256SUMS.txt` offline using Python 3 stdlib.

### Architecture Taxonomy

- **`Gutenberg's Manifold` (this repository):** Ground-up manifold-aware tokenization and manifold-aware training framework uniting on-disk open linguistic priors with bounded partial factoring.
- **`Plato's Lenses`:** Subspace manifold filter/lens pyramid (`1 / 3 / 5 / 12` span scales, hard Cowan-4 `<= 4` fractionalization cap, signed partial charge + 2D `SO(2)` morphological/RoPE spin).
- **`Plato's Crayons`:** Flat-space BPE tokenizer and exact primary-source flat-map anchors (`either` structural subwords and `nor` lossless raw-byte escapes).
- **`Plato's Voice Box`:** Acoustic and phonetic manifold extension using the same `PanPhon` / `PHOIBLE` articulatory coordinates for speech alignment and synthesis.

### Opt-In Integration Hooks

All code, tests, evidence JSONs, and checksums run standalone with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` and `sha256sum -c SHA256SUMS.txt`.
- **Optional local inference (`atlas-ingine`):** Surviving primitives that pass binary live-silicon kill gates are routed to [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (`Dense Uniform INT4` FlashDecoding remains the default KV kernel; non-passing KV layouts are held out).
- **Sister Repositories:** [`Atlas3DSS/monkey-fleas`](https://github.com/Atlas3DSS/monkey-fleas) (sub-MB Fleas, bit-exact 32-bit rANS packing, `Q16.32` error-feedback integer online adaptation, `O(1)` Verified-Ledger host coupling), [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis), [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench), and [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench).

---

## Measured Live-Silicon Results & Honest Falsifications (`S = 0`)

Every claim below is pinned to frozen `0444` pre-registrations and live `NVIDIA RTX PRO 6000 Blackwell` evidence bundled in `evidence/`.

### 1. Ground-Up Equal-FLOP 4-Switch Audit (`PVFT-MANIFOLD-TOKENIZER-4SWITCH-02`, `5.8M` Twins, `2,500` Steps, `4,096` `p0` Vocab)

Bundled in [`evidence/PREREG_MANIFOLD_TOKENIZER_4SWITCH_02.json`](evidence/PREREG_MANIFOLD_TOKENIZER_4SWITCH_02.json) and [`evidence/pvft_manifold_tokenizer_4switch_02_results.json`](evidence/pvft_manifold_tokenizer_4switch_02_results.json) (`504,752` real OSS linguistic words loaded in `4.68s` at `0` GPU VRAM; real `uint8` 2xINT4 nibble bit-packing; `BLOCK_T=64` tiled Blackwell Triton FlashDecoding kernels with `0.0` numerical parity error):

| Metric (`131,072` B held-out `enwik8` + `67,898` B post-cutoff Dec 2026) | `Plato's Crayons` (Flat BPE 4096) | `Gutenberg's Manifold` (v2, 4096 `p0`) | Finding |
|---|---:|---:|---|
| Lossless UTF-8 bijection & `H(Z \| X) = 0` gauge collisions | `0` / `0` | **`0` / `0`** | Exact canonical round-trip verified |
| Held-out `enwik8` BF16 `bpb` | `1.94856` | **`1.84348`** | **`-0.10508 bpb` win** at matched steps |
| Held-out `enwik8` real `uint8` compressed KV `bpb` | `1.95488` (`64.5 B`, `25.2%`) | **`1.84514`** (`55.3 B`, `21.6%`) | **`-0.10974 bpb` (`281x` MDL rent ROI)** |
| Held-out `enwik8` + byte-matched (`>= 8 B`) `O(1)` VL Host | `1.91901` (`27.3%` hit acc) | **`1.81216`** (`34.0%` hit acc) | **`-0.10685 bpb` win** |
| Combined `enwik8` + OOD Dec 2026 2-part MDL `bpb` | `2.94826` | **`2.91055`** | **`-0.03771 bpb` net win** |
| Unseen OOD Dec 2026 prose `bpb` (trained on Wikipedia XML only) | **`4.72047`** | `4.83022` | `+0.1098 bpb` OOD gap (motivates FineWeb 124M test) |
| `BLOCK_T=64` Triton FlashDecoding (`ctx=2048`, `B=1` / `B=16`) | **`0.0371 ms` / `0.0405 ms`** | `0.0578 ms` / `0.0588 ms` (`0.64x`/`0.69x`) | **FALSIFIED:** `Dense INT4` wins at `d_head=64` |
| End-to-end `B=1` `ms / raw UTF-8 byte` (`3.43` vs `3.23 B/tok`) | **`1.1675 ms/B`** | `1.3565 ms/B` (`1.162x`) | Needs 50K vocab to exceed Flat `B/tok` |

**Binary Kill-Gate Verdicts (`v2`):** **`0/4` `PASS` (`SW1` to `SW4` = `FLOP`).**

### 2. Popped Nogoods Locked Permanently

1. **Blind parallel partial prediction at `t == 0`:** Predicting `(p0, p1, p2)` simultaneously without conditioning on `p0` leaked **`+0.2180 bpb`** (`v1` measurement). Only condition `(p1, p2)` after `p0` lands (`t > 0`), and fire the micro-loop strictly on `or` tokens.
2. **Per-token `if (mask)` branches inside GPU decode attention (`0.73x` slower) and `d_head=64` Two-Bucket Triton KV (`0.64x` to `0.69x` slower):** At `d_head=64`, tiled `Dense Uniform INT4` FlashDecoding already runs in `37.1 us` (`ctx=2048`), which is instruction/launch-bound rather than HBM-bound. Keep `Dense Uniform INT4` FlashDecoding as the default KV kernel and harvest Gutenberg's Manifold gains at the tokenizer and training layer.

### 3. Prose-Scale `124M` `modded-nanogpt` Twin Verification (`PVFT-GUTENBERG-NANOGPT-124M-01`, `FineWeb-Edu`, `2/5` `PASS`)

Bundled in [`evidence/PREREG_GUTENBERG_NANOGPT_124M_01.json`](evidence/PREREG_GUTENBERG_NANOGPT_124M_01.json) (`sha256=3b77835d`) and [`evidence/pvft_gutenberg_nanogpt_124m_01_results.json`](evidence/pvft_gutenberg_nanogpt_124m_01_results.json) (`sha256=a0b9a19c`, `12L`, `d=768`, `d_head=128`, `Muon + AdamW`, `50,257` vocab, `2,000` steps = `65.5M` tokens per twin on `NVIDIA RTX PRO 6000 Blackwell`, `1,995.9s`):

| Metric (`1,000,000` B unseen `FineWeb-Edu` `shard_00001` + `67,898` B post-cutoff Dec 2026) | `Plato's Crayons` (`Flat BPE 50K`) | `Gutenberg's Manifold 50K` | Finding |
|---|---:|---:|---|
| Tokenizer build time (`30 MB` prose) / `H(Z \| X) = 0` collisions | `459.9s` / `0` | **`9.17s` (`50x` faster) / `0`** | Exact canonical round-trip verified |
| Wall-clock time to `<= 1.278 bpb` on `FineWeb-Edu` | `671.8s` (`step 2000`: `1.2778`) | **`338.6s` (`step 1000`: `1.2755`)** | **`2.0x` wall-clock training speedup** |
| Final `FineWeb-Edu` `1 MB` held-out BF16 `bpb` (`step 2000`) | `1.29305` | **`1.21338`** | **`-0.07967 bpb` win** (`G2 PASS`) |
| Final `FineWeb-Edu` `2`-part MDL `bpb` (`1 GB` amortized, incl. prior table) | `1.66881` | **`1.59171`** | **`-0.07710 bpb` net win** (`G2 PASS`) |
| Real `uint8` bit-packed `Dense Uniform INT4` KV (`d_head=128`, `25%`) | `1.29560` | **`1.21660` (`+0.0032` drop)** | **`-0.07900 bpb` win** (`G5 PASS`) |
| Conditional `t > 0` parallel-after-root leak `I(p1; p2 \| h, p0)` | n/a | **`0.00017 bpb`** (`-0.00019` OOD) | `660x` lower than blind `t == 0` (`+0.218`) |
| Unseen Dec 2026 OOD `bpb` (`step 1500` / `step 2000`) | `2.7494` / **`2.7352`** | **`2.7396`** / `2.7731` | Beat Flat at `step 1500`; mild late-epoch overfit (`G3 FLOP`) |
| Compression `B/tok` (`FineWeb` / `Dec 2026` OOD) & `B=1` `ms/B` | **`5.97`** / `2.39` (`1.549 ms/B`) | `4.74` / **`2.69`** (`2.042 ms/B`, `1.32x`) | `nor = 18.1%` from isolated chunks (`G1`/`G4 FLOP`) |

**Binary Kill-Gate Verdicts (`124M`):** **`G2` (`124M` FineWeb prose `bpb` & 2-part MDL) = `PASS`**, **`G5` (real `uint8` `Dense INT4` KV robustness) = `PASS`**; **`G1`, `G3`, `G4` = `FLOP`** (root-caused to `18.1%` `nor` single-byte fallback inside chunk-isolated `either` BPE, while per-token `B=1` latency overhead was only `+4.6%`, `9.68 ms` vs `9.25 ms`, and OOD Dec 2026 compression beat Flat `+12.5%`).

---

## Pre-Registered Next Stage (`PVFT-GUTENBERG-EITHER-FIX-WALLCLOCK-AND-SUBSPACE-KNOB-01`)

Locked in [`evidence/PREREG_GUTENBERG_EITHER_FIX_WALLCLOCK_SUBSPACE_KNOB_01.json`](evidence/PREREG_GUTENBERG_EITHER_FIX_WALLCLOCK_SUBSPACE_KNOB_01.json) (`status: PRE_REGISTERED_UNRUN`, `S=0` until measured on silicon):

1. **Cross-Chunk `either_bpe` Fix (`K1`):** Allow cross-chunk punctuation/space BPE merges so `nor_byte_frac <= 0.02` and `B/tok >= 0.98 * Flat 50K` with `0` `H(Z|X)=0` collisions.
2. **Equal-Wallclock & Equal-Joule `bpb(s, J)` (`K2`, `K3`, `K4`):** Single-epoch `>500 MB` FineWeb-Edu stream (byte-keyed cosine LR, eliminating late-epoch overfit) comparing `Flat 50K`, `Gutenberg 50K`, and `Gutenberg 8K/16K + 8x8 Pixel-Glyph DCT` vs random orthogonal prior controls (hard gates: `>0.005 bpb` real vs permuted DCT, two-font CJK/Arabic `<1%` collision, step-2000 `CKA >= 0.20` on unseen scripts, packed-CRUISE `>=15% s/B` cut with intact calibration/induction).
3. **Subpart-Factorized Grassmannian Subspace Fusion & Live Manifold Thesaurus (`K5`):** Test reverse-manifold text authorship over `S_root (x) S_phonetic(PanPhon) (x) S_etymology(WOLD) (x) S_morphology(charge*spin) (x) S_glyph` using Grassmannian intersection (`S_A cap S_B`), span (`S_A (+) S_B`), and destructive orthogonal complement (`S_null^perp`) projected onto the exact `H(Z|X)=0` Flat Map for rare-word discovery, empty-pocket neologism/breakage probing, and next-concept/phrase/word steering.
4. **Static vs Dynamic Dictionary & Async RL Constraints (`K6`):** Per Yingchareonthawornchai & Zuzic (Dec 2026, `arXiv:2612.15100`, Lean-verified), deterministic `O(1)` lookup in `O(N)` words holds for static frozen tables (FKS 1984) and `<= log N + O(log log N)` short keys, whereas dynamic online intermediate-key inserts require seed-pinned randomized hashing (replay-deterministic given logged PRNG seed) or offline static rebuilds. Downstream async RL rollouts across heterogeneous quantized kernels adopt unclipped KL-regularized importance sampling (`REINFORCE-K`, Hu et al., Dec 2026, `arXiv:2612.27713`).

---

## Quickstart & Verification

```bash
python3 -B gutenbergs_manifold.py --run-smoke --out smoke_receipt.json
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```
