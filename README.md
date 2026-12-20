# Gutenberg's Manifold (`gutenbergs-manifold`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

## Plain Overview

- **What breaks without it:** Standard flat BPE tokenizers waste vocabulary slots duplicating case, whitespace, and regular morphological variants of the same root while forcing neural weights to memorize dense linguistic, phonetic, and structural priors inside expensive GPU VRAM. Meanwhile, naive parallel factored heads leak mutual information (`+0.218 bpb`), and branchy per-token GPU KV masks run slower than tiled `Dense Uniform INT4` FlashDecoding.
- **What it does:** Ships a standalone, lossless (`H(Z | X) = 0`, zero gauge collisions) **manifold-aware tokenizer** and empirical falsification log that separates **on-disk dense open-source linguistic priors (`0` GPU VRAM)** (`PanPhon`, `PHOIBLE`, `WikiPron`, `CMUdict`, `WOLD v4.2`, `Lexique 3.83`, `Unicode UCD`) from compact GPU representations via `either`/`or`/`nor` routing and a hard Cowan-4 (`<= 4`) partial cap (`p0` canonical root/anchor, `p1` signed boundary/case charge, `p2` 2D morphological spin, `p3` `1/3/5/12` span-scale lens), paired with a conditional `t > 0` micro-loop that fires only after `p0` lands in `or` mode.
- **How to use it:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` (`4/4` tests), `python3 -B gutenbergs_manifold.py --run-smoke --out smoke_receipt.json`, and `sha256sum -c SHA256SUMS.txt` (`12/12` files) offline using Python 3 stdlib.

### Architecture Taxonomy

- **`Gutenberg's Manifold` (this repository):** Ground-up manifold-aware tokenization and manifold-aware training framework uniting on-disk open linguistic priors with bounded partial factoring.
- **`Plato's Lenses`:** Subspace manifold filter/lens pyramid (`1 / 3 / 5 / 12` span scales, hard Cowan-4 `<= 4` fractionalization cap, signed partial charge + 2D `SO(2)` morphological/RoPE spin).
- **`Plato's Crayons`:** Flat-space BPE tokenizer and exact primary-source flat-map anchors (`either` structural subwords and `nor` lossless raw-byte escapes).
- **`Plato's Voice Box`:** Acoustic and phonetic manifold extension using the same `PanPhon` / `PHOIBLE` articulatory coordinates for speech alignment and synthesis.

### Opt-In Integration Hooks

All code, tests, evidence JSONs, and checksums run standalone with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` and `sha256sum -c SHA256SUMS.txt` (`12` verified files; `13` tracked total including `SHA256SUMS.txt`).
- **Optional local inference (`atlas-ingine`):** Surviving primitives that pass binary live-silicon kill gates are routed to [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (`Dense Uniform INT4` FlashDecoding remains the default KV kernel; non-passing KV layouts are held out).
- **Optional verification and omni-modal tools (`omni`):** Users evaluating the `O(1)` Verified-Ledger host coupling (`Section 1`) or modular authorization and decision primitives can inspect [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); standalone and opt-in with zero forced workflow.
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

## Stage 2 Measured Silicon Results (`PVFT-GUTENBERG-EITHER-FIX-WALLCLOCK-AND-SUBSPACE-KNOB-01`)

Hypothesis summary bundled in [`evidence/PREREG_GUTENBERG_EITHER_FIX_WALLCLOCK_SUBSPACE_KNOB_01.json`](evidence/PREREG_GUTENBERG_EITHER_FIX_WALLCLOCK_SUBSPACE_KNOB_01.json) (`sha256=23e1790b`, `K1` to `K6`); executed on `NVIDIA RTX PRO 6000 Blackwell` (`2,399.1s`) under frozen silicon pre-registration `prereg_sha256=5663b691` (adding bonus gate `K7` across `4` arms on a `1`-epoch `240 MB` UTF-8 FineWeb-Edu stream with byte-keyed cosine LR and `pynvml` GPU Joules; public results bundled in [`evidence/pvft_gutenberg_either_fix_wallclock_knob_01_public.json`](evidence/pvft_gutenberg_either_fix_wallclock_knob_01_public.json), `sha256=cbf85c81`):

| Arm (`1`-epoch `240 MB` UTF-8 stream) | Params | Train `s` / `kJ` | FineWeb `1 MB` BF16 `bpb` | Dense INT4 `bpb` | Dec 2026 OOD `bpb` | `B=1` `ms/UTF-8 B` | `CKA` (`prior` vs raw / eff) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat_bpe_50k_baseline` | `123.6M` | `411.9s / 204.2 kJ` | `1.30558` | `1.30736` | `2.69647` | **`1.5023`** | n/a |
| `gutenberg_50k_fixed` | `124.0M` | `474.6s / 235.6 kJ` | `1.26991` | `1.27273` | `2.79284` | `2.0402` | `0.0595 / 0.9112` |
| `gutenberg_16k_pixel_dct` | **`98.0M` (`-20.7%`)** | `429.4s / 212.3 kJ` | **`1.25960`** (`-0.0460`) | `1.26286` | **`2.64197`** (`-0.0545`) | `2.1301` | `0.1120 / 0.9710` |
| `gutenberg_16k_random_prior` | **`98.0M` (`-20.7%`)** | `426.9s / 211.1 kJ` | `1.26039` (`-0.0452`) | **`1.26242`** | `2.67911` (`-0.0174`) | `2.0165` | `0.0523 / 0.7291` |

**Strict Binary Kill-Gate Verdicts (`2/7` strict PASS, `5/7` FLOP, honest splits reported):**
- **`K1` (`either_bpe` fix): `FLOP`** (`nor` fell `4.9x` from `18.10% -> 3.72%`, `0/0` bijection/gauge collisions, Dec 2026 compression beat Flat `+11.6%` at `2.627` vs `2.354 B/tok`, but FineWeb `5.302 B/tok = 0.888x` missed `>= 0.98x` and `nor <= 2%`).
- **`K2` (equal wall-clock/Joules + `B=1` latency): `FLOP`** (at matched `339s / 168 kJ`, `gutenberg_16k_pixel_dct` already reached `1.2795` vs Flat's final `1.2999` at `411s / 204 kJ` and beat Flat on BOTH FineWeb `-0.0460 bpb` and Dec 2026 `-0.0545 bpb` with `20.7%` fewer params, **but** unfused multi-head `B=1` decode lost `1.42x` per byte: `2.130` vs `1.502 ms/UTF-8 B`).
- **`K3` (2-font `8x8` DCT + `CKA`): `FLOP`** (Pixel-DCT beat Random by `-0.03714 bpb` on Dec 2026 OOD, **but** `8x8` glyph DCT failed the two-font audit with `13.25%` within-font collisions, `89.16%` cross-font mismatch, and `19.28%` cross-script collisions, and raw token embeddings rotated away to `CKA = 0.112 < 0.20` while `effective_emb` stayed `0.971` pinned to the frozen step-0 prior).
- **`K4` (`CRUISE` + induction): `FLOP`** (`cruise_top1_acc = 91.19%`, `bigram_copy_induction = 27.65%`, **but** `H <= 1 bit` skip fraction was `3.72% < 15%` at `124M / 1`-epoch scale).
- **`K5` (`Subpart Grassmannian & Knob`): `PASS` in script, REPORTED AS SPLIT (`S=0`)** (`morph_toggle_fidelity = 1.000` across `24,000/24,000` toggles, `0` invalid UTF-8, `0` null leaks, live next-word entropy knob `-0.4843 bits` (`10.1165 -> 9.6322`), empty-pocket gap `0.1531`, **but `0/6` semantic target hits in top-25 for both Grassmannian and 1D vectors at `124M / 240 MB` scale**).
- **`K6` (`arXiv:2612.15100` Static vs Salted Dynamic `O(1)`): `PASS`** (static `<=16`-bit lookup `0.1315 us`; unseeded deterministic collapsed `232x` under crafted collisions to `p99 = 1014` probes; logged-seed Blake2b salted dynamic `O(1)` held `p99 = 7.0`, `0.872 us`, `1.000x` adversarial/random parity, bit-exact replay given seed).
- **`K7` (`vec4` `5 -> <=4` Lossless Spec-Decode): `FLOP` (split finding)** (vanilla lossless `Leviathan 2023` `vec4` tree gave real acceptance lift at `TV <= 4.14e-7`: FineWeb `2.78% -> 4.68%` (`+68.5%` rel), Dec 2026 `47.14% -> 55.76%` (`+18.3%` rel, `1.558 tok/pass`); **heuristic `5 -> 4` nogood draft pruning HURT** `-0.60 pp` on FineWeb and `-32.92 pp` on Dec 2026 (`55.76% -> 22.85%`) and is killed).

---

## Quickstart & Verification

```bash
python3 -B gutenbergs_manifold.py --run-smoke --out smoke_receipt.json
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
sha256sum -c SHA256SUMS.txt
```
