# Gutenberg's Manifold (`gutenbergs-manifold`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

## Plain-English Overview

- **Who:** Published by Atlas 3D Support Solutions (`Atlas3DSS`) for ML systems engineers and researchers studying tokenization, lossless text compression, and KV-cache memory efficiency.
- **What:** A standalone Python 3 reference implementation (`gutenbergs_manifold.py`) of a lossless (`H(Z | X) = 0`, zero gauge collisions) manifold-aware tokenizer, bundled with frozen pre-registrations and live-silicon falsification records (`evidence/`). It separates on-disk open-source linguistic priors (`0` GPU VRAM) from compact GPU representations via `either`/`or`/`nor` routing and a hard Cowan-4 (`<= 4`) partial cap (`p0` canonical root/anchor, `p1` signed boundary/case charge, `p2` 2D morphological spin, `p3` `1/3/5/12` span-scale lens), paired with a conditional `t > 0` micro-loop that fires only after `p0` lands in `or` mode.
- **Where:** Standalone repository (`Atlas3DSS/gutenbergs-manifold`). The reference tokenizer, unit tests, smoke verifier, and SHA-256 manifest run locally offline on CPU using only the Python 3 standard library. Archived 5.8M and 124M neural training and Triton kernel audits in `evidence/` were executed on a single local `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` GPU.
- **When:** Reference implementation, pre-registrations, and live-silicon measurements were completed in December 2026 (`2026-12-20`) and sealed under append-only `SHA256SUMS.txt` digests.
- **Why:** Standard flat BPE tokenizers waste vocabulary slots duplicating case, whitespace, and regular morphological variants of the same root while forcing neural weights to memorize linguistic, phonetic, and structural priors in GPU VRAM. Meanwhile, naive parallel factored heads leak mutual information (`+0.218 bpb`), and branchy per-token GPU KV masks run slower than tiled `Dense Uniform INT4` FlashDecoding. This repository measures where factored manifold tokenization wins on bits-per-byte (`bpb`) and training wall-clock time (`2.0x` speedup to `<= 1.278 bpb` at `124M`) and records where it fails on decode latency, compression ratio, or kernel throughput.
- **What-Not:** Not a production LLM pretraining suite or a drop-in replacement for `tiktoken` or `sentencepiece`. The shipped Python code covers the standalone tokenizer, corpus fitter, UCD prior helper, and bijection verifier; the archived PyTorch/Triton training logs in `evidence/` are sealed empirical artifacts rather than a runnable GPU trainer. Multiple pre-registered hypotheses failed live-silicon kill gates (`0/4` in `4SWITCH-02`, `2/5` in `NANOGPT-124M-01`, `2/7` strict `PASS` with `K5` split in Stage 2) and remain permanently logged as falsified.

---

## Target System, Data Provenance & How to Reproduce

### Target System & Runtime Requirements

- **Standalone Reference Code & Offline Verification (Included):**
  - **OS:** Linux, macOS, or Windows (tested on Linux).
  - **Python:** `>= 3.10` (declared in `pyproject.toml`; verified on Python `3.12.3`).
  - **CPU / RAM / GPU:** Any 64-bit CPU, `< 100 MB` RAM, no GPU required.
  - **Dependencies:** Zero third-party runtime packages (`dependencies = []`, Python 3 standard library only). `setuptools>=68.0,<80.0` is required only if building a wheel or editable install.
- **Archived Live-Silicon Studies (`evidence/`):**
  - **Hardware:** Executed on Linux with one `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` GPU (BF16 Tensor Cores, tiled `BLOCK_T=64` Triton FlashDecoding, `pynvml` energy telemetry).
  - **Scope Note:** External training corpora, linguistic lexicon tables, and GPU training scripts are not redistributed in this standalone repository; their exact SHA-256 digests, hyperparameters, pre-registration rules, and raw outputs are pinned inside `evidence/`.

### Data Provenance & Exact Limitations

- **On-Disk Open-Source Linguistic Priors (`504,752` union known words, `0` GPU VRAM, SHA-256 pinned in `evidence/`):**
  - `PanPhon` (`panphon_ipa_all_csv`, `sha256=bb21483e...`, `5,737` IPA symbols)
  - `PHOIBLE` (cross-linguistic phonological inventories)
  - `WikiPron` (`wikipron_eng_latn_us_broad_tsv`, `sha256=f304b8f0...`, `372,647` words)
  - `CMUdict` (`cmudict_dict`, `sha256=81917843...`, `117,493` words)
  - `WOLD` v4.2 (`wold_v42_forms_csv`, `sha256=2a7e5f5b...`, `20,957` words)
  - `Lexique 3.83` (`lexique383_fra_tsv`, `sha256=637ba37a...`, `77,804` words)
  - `Unicode UCD` (via Python standard library `unicodedata`)
- **Training & Evaluation Corpora (SHA-256 pinned in `evidence/`):**
  - `enwik8` (`sha256=2b49720e...`): `enwik8[0:12_000_000]` train slice plus `20%` synthetic `K=16` associative-recall curriculum (`<= 380` tokens inside `SEQ=512`, disjoint train/eval keys), evaluated on `enwik8[90_000_000:90_131_072]` (`131,072` raw UTF-8 bytes).
  - `FineWeb-Edu` (`karpathy/fineweb-edu-100b-shuffle`, rev `4c8f30d6756da75362432a4d5569e1b229263b71`): `shard_00000.parquet` (`sha256=6a3450ea...`) training stream and strictly unseen `shard_00001.parquet` (`sha256=30a72934...`, first `1,000,000` raw UTF-8 bytes) evaluation slice.
  - Post-cutoff out-of-distribution prose (`uncheatable_eval_dec2026_v1.jsonl`, `sha256=3dbd7d9d...`): all `57` documents (`67,898` raw UTF-8 bytes).
- **Exact Limitations:**
  - The standalone `gutenbergs_manifold.py` module ships a compact `56`-root built-in ASCII lexicon (`DEFAULT_LEXICON_ROOTS`), corpus fitting (`fit_from_corpus`), and an `8`-dim Unicode UCD prior (`ucd_prior_vector`). Non-ASCII scripts, punctuation, and unindexed words fall back to `either` anchors or `nor` single bytes, keeping lossless bijection intact at lower compression on unseen scripts.
  - Neural measurements are bounded to `5.8M` (`2,500` steps) and `124M` (`65.5M` tokens and a `1`-epoch `240 MB` stream) on a single GPU and do not establish multi-billion-parameter scaling laws.
  - Unfused multi-head `B=1` decode remains `1.16x` to `1.42x` slower per UTF-8 byte than Flat BPE, `d_head=64` Two-Bucket Triton KV lost to `Dense Uniform INT4` (`0.64x` to `0.69x`), `8x8` glyph DCT failed the two-font collision audit (`13.25%` within-font, `89.16%` cross-font mismatch), and `124M / 240 MB` checkpoints scored `0/6` top-25 semantic target hits on the Grassmannian retrieval probe.

### How to Reproduce (Offline Commands)

Run directly from a clean checkout with Python `>= 3.10` (no virtual environment or network access required):

```bash
# 1. Run offline unit tests (4/4 tests)
python3 -B -m unittest discover -s tests -p 'test_*.py' -v

# 2. Run standalone lossless bijection, zero-gauge, and Cowan-4 smoke audit
python3 -B gutenbergs_manifold.py --run-smoke

# Optional: write a fresh receipt to a temporary file without modifying the tracked smoke_receipt.json
python3 -B gutenbergs_manifold.py --run-smoke --out /tmp/smoke_receipt.json

# 3. Verify SHA-256 integrity across all tracked repository files (15/15 verified)
sha256sum -c SHA256SUMS.txt
```

Optional editable install (requires `setuptools>=68.0,<80.0`):

```bash
pip install --no-build-isolation --no-deps -e .
gutenbergs-manifold --run-smoke
```

---

## Technical Reference & Evidence Archive

Every empirical claim below is pinned to frozen `0444` pre-registrations and live `NVIDIA RTX PRO 6000 Blackwell` results bundled in `evidence/`.

<details>
<summary>Architecture Taxonomy & Opt-In Integration Hooks</summary>

### Architecture Taxonomy

- **`Gutenberg's Manifold` (this repository):** Ground-up manifold-aware tokenization and manifold-aware training framework uniting on-disk open linguistic priors with bounded partial factoring.
- **`Plato's Lenses`:** Subspace manifold filter/lens pyramid (`1 / 3 / 5 / 12` span scales, hard Cowan-4 `<= 4` fractionalization cap, signed partial charge + 2D `SO(2)` morphological/RoPE spin).
- **`Plato's Crayons`:** Flat-space BPE tokenizer and exact primary-source flat-map anchors (`either` structural subwords and `nor` lossless raw-byte escapes).
- **`Plato's Voice Box`:** Acoustic and phonetic manifold extension using the same `PanPhon` / `PHOIBLE` articulatory coordinates for speech alignment and synthesis.

### Opt-In Integration Hooks

All code, tests, evidence JSONs, and checksums run standalone with zero vendor lock-in:

- **Standalone local verification:** Run `python3 -B -m unittest discover -s tests -p 'test_*.py' -v` and `sha256sum -c SHA256SUMS.txt` (`15` verified files; `16` tracked total including `SHA256SUMS.txt`).
- **Optional local inference (`atlas-ingine`):** Surviving primitives that pass binary live-silicon kill gates are routed to [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (`Dense Uniform INT4` FlashDecoding remains the default KV kernel; non-passing KV layouts are held out).
- **Optional verification and omni-modal tools (`omni`):** Users evaluating the `O(1)` Verified-Ledger host coupling (`Section 1`) or modular authorization and decision primitives can inspect [`Atlas3DSS/atlas-verified-ledger`](https://github.com/Atlas3DSS/atlas-verified-ledger), [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966), and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet); standalone and opt-in with zero forced workflow.
- **Sister Repositories:** [`Atlas3DSS/monkey-fleas`](https://github.com/Atlas3DSS/monkey-fleas) (sub-MB Fleas, bit-exact 32-bit rANS packing, `Q16.32` error-feedback integer online adaptation, `O(1)` Verified-Ledger host coupling), [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis), [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench), and [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench).

</details>

<details>
<summary>1. Ground-Up Equal-FLOP 4-Switch Audit (PVFT-MANIFOLD-TOKENIZER-4SWITCH-02, 5.8M Twins, 0/4 PASS)</summary>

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

</details>

<details>
<summary>2. Popped Nogoods Locked Permanently</summary>

1. **Blind parallel partial prediction at `t == 0`:** Predicting `(p0, p1, p2)` simultaneously without conditioning on `p0` leaked **`+0.2180 bpb`** (`v1` measurement). Only condition `(p1, p2)` after `p0` lands (`t > 0`), and fire the micro-loop strictly on `or` tokens.
2. **Per-token `if (mask)` branches inside GPU decode attention (`0.73x` slower) and `d_head=64` Two-Bucket Triton KV (`0.64x` to `0.69x` slower):** At `d_head=64`, tiled `Dense Uniform INT4` FlashDecoding already runs in `37.1 us` (`ctx=2048`), which is instruction/launch-bound rather than HBM-bound. Keep `Dense Uniform INT4` FlashDecoding as the default KV kernel and harvest Gutenberg's Manifold gains at the tokenizer and training layer.

</details>

<details>
<summary>3. Prose-Scale 124M modded-nanogpt Twin Verification (PVFT-GUTENBERG-NANOGPT-124M-01, FineWeb-Edu, 2/5 PASS)</summary>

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

</details>

<details>
<summary>4. Stage 2 Measured Silicon Results (PVFT-GUTENBERG-EITHER-FIX-WALLCLOCK-AND-SUBSPACE-KNOB-01, 2/7 strict PASS)</summary>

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

</details>
