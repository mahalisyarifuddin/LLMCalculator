# LLMCalculator Audit Summary

Bahasa Indonesia: [AUDIT-id.md](AUDIT-id.md). Full original reports: `git log -- AUDIT.md`, last complete set at `228ba94`.

## 1. Scope and invariants

- Estimates the **largest plausible open-weight model** that fits in one device's memory, plus **one active KV-cache context**. Not an inference-server planner.
- **Offline single file:** no URL/hash state, no storage, no network calls, no permalinks. State lives in memory only.
- **Units:** UI says "GB", math uses binary GiB.
- **Bilingual UI** (EN / ID) with matching text keys.

## 2. Memory math

```text
weight GiB = params (B) × 1e9 × bytes per param × 1.05 ÷ 2^30
KV bytes   = 2 (K,V) × layers × context × KV heads × head dim × bytes per element
```

- Bytes/param: BF16 2.0, FP8 1.0, Q8_0 1.06, Q6_K 0.83, Q5_K_M 0.69, Q4_K_M/GPTQ-4 0.60, NVFP4 0.56, MXFP4 0.53, Q3_K_M 0.46, Q2_K 0.41.
- Newer architectures store far less KV. Each anchor carries an exact cache shape: MLA latent, sliding-window (SWA) layers, linear/Mamba/KDA/GDN state, indexed or compressed attention.
- Spot check, 8,192 tokens FP16: 8B Llama-class = 1.000 GiB; 70B = 2.500 GiB; Command R+ class = 24.000 GiB.

## 3. Auto-estimate anchors

- `auto` has **123 anchors** (0.35B–2.8T), merged from every release. Interpolation is between neighbouring anchors.
- **31 family curves** (dropdown): same geometry, split by family. Changing family resets attention to `auto`.
- Unknown attention falls back by hidden size and layer count (7168 & ≥61 layers → MLA; 2880 → GQA-8/64; small hidden → GQA-4; else GQA-8).
- Geometry comes from verified configs (HF `config.json` / native `params.json`). Where only a release summary exists, the entry is marked as an estimate in the source comment.
- Checked but not anchored: closed or API-only models (Qwen3.7, MiniMax M4 until weights ship, Muse Spark 1.2/1.3), non-LLM models (Sand AI MAGI-2 video, MiniMax H3), and undisclosed geometry (Kimi K2.8 Preview, Gemma 4 12B).

## 4. Verification

- `node --check` on the extracted script.
- Headless harness across all families at 4, 24 and 128 GB: all fit and report KV.
- Sweep: anchors sorted, unique and positive; dropdown values match family keys; EN/ID keys match.
- Reference point: `auto`, 24 GB, Q4, 32K ≈ **38.0B** (earlier 37.2B, shifted by the new anchors).
- Offline-policy scan: no storage, fetch, or location API in the script.

## 5. Key sources

- Hugging Face `config.json` / `params.json` for each anchored model (repo names in the HTML comments).
- Vendor release notes and license texts for parameter counts, context, and license.
