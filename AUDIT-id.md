# Ringkasan Audit LLMCalculator

English: [AUDIT.md](AUDIT.md). Laporan asli lengkap: `git log -- AUDIT-id.md`, set lengkap terakhir di `228ba94`.

## 1. Cakupan dan invarian

- Memperkirakan **model open-weight terbesar yang masuk** ke memori satu perangkat, beserta **satu konteks KV-cache aktif**. Bukan perencana server inferensi.
- **File tunggal offline:** tanpa state URL/hash, tanpa penyimpanan, tanpa panggilan jaringan, tanpa permalink. State hanya di memori.
- **Satuan:** UI menulis "GB", perhitungan memakai GiB biner.
- **UI dua bahasa** (EN / ID) dengan kunci teks yang sama.

## 2. Matematika memori

```text
bobot GiB = params (B) × 1e9 × byte per parameter × 1,05 ÷ 2^30
byte KV   = 2 (K,V) × lapisan × konteks × KV head × dimensi head × byte per elemen
```

- Byte per parameter: BF16 2,0, FP8 1,0, Q8_0 1,06, Q6_K 0,83, Q5_K_M 0,69, Q4_K_M/GPTQ-4 0,60, NVFP4 0,56, MXFP4 0,53, Q3_K_M 0,46, Q2_K 0,41.
- Arsitektur baru menyimpan KV jauh lebih sedikit. Setiap anchor membawa bentuk cache yang tepat: latent MLA, lapisan sliding-window (SWA), state linear/Mamba/KDA/GDN, atau attention terindeks/terkompresi.
- Contoh cek, 8.192 token FP16: Llama 8B = 1,000 GiB; 70B = 2,500 GiB; kelas Command R+ = 24,000 GiB.

## 3. Anchor estimasi otomatis

- `auto` memiliki **123 anchor** (0,35B–2,8T), digabung dari semua rilis. Interpolasi antar anchor terdekat.
- **31 kurva keluarga** (dropdown): geometri sama, dipisah per keluarga. Mengganti keluarga mengatur ulang attention ke `auto`.
- Attention yang tidak diketahui memakai fallback berdasarkan hidden size dan jumlah lapisan (7168 & ≥61 lapisan → MLA; 2880 → GQA-8/64; hidden kecil → GQA-4; lainnya GQA-8).
- Geometri berasal dari config terverifikasi (`config.json` HF / `params.json` asli). Jika hanya ada ringkasan rilis, komentar sumber menandainya sebagai estimasi.
- Diperiksa tetapi tidak di-anchor: model tertutup atau hanya API (Qwen3.7, MiniMax M4 sampai bobotnya rilis, Muse Spark 1.2/1.3), model non-LLM (Sand AI MAGI-2 video, MiniMax H3), dan geometri tidak diungkap (Kimi K2.8 Preview, Gemma 4 12B).

## 4. Verifikasi

- `node --check` pada script yang diekstrak.
- Harness headless untuk semua keluarga pada 4, 24, dan 128 GB: semuanya berjalan dan melaporkan KV.
- Pemeriksaan: anchor terurut, unik, dan positif; nilai dropdown cocok dengan kunci keluarga; kunci EN/ID cocok.
- Titik acuan: `auto`, 24 GB, Q4, 32K ≈ **38,0B** (sebelumnya 37,2B, bergeser karena anchor baru).
- Pemindaian kebijakan offline: tidak ada API penyimpanan, fetch, atau lokasi di script.

## 5. Sumber utama

- `config.json` / `params.json` Hugging Face untuk setiap model yang di-anchor (nama repo ada di komentar HTML).
- Catatan rilis vendor dan teks lisensi untuk jumlah parameter, konteks, dan lisensi.
