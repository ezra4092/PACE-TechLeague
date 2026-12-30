# Pemilihan Provider LLM — PACE

Keputusan ini memengaruhi `.env`, lapisan `agent/`, dan **Proposal Bab D (Spesifikasi Integrasi AI)**.
Karena itu harus dikunci **sebelum 26 Des 2026** dan tidak diubah setelah *code freeze* 3 Jan.

---

## 1. Kandidat

| # | Kandidat | Biaya | Kuota / batas | Masa berlaku | Catatan |
|---|---|---|---|---|---|
| A | **ModelUXAI Pass — `deepseek-v4.1-flash`** (OpenAI-compatible) | Rp10.000 (sudah dibeli) | **240 juta token**; sisa 231.431.187 (96%) | **23 Jan 2027** | Berhenti otomatis saat kuota habis (saldo tidak terpotong). Bukan penyedia resmi DeepSeek → vendor risk |
| B | **Gemini free tier** (`gemini-3.5-flash-lite`) | Rp0 | **15 RPM / 500 RPD per project** (terverifikasi) | tidak berbatas waktu | Penyedia resmi, dukungan `responseSchema`; free tier: konten boleh dipakai Google untuk perbaikan produk → data sintetis wajib |
| C | **Groq free tier** (`openai/gpt-oss-20b`) | Rp0 | **10 RPM / 100 RPD / 8K TPM** | — | Terlalu kecil untuk jendela voting; Llama 3.3 70B kini *enterprise/contact sales* |
| D | **Safe-mode deterministik** (tanpa LLM) | Rp0 | tak terbatas | selamanya | Kualitas bahasa lebih kaku, tapi **100% stabil** |

---

## 2. Hitungan kuota (kandidat A vs kebutuhan nyata PACE)

Perkiraan 1 run agen = ±3.500 token (input ±3.000 + output ±500).

| Kebutuhan | Jumlah run | Token |
|---|---|---|
| Development & uji (24 Des – 2 Jan) | ~300 | ~1,05 jt |
| Rekaman video + latihan | ~30 | ~0,1 jt |
| *Smoke test* juri (7–10 Jan) | ~30 | ~0,1 jt |
| **Voting Juara Favorit (11–19 Jan, publik)** | ~3.000 (asumsi 1.000 pengunjung × 3) | ~10,5 jt |
| **Total** | **±3.360 run** | **±11,8 jt token** |

Sisa kuota 231,4 jt token = **±66.000 run** → kebutuhan di atas hanya **5% dari kuota**.
Kesimpulan: **kuota bukan lagi risiko** untuk kandidat A. Yang masih berisiko adalah **ketersediaan vendor**.

---

## 3. Dua temuan yang mengubah PRD

1. **Limit Gemini dihitung per project, bukan per API key** → narasi "rotasi multi-API-key" di PRD v2
   tidak menambah kuota. Harus diganti "multi-project key pooling" atau dihapus.
2. **Masa aktif paket berakhir 23 Jan 2027.** Tautan aplikasi wajib hidup sampai **19 Jan 23.59** (aman,
   ada buffer 4 hari), sedangkan **Awarding 30 Jan** hanya *imbauan*. Rencana: setelah 23 Jan aplikasi
   otomatis jatuh ke **safe-mode** (tetap bisa didemokan), atau beli paket Rp10.000 lagi sebelum Awarding.
3. **Model di PRD sudah usang.** `gemini-2.5-flash` dan `gemini-2.5-flash-lite` mengembalikan **404**
   ("no longer available to new users"). Model yang dipakai sekarang: **`gemini-3.5-flash-lite`**.


---

## 4. Rekomendasi arsitektur: satu adapter, tiga lapis

```
LLM 1: Gemini 3.5 Flash Lite (free tier, responseSchema)     <- cepat (p50 1,2 dtk), budget-guarded
LLM 2: ModelUXAI deepseek-v4.1-flash (OpenAI-compatible)      <- 231 jt token, lambat, penampung volume
LLM 3: Safe-mode deterministik (rule-based + optimizer)       <- instan, penjamin demo
```

**Perubahan penting dari versi sebelumnya dokumen ini:** urutan primer/sekunder **dibalik**.
Semula DeepSeek primer karena kuota besar; setelah pengukuran 24 Des, **Gemini jauh lebih cepat**
(p50 1,25 dtk vs 6,0 dtk) sehingga Gemini dipakai untuk jalur yang dilihat juri, sementara DeepSeek
menjadi penampung kuota/trafik.

Alasan:

| Alasan | Penjelasan |
|---|---|
| Latensi | Gemini p50 1,25 dtk / p95 4,36 dtk vs DeepSeek p50 6,0 dtk / p95 15,7 dtk (maks 30 dtk) |
| Akurasi | Keduanya benar: Gemini 22/22 field, DeepSeek 24/24 field (DeepSeek hanya setelah `coerce_constraints`) |
| Kuota | Gemini 15 RPM / per project (free tier); DeepSeek 231 jt token (kuota besar) → saling menutup |
| Vendor risk | Dua penyedia berbeda; kalau keduanya gagal → safe-mode instan |
| Biaya | Gemini Rp0, DeepSeek sudah dibayar Rp10.000 |

⚠️ **Terverifikasi 24 Des:** `gemini-3.5-flash-lite` mendukung *structured output* (`responseSchema`)
dan *function calling*; free tier tersedia; limit **15 RPM** (dari pesan error 429 resmi).
Angka **RPD** belum terbaca dari API — cek manual di AI Studio → *Rate limit* lalu catat di §5.


---

## 5. Hasil pengukuran (24 Des 2026) — FINAL

Protokol: 3 skenario (mesin rusak, rush order, audit risiko), temperature 0, JSON terstruktur,
diukur dari mesin pengembang di Indonesia. Skrip: `backend/scripts/bench_llm.py`.

### 5.1 Ringkasan performa

| Kandidat | Skema valid | Field benar | p50 | p95 | maks | Catatan |
|---|---|---|---|---|---|---|
| **`gemini-3.5-flash-lite`** (+`responseSchema`) | 8/9 (1× 503) | **22/22** | **1.245 ms** | **4.363 ms** | 4.363 ms | tanpa *thinking tokens*; 15 RPM (429 resmi) |
| `deepseek-v4.1-flash` (ModelUXAI) | 9/9 * | 24/24 | 6.021 ms | 15.682 ms | 30.083 ms | *1× 502; `reasoning` 0–4.691 char tak bisa dimatikan |
| `gemini-3.1-flash-lite` | 1/1 | — | 18.519 ms | — | 18.519 ms | terlalu lambat, ditolak |
| `gemini-3.8-flash` | — | — | > 60.000 ms | — | timeout | ditolak |
| `gemini-2.5-flash` / `gemini-2.5-flash-lite` | — | — | — | — | — | **404** "no longer available to new users" |

\* DeepSeek mencapai 9/9 **hanya setelah** lapisan `coerce_constraints()`; tanpa itu **0/9** karena
model mengirim `rush_order: false` (skema menuntut objek/`null`).

### 5.2 Bukti bahwa parameter tidak menurunkan latensi DeepSeek

| Perlakuan | Latensi | Kesimpulan |
|---|---|---|
| Baseline | 7.158 ms | — |
| `max_tokens=20` | 4.566 ms | **lantai ±4,5 dtk per panggilan** (antrian), output malah kosong |
| `reasoning_effort: none` | 4.731 ms | diabaikan (`reasoning` tetap 1.764 char) |
| `thinking: {type: disabled}` / `chat_template_kwargs` / `effort: low·minimal` | 4,6–7,5 dtk | diabaikan |
| Prompt "DILARANG menulis penalaran" | 14.172 ms | tidak membantu |
| Streaming | TTFT 1,5–1,8 dtk (outlier 20,7 dtk) | membantu *persepsi*, bukan total |

### 5.3 Angka kuota Gemini (terverifikasi dari pesan 429)

- Metric: `generate_content_free_tier_requests`, **limit 15** → **15 RPM per project**.
- Uji paralel: 20 panggilan → 14 sukses + 6× 429; burst 16 → 15 sukses + 1× 429.
- **RPD: 500 request/hari** (`RPD = 0/500` dicatat 24 Des 2026 dari AI Studio) — **per project**.
- Reset RPD: tengah malam waktu Pasifik (bukan WIB), sehingga "hari kuota" berganti sekitar pukul 15.00–16.00 WIB.
  Free tier: konten boleh dipakai Google untuk perbaikan produk → **wajib data sintetis** (memang sudah diwajibkan guidebook).

**Uji kecukupan 500 RPD terhadap beban nyata PACE:**

| Skenario | Panggilan LLM/hari | Sisa kuota |
| :--- | :--- | :--- |
| Development + uji internal (5–10 run/hari) | 5–10 | ✅ aman |
| *Smoke test* juri (7–10 Jan) | ±10 | ✅ aman |
| Voting publik (11–19 Jan), **preset saja** | **0** (deterministik) | ✅ tidak tersentuh |
| Voting publik dengan 30% pengunjung menulis instruksi bebas (100 pengunjung/hari) | ±30 | ✅ 6% kuota |
| Burst 30 orang serentak | dibatasi 15 RPM → retry/`retry_after` → DeepSeek | ✅ tidak error ke pengguna |
| Lonjakan ekstrem (500+ instruksi bebas dalam sehari) | > 500 | ➡️ otomatis pindah ke DeepSeek (231 jt token) → tetap jalan |

**Kesimpulan: 500 RPD cukup** karena preset dashboard tidak memakai LLM, klik identik dilayani *cache*,
dan sisa beban dilimpahkan ke DeepSeek. Yang perlu dipantau hanya lonjakan *free-text* pada hari pertama voting.

### 5.4 Keputusan

> **Primer `gemini-3.5-flash-lite`** (timeout 5 dtk) → **sekunder `deepseek-v4.1-flash`** (timeout 12 dtk)
> → **tersier safe-mode deterministik**. Retry 1× untuk 429/502/503 (pakai `retry_after`, maks 2 dtk).
> Preset dashboard **tidak memakai LLM** (deterministik), sehingga trafik voting tidak membebani kuota.


---

## 6. Teks patch untuk PRD (sudah diterapkan di `PRD PACE - v2.1.md` §3.2)

Basis patch: **`PRD PACE - v2.0md.md`** → hasil: **`PRD PACE - v2.1.md`** (revisi hanya pada bagian AI & Agent).
Daftar perubahan per bagian: lihat **§0.1 Daftar Perubahan v2.1** di dalam file PRD tersebut.

**§3.2 "Arsitektur Sistem" — blok "Lapisan LLM Berlapis (Provider-Agnostic, Demo-Proof)":**

> **Lapisan LLM Berlapis (Provider-Agnostic, Demo-Proof)**
> * **Primer — `gemini-3.5-flash-lite`** (free tier, *structured output* via `responseSchema`,
>   *timeout* 5 dtk). Terukur: p50 **1,25 dtk**, p95 **4,36 dtk**, 22/22 field batasan benar.
>   Batas free tier **15 RPM per project** (diverifikasi dari pesan `429 RESOURCE_EXHAUSTED`).
> * **Sekunder — `deepseek-v4.1-flash`** melalui endpoint OpenAI-compatible (paket token 240 juta,
>   sisa 231,4 juta = 96%, aktif s.d. 23 Jan 2027, *auto-stop* saat kuota habis). Terukur: p50 **6,0 dtk**,
>   p95 **15,7 dtk**. Dipakai sebagai penampung volume/kuota, bukan jalur utama.
> * **Tersier — Safe-mode deterministik** (`rule-based constraint extractor` + *batch optimizer* +
>   template pesan) berlabel `[Safe-Mode Deterministic]`; membuat demo tetap berjalan < 1 dtk tanpa error 500.
> * **Preset dashboard tidak memanggil LLM sama sekali** (parameter sudah terstruktur); LLM hanya untuk
>   instruksi bahasa bebas dan draf pesan pembeli. Klik berulang dilayani dari *cache* hasil.
> * **Lapisan normalisasi `coerce_constraints()`:** keluaran LLM dinormalkan sebelum divalidasi Pydantic
>   (contoh nyata: model mengirim `rush_order: false` padahal skema menuntut objek/`null`; tanpa lapisan ini
>   validitas 0/9, sesudahnya 9/9).
> * **Kebijakan retry & fallback:** 429/502/503/timeout → retry 1× memakai `retry_after` (maks 2 dtk) →
>   provider berikutnya → safe-mode. Saklar `FORCE_SAFE_MODE` untuk demo cadangan.
> * **Kebijakan pinning model:** hanya ID stabil (tanpa `-preview`/`-latest`). Alasan: `gemini-2.5-flash`
>   dan `gemini-2.5-flash-lite` sudah 404 untuk akun baru, dan `gemini-3.8-flash` > 60 dtk pada pengukuran.

**Tambahkan ke §4.2:**

> * Rotasi multi-API-key dalam satu project (limit Gemini berlaku **per project**) — diganti strategi
>   *provider fallback* + *safe-mode*; *multi-project pooling* hanya opsi operasional, bukan fitur.
> * LLM berskala besar untuk penalaran aritmetika (dilarang secara arsitektural).

---

## 7. Variabel environment (untuk Ezra)

Semua nilai rahasia **hanya** di `backend/.env` (git-ignored). Contoh bentuk:

```dotenv
# Primer (Gemini free tier)
GEMINI_API_KEY=<isi-di-backend/.env>
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=5

# Sekunder (OpenAI-compatible)
LLM_BASE_URL=https://api.modeluxai.com/v1
LLM_API_KEY=<isi-di-backend/.env>
LLM_MODEL=deepseek-v4.1-flash
LLM_TIMEOUT_SECONDS=12

FORCE_SAFE_MODE=false
```

`FORCE_SAFE_MODE=true` berguna saat: kuota habis, provider *down*, atau merekam video cadangan.


---

## 8. Konsekuensi ke dokumen lain

| Dokumen | Perubahan |
|---|---|
| `docs/agent-contract.md` §6 | `engine` kini `deepseek-v4.1-flash` / `gemini-*` / `safe-mode`, plus field `model_id` |
| `backend/app/contracts.py` | tipe `LLMEngine` + `model_id` (sudah diperbarui) |
| Proposal Bab D | pakai tabel kandidat + hasil ukur di atas (§5) |
| Surat Orisinalitas (deklarasi AI) | sebut: *"inferensi LLM melalui API pihak ketiga (Gemini 3.5 Flash Lite; cadangan DeepSeek v4.1 Flash via ModelUXAI; fallback deterministik)"* |
| Pitch Deck | cantumkan daftar library + lisensi; **tidak** perlu mencantumkan token/kunci |

