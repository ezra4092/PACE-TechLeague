# Kontrak Modul AI & Agent — PACE

**Pemilik:** Ramdhan (AI & Agent Engineer) · **Konsumen:** Ezra (backend/endpoint) & Ahza (frontend/trace)
**Status:** dikunci 26 Des 2026. Perubahan setelah itu harus disepakati bertiga.
**Sumber kebenaran kode:** `backend/app/contracts.py` + `backend/app/services/optimizer.py`

---

## 1. Peta modul (siapa menulis apa)

| Lapisan | File | Pemilik |
|---|---|---|
| Skema data & status | `backend/app/contracts.py` | Ramdhan |
| Optimizer deterministik | `backend/app/services/optimizer.py` | Ramdhan |
| Ekstraksi constraint + safe-mode + loop LLM | `backend/app/agent/*` (menyusul) | Ramdhan |
| REST endpoint, DB, PDF, webhook sender, deploy | `backend/app/main.py`, `db.py`, `services/pdf.py` | Ezra |
| UI trace, timeline, kartu HITL, outbox | `frontend/**` | Ahza |

**Garis merah:** LLM tidak pernah menghitung jam/margin/keterlambatan, dan tidak punya akses ke
`commit_schedule_update`, `generate_spk_pdf`, maupun `dispatch_external_webhook` pada skema tool Fase 1.

---

## 2. Nama tool (final, jangan diubah)

**Fase 1 — PRE_HITL (dipanggil agen, read-only)**

| Tool | Argumen | Keluaran |
|---|---|---|
| `inspect_operational_state` | `session_id` | snapshot 2 mesin, 6 pesanan, 3 bahan, kapasitas & tarif sub-vendor |
| `check_material_feasibility` | `session_id`, `order_codes` | kebutuhan vs stok per bahan (dipanggil kondisional bila ada bahan `LOW_STOCK`) |
| `generate_recovery_options` | `session_id`, `constraints` | `OptimizerResult` (maks. 3 opsi + `simulation_id` per opsi) |
| `stage_hitl_proposals` | `session_id`, `simulation_ids`, `recommendation` | ringkasan trade-off + draf pesan pembeli, status → `AWAITING_APPROVAL` |

**Fase 2 — POST_HITL (hanya dipicu endpoint pasca-persetujuan)**

| Tool | Dipicu oleh | Efek |
|---|---|---|
| `commit_schedule_update` | `POST /api/runs/{run_id}/approve` | tulis jadwal ke `session_workspaces.state_json` (idempoten per `simulation_id`) |
| `generate_spk_pdf` | idem (bila opsi memakai sub-vendor) | PDF `fpdf2` + baris `outbox_items` `SPK_SUBVENDOR` |
| `dispatch_external_webhook` | idem | HTTP POST JSON ke URL admin (timeout 5 s, catat status code) |

---

## 3. `PolicyConstraints` (bahasa alami → skema)

```json
{
  "incident_type": "MACHINE_DOWN",
  "affected_machine": "A",
  "downtime_minutes": 240,
  "rush_order": null,
  "locked_orders": ["ORD-02"],
  "unlock_orders": [],
  "forbid_subvendor": true,
  "max_margin_loss_idr": 40000,
  "subvendor_code": "SV-01",
  "raw_instruction": "Mesin A mati 4 jam, jangan pakai sub-vendor kalau rugi > Rp40.000"
}
```

| Field | Tipe | Catatan |
|---|---|---|
| `incident_type` | `RISK_AUDIT \| MACHINE_DOWN \| RUSH_ORDER` | dari preset atau teks bebas |
| `affected_machine` | `"A" \| "B" \| null` | wajib untuk `MACHINE_DOWN` |
| `downtime_minutes` | `int 0..720` | menit bulat |
| `rush_order` | objek / `null` | `product_code`, `qty`, `sla_deadline_minute`, `value_idr`, `estimated_margin_idr` |
| `locked_orders` | `string[]` | pesanan yang posisinya tidak boleh bergeser (batasan keras) |
| `unlock_orders` | `string[]` | dipakai hanya oleh langkah relaksasi |
| `forbid_subvendor` | `bool` | jika `true`, opsi `SUBVENDOR_OFFLOAD` tidak dibuat |
| `max_margin_loss_idr` | `int \| null` | opsi dengan kerugian melebihi batas ini dibuang |
| `raw_instruction` | `string` | disimpan untuk audit & tampilan |

Kinerja: **< 200 ms** untuk 6 pesanan × 2 mesin pada seed demo.

---

## 4. `OptimizerResult` (dipakai kartu HITL)

```json
{
  "status": "OK",
  "options": [
    {
      "option_code": "B",
      "title": "Sub-Vendor Offload",
      "strategy": "SUBVENDOR_OFFLOAD",
      "affected_order_codes": ["ORD-01", "ORD-02", "ORD-03"],
      "late_orders_count": 0,
      "margin_delta_idr": -135000,
      "violates_margin_floor": false,
      "proposed_schedule": [
        {"machine_code": "SV-01", "order_code": "ORD-01", "start_minute": 0, "end_minute": 120,
         "sla_deadline_minute": 300, "late": false}
      ],
      "outbox_plan": [
        {"type": "SPK_SUBVENDOR", "order_code": "ORD-01", "vendor_code": "SV-01",
         "cost_idr": 45000, "deadline_minute": 120},
        {"type": "MOCK_WEBHOOK", "order_codes": ["ORD-01", "ORD-02", "ORD-03"]}
      ],
      "rationale": "3 pesanan dialihdayakan ke sub-vendor (...): tidak ada pesanan yang melewati SLA; selisih margin Rp-135.000.",
      "meta": {"late_order_codes": [], "margin_floor_breach_codes": [], "vendor_cost_idr": 45000}
    }
  ],
  "recommended_option_code": "B",
  "recommended_reason": "…",
  "conflicts": [],
  "baseline_schedule": [
    {"machine_code": "A", "order_code": "ORD-01", "start_minute": 0, "end_minute": 154}
  ]
}
```

**Aturan tampilan (Ahza):** kartu HITL **wajib** merender `late_orders_count`, `margin_delta_idr`,
`affected_order_codes`, dan `rationale` langsung dari objek ini — tidak boleh dari teks LLM.
`baseline_schedule` dipakai untuk pratinjau *before vs after*.

**Kode `conflicts`** yang perlu ditampilkan sebagai peringatan:
`LOCKED_ORDER_CONFLICT:<code>`, `HORIZON_OVERFLOW:<codes>`, `MATERIAL_SHORTAGE:<material>`,
`SUBVENDOR_CAPACITY:insufficient`, `MARGIN_FLOOR_BREACH:<option>`, `MARGIN_BUDGET_EXCEEDED:<option>`.

**Huruf opsi bersifat tetap:** `A` = `INTERNAL_RESEQUENCE`, `B` = `SUBVENDOR_OFFLOAD`,
`C` = `RESCHEDULE_VOUCHER`, `D` = `REJECT_RUSH` (khusus `RUSH_ORDER`).

---

## 5. `NO_FEASIBLE_PLAN` & relaksasi (maks. 1×)

```json
{"status": "NO_FEASIBLE_PLAN", "options": [], "recommended_option_code": null,
 "conflicts": ["LOCKED_ORDER_CONFLICT:ORD-04"], "baseline_schedule": []}
```

Agen lalu memanggil `relax_constraints(constraints, conflicts)` **sekali**, menerima
`{"constraints": {...}, "note": "[Relaksasi Kebijakan] …", "relaxed": true}`, dan menandai opsi hasil
ulang dengan label `[Relaksasi Kebijakan]` di kartu HITL. Urutan relaksasi: lepas kunci bentrok →
izinkan sub-vendor → naikkan batas kerugian 25% → potong asumsi downtime 50%.

---

## 6. Status `agent_runs` & payload polling

```
RUNNING → AWAITING_APPROVAL → COMMITTED
   ↘ FAILED / SAFE_MODE          ↘ REJECTED (run baru dibuat dengan parent_run_id)
```

`GET /api/runs/{run_id}` dipolling tiap 500 ms; bentuk respons = `AgentRunState`:

```json
{
  "run_id": "run_01H...",
  "session_id": "sess_01H...",
  "status": "AWAITING_APPROVAL",
  "incident_type": "MACHINE_DOWN",
  "constraints": {"incident_type": "MACHINE_DOWN", "affected_machine": "A", "downtime_minutes": 240},
  "max_steps": 3,
  "parent_run_id": null,
  "selected_simulation_id": null,
  "engine": "gemini-3.5-flash-lite",
  "execution_mode": "GEMINI",
  "model_id": "gemini-3.5-flash-lite",
  "tool_logs": [
    {
      "step_number": 1,
      "phase": "PRE_HITL",
      "thought_summary": "Insiden mesin A: baca snapshot dulu sebelum simulasi",
      "tool_name": "inspect_operational_state",
      "args_json": {"session_id": "sess_01H..."},
      "result_summary": "6 pesanan, 2 mesin, 1 sub-vendor, 3 bahan",
      "result_json": {"orders": 6},
      "status": "OK",
      "latency_ms": 42
    }
  ],
  "proposals": [],
  "recommendation": "B",
  "relaxation_note": null
}
```

Yang wajib dijaga backend: `thought_summary` ≤ 140 karakter, `result_summary` ≤ 200 karakter,
`result_json` dipotong pada 8 KB (tambahkan `"truncated": true`), `latency_ms` per tool terisi.

---

## 7. Endpoint yang disepakati (8 Endpoint Inti — Polling 500 ms)

| Method | Path | Dipanggil Oleh | Fungsi Singkat |
|---|---|---|---|
| `GET` | `/health` | `cron-job.org` | Cek server hidup + jalankan `SELECT 1` ke Supabase |
| `GET` | `/api/workspace` | Frontend (header `X-Session-Id`) | Ambil `state_json`, `active_run` terakhir, & `outbox_items` (auto-*seed* bila sesi baru) |
| `POST` | `/api/workspace/reset` | Frontend (tombol Reset) | Hapus `agent_runs` sesi itu & kembalikan `state_json` ke `DEFAULT_SEED_JSON` |
| `POST` | `/api/runs` | Frontend (tombol Jalankan Agen) | Terima `{ trigger_type, natural_language_prompt, webhook_url }`, simpan `agent_runs` (`RUNNING`), jalankan Fase 1 di background, langsung balas `{ run_id }` |
| `GET` | `/api/runs/{run_id}` | Frontend (polling tiap 500 ms) | Balas `{ status, execution_mode, tool_logs, simulations[] }` untuk *Live Agent Trace* & Kartu HITL |
| `POST` | `/api/runs/{run_id}/approve` | Frontend (tombol Setujui) | Terima `{ simulation_id, edited_customer_message? }`, jalankan Fase 2 (*commit* DB + SPK + *webhook* nyata) |
| `POST` | `/api/runs/{run_id}/reject` | Frontend (tombol Tolak) | Terima `{ reason, locked_order_codes[], forbid_subvendor, max_margin_loss_idr }`, tandai run lama `REJECTED`, buat `run_id` baru (`parent_run_id`) & jalankan ulang Fase 1 |
| `GET` | `/api/outbox/{item_id}/spk.pdf` | Frontend (tombol Unduh PDF) | Render PDF SPK *on-the-fly* dengan `fpdf2` dari `payload_json` |

Cooldown per sesi (`AGENT_COOLDOWN_SECONDS`); balas `429` + `retry_after` bila dilanggar.
Alias `locked_order_codes[]` ↔ `locked_orders[]` otomatis dinormalkan oleh `coerce_constraints()` dan `_merge_admin_constraints()`.

---

## 8. Rencana verifikasi bersama

1. `cd backend && python -m pytest tests -q` → **16 test hijau** (status saat ini: hijau).
2. Smoke integrasi 31 Des: 3 preset + 1 penolakan dengan batasan baru + 1 paksa safe-mode (< 8 s),
   tanpa error 500.
3. `webhook.site` diuji minimal 1× sebelum screenshot proposal diambil.

---

## 9. Yang dibutuhkan dari pemilik lain

**Dari Ezra:**
- Kolom `session_workspaces.state_json` menerima bentuk `pace_seed.json` (lihat `backend/tests/fixtures/`).
- `agent_runs.tool_logs` menyimpan array `ToolLogEntry` apa adanya (JSONB).
- Tabel `simulations` menyimpan `option_code`, `late_orders_count`, `margin_delta_idr`, `proposed_schedule`.
- Endpoint `approve` mengembalikan `simulation_id` yang sudah pernah diproses → `409 CONFLICT`
  (idempotensi, mencegah commit ganda).

**Dari Ahza:**
- Panel trace merender `tool_logs` dari polling 500 ms, dengan *toggle* JSON mentah memakai `args_json`/`result_json`.
- Badge engine: tampilkan `engine` + label `[Safe-Mode Deterministic]` bila `engine == "safe-mode"`.
- Tombol **Setujui & Terapkan** di-disable setelah klik pertama (hindari double submit).


