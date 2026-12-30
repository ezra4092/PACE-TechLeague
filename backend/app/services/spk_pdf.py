"""Generator PDF Surat Perintah Kerja (SPK) Sub-Vendor berbasis `fpdf2` (in-memory)."""

from __future__ import annotations

import re
from typing import Any

from fpdf import FPDF


def _latin1_safe(value: Any) -> str:
    """Pastikan teks aman untuk font built-in PDF (tanpa exception karakter non-latin1)."""
    text = str(value if value is not None else "-")
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _format_idr(amount: Any) -> str:
    try:
        num = int(amount or 0)
    except (TypeError, ValueError):
        num = 0
    return f"Rp{num:,}".replace(",", ".")


def build_spk_filename(document_number: str | None, item_id: str) -> str:
    """Bentuk nama file unduhan PDF yang aman untuk header Content-Disposition."""
    base = (document_number or "").strip()
    if not base:
        short = re.sub(r"[^A-Za-z0-9]", "", item_id)[:8].upper() or "DOC"
        base = f"SPK-{short}"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-")
    if not cleaned.upper().startswith("SPK-"):
        cleaned = f"SPK-{cleaned}"
    return f"{cleaned}.pdf"


def render_spk_pdf(payload_json: dict[str, Any], *, document_number: str | None = None) -> bytes:
    """Render PDF SPK Sub-Vendor langsung ke memori (`bytes`) dari `outbox_items.payload_json`."""
    payload = dict(payload_json or {})
    doc_no = _latin1_safe(document_number or payload.get("document_number") or "SPK-SUBVENDOR")
    authorized_at = _latin1_safe(payload.get("authorized_at") or "-")
    vendor_code = _latin1_safe(payload.get("vendor_code") or "-")
    vendor_name = _latin1_safe(payload.get("vendor_name") or vendor_code)
    vendor_contact = _latin1_safe(payload.get("vendor_contact") or "-")
    order_code = _latin1_safe(payload.get("order_code") or "-")
    product_code = _latin1_safe(payload.get("product_code") or "-")
    product_name = _latin1_safe(payload.get("product_name") or product_code)
    qty = _latin1_safe(payload.get("qty") if payload.get("qty") is not None else "-")
    deadline_clock = _latin1_safe(payload.get("deadline_clock") or "-")
    deadline_min = _latin1_safe(payload.get("deadline_minute") if payload.get("deadline_minute") is not None else "-")
    agreed_cost = _format_idr(payload.get("agreed_cost_idr") if payload.get("agreed_cost_idr") is not None else payload.get("cost_idr"))
    run_id = _latin1_safe(payload.get("run_id") or "-")
    simulation_id = _latin1_safe(payload.get("simulation_id") or "-")

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header dokumen SPK
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 9, "PACE - SURAT PERINTAH KERJA (SPK) SUB-VENDOR", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Nomor Dokumen   : {doc_no}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Waktu Otorisasi : {authorized_at}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Referensi Run   : {run_id}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"ID Simulasi     : {simulation_id}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Informasi sub-vendor
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Penerima Perintah Kerja (Sub-Vendor)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Kode / Nama     : {vendor_code} - {vendor_name}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Kontak          : {vendor_contact}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Rincian pekerjaan & biaya disepakati
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Rincian Pesanan & Ketentuan Serah Terima", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 10)
    rows = [
        ("Kode Pesanan", order_code),
        ("Produk", f"{product_code} ({product_name})"),
        ("Jumlah (Qty)", f"{qty} pcs"),
        ("Batas Serah Terima", f"{deadline_clock} (menit ke-{deadline_min} dari 08:00 WIB)"),
        ("Biaya Disepakati", agreed_cost),
    ]
    for label, val in rows:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(52, 7, _latin1_safe(label), border=1)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 7, _latin1_safe(val), border=1, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0,
        5,
        "Dokumen ini diterbitkan secara deterministik pasca-persetujuan HITL PACE "
        "berdasarkan angka simulasi terverifikasi.",
    )
    pdf.ln(10)

    # Kolom tanda tangan
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(90, 6, "Disetujui Oleh (Admin Operasional),", align="L")
    pdf.cell(0, 6, "Diterima Oleh (Sub-Vendor),", align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(16)
    pdf.cell(90, 6, "(__________________________)", align="L")
    pdf.cell(0, 6, f"( {vendor_name} )", align="L", new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())
