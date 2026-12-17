"""Menyuntikkan payload JSON dari docs/demo_data.json ke docs/demo_presentasi.html.

Skrip ini hanya mengganti isi tag <script id="omni2-project-data" type="application/json">
di dalam docs/demo_presentasi.html tanpa mengubah CSS, markup, atau logika JavaScript.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

AKAR_PROYEK = Path(__file__).resolve().parent.parent
PATH_DATA_JSON = AKAR_PROYEK / "docs" / "demo_data.json"
PATH_HTML_DEMO = AKAR_PROYEK / "docs" / "demo_presentasi.html"

KUNCI_WAJIB = (
    "meta",
    "eda_kp_vs_dst",
    "metrics_global_test",
    "metrics_storm_only_test",
    "bootstrap_ci_test",
    "metrics_stratified_test",
    "ablation",
    "compute_efficiency",
    "case_study_order",
    "case_studies",
    "simulator",
)

POLA_TAG_DATA = re.compile(
    r'(<script\s+id="omni2-project-data"\s+type="application/json">)(.*?)(</script>)',
    re.DOTALL,
)


def _tolak_konstanta_non_json(nilai: str) -> None:
    """Tolak NaN, Infinity, atau -Infinity saat membaca JSON."""
    raise ValueError(f"Konstanta JSON tidak valid ditemukan: {nilai}")


def muat_dan_validasi_json(path_json: Path) -> dict:
    """Muat docs/demo_data.json dan pastikan seluruh kunci wajib valid tanpa NaN/Infinity."""
    if not path_json.exists():
        raise FileNotFoundError(
            f"Berkas data tidak ditemukan: {path_json}. Jalankan `python scripts/export_demo_data.py` lebih dulu."
        )

    teks_json = path_json.read_text(encoding="utf-8")
    payload = json.loads(teks_json, parse_constant=_tolak_konstanta_non_json)
    if not isinstance(payload, dict):
        raise ValueError("Akar docs/demo_data.json harus berupa objek JSON.")

    kunci_hilang = [k for k in KUNCI_WAJIB if k not in payload]
    if kunci_hilang:
        raise ValueError(f"Kunci wajib hilang di docs/demo_data.json: {', '.join(kunci_hilang)}")

    return payload


def suntikkan_payload_html(path_html: Path, payload: dict) -> tuple[int, int]:
    """Suntikkan payload JSON aman ke dalam tag script target pada HTML mandiri."""
    if not path_html.exists():
        raise FileNotFoundError(f"Berkas HTML target tidak ditemukan: {path_html}")

    teks_html = path_html.read_text(encoding="utf-8")
    cocok = POLA_TAG_DATA.search(teks_html)
    if cocok is None:
        raise ValueError(
            'Tag <script id="omni2-project-data" type="application/json">...</script> tidak ditemukan di HTML.'
        )

    json_padat = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    json_aman_html = json_padat.replace("</", "<\\/")

    html_baru = (
        teks_html[: cocok.start(2)]
        + json_aman_html
        + teks_html[cocok.end(2) :]
    )
    path_html.write_text(html_baru, encoding="utf-8")
    return len(json_aman_html), len(html_baru.encode("utf-8"))


def main() -> int:
    """Jalankan validasi JSON dan penyuntikan payload ke docs/demo_presentasi.html."""
    try:
        payload = muat_dan_validasi_json(PATH_DATA_JSON)
        panjang_json, ukuran_html = suntikkan_payload_html(PATH_HTML_DEMO, payload)
    except Exception as exc:
        print(f"[ERROR] Gagal membundle demo HTML: {exc}", file=sys.stderr)
        return 1

    print(
        f"[OK] Payload {PATH_DATA_JSON.name} ({panjang_json:,} karakter JSON) "
        f"berhasil disuntikkan ke {PATH_HTML_DEMO.name} (total {ukuran_html:,} byte)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
