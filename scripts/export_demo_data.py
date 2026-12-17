"""Ekspor data terverifikasi ke docs/demo_data.json untuk demo presentasi HTML offline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

AKAR_PROYEK = Path(__file__).resolve().parent.parent
if str(AKAR_PROYEK) not in sys.path:
    sys.path.insert(0, str(AKAR_PROYEK))

from src.config import (
    AMBANG_DST_EKSTREM,
    DIREKTORI_MODEL,
    DIREKTORI_TABEL,
    HORIZON,
    TAHUN_SPLIT,
)
from src.data_prep import DataSiap, siapkan_dataset
from src.evaluation import _hitung_metrik

PATH_PREDIKSI_TEST = AKAR_PROYEK / "artifacts" / "jalur_b" / "predictions" / "predictions_test.parquet"
PATH_PENSKALA = DIREKTORI_MODEL / "standard_scaler.joblib"
PATH_KELUARAN_JSON = AKAR_PROYEK / "docs" / "demo_data.json"

CATATAN_EFISIENSI = (
    "Waktu latih dan latensi inferensi bersumber dari compute_efficiency.csv hasil "
    "eksekusi Master Pipeline dan bergantung pada spesifikasi mesin saat dijalankan."
)

URUTAN_STUDI_KASUS = [
    "May_2024_G5",
    "Oct_2024_G4",
    "Nov_2025_Intense",
    "Jan_2025_Intense",
    "Aug_2024_Intense",
    "Aug_2025_Moderate",
]

STUDI_KASUS_DEMO = {
    "May_2024_G5": {
        "label": "Badai G5 Mei 2024 (-406 nT)",
        "category": "Extreme (< -234 nT)",
        "window": ("2024-05-09 00:00:00+00:00", "2024-05-14 23:00:00+00:00"),
    },
    "Oct_2024_G4": {
        "label": "Badai G4 Oktober 2024 (-333 nT)",
        "category": "Extreme (< -234 nT)",
        "window": ("2024-10-09 00:00:00+00:00", "2024-10-14 23:00:00+00:00"),
    },
    "Nov_2025_Intense": {
        "label": "Badai Intense November 2025 (-217 nT)",
        "category": "Intense (<= -100 nT)",
        "window": ("2025-11-10 02:00:00+00:00", "2025-11-16 01:00:00+00:00"),
    },
    "Jan_2025_Intense": {
        "label": "Badai Intense Januari 2025 (-212 nT)",
        "category": "Intense (<= -100 nT)",
        "window": ("2024-12-30 13:00:00+00:00", "2025-01-05 12:00:00+00:00"),
    },
    "Aug_2024_Intense": {
        "label": "Badai Intense Agustus 2024 (-188 nT)",
        "category": "Intense (<= -100 nT)",
        "window": ("2024-08-10 14:00:00+00:00", "2024-08-16 13:00:00+00:00"),
    },
    "Aug_2025_Moderate": {
        "label": "Badai Moderate Agustus 2025 (-85 nT)",
        "category": "Moderate (-100 to -50 nT]",
        "window": ("2025-08-07 08:00:00+00:00", "2025-08-13 07:00:00+00:00"),
    },
}

SPESIFIKASI_PRESET = [
    {
        "id": "quiet",
        "label": "Hari Tenang (Jan 2024)",
        "description": "Kondisi tenang Test Set (Dst = -4 nT, Bz = +0,9 nT, Vsw = 395 km/s) dengan dinamika stabil hingga t+6.",
        "origin_utc": "2024-01-12T21:00:00+00:00",
    },
    {
        "id": "moderate",
        "label": "Badai Moderate (Apr 2024)",
        "description": "Badai menengah Gonzalez (Dst = -55 nT, Bz = -8,3 nT) di mana Random Forest lebih presisi daripada Linear Regression pada h=2..6.",
        "origin_utc": "2024-04-16T17:00:00+00:00",
    },
    {
        "id": "may_2024_peak",
        "label": "Puncak G5 Mei 2024 (-406 nT)",
        "description": "Satu jam sebelum puncak superstorm G5 Mei 2024 (Dst(t) = -390 nT, Bz = -34,0 nT, Vsw = 732 km/s, target t+1 = -406 nT).",
        "origin_utc": "2024-05-11T01:00:00+00:00",
    },
    {
        "id": "oct_2024_peak",
        "label": "Puncak G4 Okt 2024 (-333 nT)",
        "description": "Satu jam sebelum puncak badai G4 Oktober 2024 (Dst(t) = -309 nT, Bz = -39,4 nT, Vsw = 707 km/s, target t+1 = -333 nT).",
        "origin_utc": "2024-10-11T00:00:00+00:00",
    },
]


def _bersihkan_skalar_json(nilai: Any) -> Any:
    """Konversi tipe NumPy/Pandas ke tipe Python murni dan ubah NaN menjadi None."""
    if isinstance(nilai, (np.integer,)):
        return int(nilai)
    if isinstance(nilai, (np.floating, float)):
        angka = float(nilai)
        if math.isnan(angka) or math.isinf(angka):
            return None
        return angka
    if isinstance(nilai, (np.bool_, bool)):
        return bool(nilai)
    if pd.isna(nilai):
        return None
    return nilai


def _dataframe_ke_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Ubah DataFrame menjadi daftar dict Python bersih tanpa nilai NaN/Infinity."""
    hasil: List[Dict[str, Any]] = []
    for baris in df.to_dict(orient="records"):
        hasil.append({kunci: _bersihkan_skalar_json(nilai) for kunci, nilai in baris.items()})
    return hasil


def _deret_ke_list_json(deret: pd.Series | np.ndarray) -> List[Any]:
    """Konversi array/Series numerik ke list Python dengan NaN dipetakan ke None."""
    return [_bersihkan_skalar_json(v) for v in deret]


def _bangun_meta(data_siap: DataSiap, df_kejadian_badai: pd.DataFrame) -> Dict[str, Any]:
    """Susun bagian meta dari ringkasan EDA, audit pembersihan, dan konfigurasi proyek."""
    audit_per_split = data_siap.audit_pembersihan.set_index("split")
    eda_per_split = data_siap.ringkasan_eda.set_index("split")

    daftar_split: List[Dict[str, Any]] = []
    for nama_split, (tahun_awal, tahun_akhir) in TAHUN_SPLIT.items():
        baris_audit = audit_per_split.loc[nama_split]
        baris_eda = eda_per_split.loc[nama_split]
        daftar_split.append(
            {
                "split": nama_split,
                "period": f"{tahun_awal}-{tahun_akhir}",
                "initial_hours": int(baris_audit["initial_hours"]),
                "clean_rows": int(baris_audit["final_complete_rows"]),
                "retention_pct": float(baris_audit["retention_pct"]),
                "dst_min": float(baris_eda["dst_min"]),
                "dst_max": float(baris_eda["dst_max"]),
                "extreme_hours": int(baris_eda["extreme_hours_lt_neg234"]),
            }
        )

    return {
        "title": "Prediksi Badai Geomagnetik Menggunakan Linear Regression dan Random Forest Regressor Berbasis Fitur Lag Solar Wind",
        "subtitle": "Peramalan Kontinu Indeks Dst Horizon 1-6 Jam dari Data NASA SPDF OMNI2 (2015-2025)",
        "course": "Kecerdasan Artifisial (Semester Gasal 2026/2027)",
        "institution": "Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya",
        "lecturer": "Dr. Heri Purnawan, S.Si., M.Si.",
        "team": [
            {
                "jalur": "Jalur A",
                "name": "Fathan Faqrurozi",
                "nim": "25031554107",
                "role": "Data engineering OMNI2 (2015-2025), pembersihan fill value, rekayasa 53 fitur kausal & lag, split kronologis anti-leakage, EDA (Dst vs Kp), diagnosis VIF, dan uji ablasi tanpa Dst.",
            },
            {
                "jalur": "Jalur B",
                "name": "Najwan Farhan Kusuma",
                "nim": "25031554045",
                "role": "Implementasi direct multi-horizon (h=1..6) Persistence Baseline & Linear Regression, tuning sistematis Random Forest Regressor pada Validation Set, interpretabilitas fitur, dan audit efisiensi komputasi.",
            },
            {
                "jalur": "Jalur C",
                "name": "Muhammad Irfan Pratama",
                "nim": "25031554135",
                "role": "Evaluasi Test Set (Global, Storm-Only 25 episode, strata Gonzalez & Extreme < -234 nT, 24h Block Bootstrap 95% CI, studi kasus Mei & Oktober 2024), visualisasi, dan integrasi dokumentasi.",
            },
        ],
        "splits": daftar_split,
        "train_min_dst": float(AMBANG_DST_EKSTREM),
        "n_features": int(len(data_siap.kolom_fitur)),
        "n_ablation_features": int(len(data_siap.kolom_fitur_tanpa_dst)),
        "n_storm_events": int(len(df_kejadian_badai)),
        "n_extreme_hours": int(eda_per_split.loc["test", "extreme_hours_lt_neg234"]),
        "efficiency_note": CATATAN_EFISIENSI,
    }


def _bangun_studi_kasus(
    data_siap: DataSiap,
    prediksi_test: pd.DataFrame,
) -> Dict[str, Any]:
    """Susun deret waktu penuh 144 jam dan metrik summary identik src/evaluation.py untuk h=1..6."""
    indeks_test = data_siap.X_mentah["test"].index
    if not prediksi_test.index.equals(indeks_test):
        raise ValueError("Indeks predictions_test.parquet tidak selaras dengan DataSiap Test.")

    hasil_event: Dict[str, Any] = {}
    pemetaan_model = [
        ("persistence", "persistence"),
        ("lr", "linear_regression"),
        ("rf", "random_forest"),
    ]

    for nama_event in URUTAN_STUDI_KASUS:
        spek_event = STUDI_KASUS_DEMO[nama_event]
        teks_awal, teks_akhir = spek_event["window"]
        ts_awal = pd.Timestamp(teks_awal)
        ts_akhir = pd.Timestamp(teks_akhir)

        timestamps_referensi: pd.DatetimeIndex | None = None
        dst_observasi_ref: np.ndarray | None = None
        kamus_horizon: Dict[str, Any] = {}

        for h in HORIZON:
            # Geser timestamp asal t sebesar +h jam agar sejajar dengan target_timestamp_utc.
            timestamp_target = indeks_test + pd.Timedelta(hours=h)
            mask = (timestamp_target >= ts_awal) & (timestamp_target <= ts_akhir)
            ts_target_sub = timestamp_target[mask]

            if len(ts_target_sub) != 144:
                raise ValueError(
                    f"Jendela {nama_event} h={h} seharusnya 144 jam, ditemukan {len(ts_target_sub)}."
                )

            yt = data_siap.target["test"][f"dst_t+{h}"].to_numpy(dtype=np.float64)[mask]
            yt_parq = prediksi_test[f"dst_t+{h}"].to_numpy(dtype=np.float64)[mask]
            if not np.allclose(yt, yt_parq, rtol=0.0, atol=1e-12):
                raise ValueError(f"Target dst_t+{h} tidak cocok antara DataSiap dan parquet.")

            if timestamps_referensi is None:
                timestamps_referensi = ts_target_sub
                dst_observasi_ref = yt
            else:
                if not ts_target_sub.equals(timestamps_referensi):
                    raise ValueError(f"Timestamp target {nama_event} h={h} tidak identik dengan h=1.")
                if not np.allclose(yt, dst_observasi_ref, rtol=0.0, atol=1e-12):
                    raise ValueError(f"Observed Dst {nama_event} h={h} tidak identik dengan h=1.")

            indeks_puncak = int(np.argmin(yt))
            nilai_puncak = float(yt[indeks_puncak])
            ts_puncak = ts_target_sub[indeks_puncak].isoformat()

            entri_horizon: Dict[str, Any] = {}
            summary_horizon: Dict[str, Any] = {}

            for kunci_json, prefiks_parquet in pemetaan_model:
                yp = prediksi_test[f"{prefiks_parquet}_t+{h}"].to_numpy(dtype=np.float64)[mask]
                entri_horizon[kunci_json] = [float(v) for v in yp]

                metrik = _hitung_metrik(yt, yp)
                pred_min = float(np.min(yp))
                pred_pada_puncak = float(yp[indeks_puncak])
                summary_horizon[kunci_json] = {
                    "n": int(metrik["n"]),
                    "mae": float(metrik["mae"]),
                    "rmse": float(metrik["rmse"]),
                    "r2": float(metrik["r2"]),
                    "bias": float(metrik["bias"]),
                    "obs_peak_utc": ts_puncak,
                    "obs_min_dst": nilai_puncak,
                    "pred_min_dst": pred_min,
                    "pred_at_obs_peak": pred_pada_puncak,
                    "peak_amplitude_error_nT": float(pred_min - nilai_puncak),
                    "at_peak_error_nT": float(pred_pada_puncak - nilai_puncak),
                }

            entri_horizon["summary"] = summary_horizon
            kamus_horizon[str(h)] = entri_horizon

        assert timestamps_referensi is not None and dst_observasi_ref is not None
        angin_surya = data_siap.split_mentah_nan["test"].reindex(timestamps_referensi)
        indeks_puncak_event = int(np.argmin(dst_observasi_ref))

        hasil_event[nama_event] = {
            "label": spek_event["label"],
            "category": spek_event["category"],
            "peak_utc": timestamps_referensi[indeks_puncak_event].isoformat(),
            "peak_dst": float(dst_observasi_ref[indeks_puncak_event]),
            "window_start": ts_awal.isoformat(),
            "window_end": ts_akhir.isoformat(),
            "timestamps_utc": [ts.isoformat() for ts in timestamps_referensi],
            "drivers": {
                "bz_gsm": _deret_ke_list_json(angin_surya["bz_gsm"].to_numpy(dtype=np.float64)),
                "vsw": _deret_ke_list_json(angin_surya["vsw"].to_numpy(dtype=np.float64)),
                "ey": _deret_ke_list_json(angin_surya["ey"].to_numpy(dtype=np.float64)),
                "pdyn": _deret_ke_list_json(angin_surya["pdyn"].to_numpy(dtype=np.float64)),
            },
            "dst_observed": [float(v) for v in dst_observasi_ref],
            "horizons": kamus_horizon,
        }

    return hasil_event


def _bangun_simulator(
    data_siap: DataSiap,
    prediksi_test: pd.DataFrame,
    penskala: Any,
    df_koef_lr: pd.DataFrame,
    df_strata: pd.DataFrame,
) -> Dict[str, Any]:
    """Susun parameter penskala, model LR 53 fitur, batas saturasi RF, dan 4 preset Test Set."""
    daftar_fitur = list(data_siap.kolom_fitur)

    if not np.allclose(penskala.mean_, data_siap.penskala.mean_, rtol=0.0, atol=1e-12):
        raise ValueError("Mean standard_scaler.joblib tidak cocok dengan DataSiap.")
    if not np.allclose(penskala.scale_, data_siap.penskala.scale_, rtol=0.0, atol=1e-12):
        raise ValueError("Scale standard_scaler.joblib tidak cocok dengan DataSiap.")

    model_lr: Dict[str, Dict[str, Any]] = {}
    for h in HORIZON:
        sub = df_koef_lr[df_koef_lr["horizon"] == h].set_index("feature").loc[daftar_fitur]
        model_lr[str(h)] = {
            "intercept": float(sub["intercept"].iloc[0]),
            "coef": [float(v) for v in sub["coef_standardized"].to_numpy(dtype=np.float64)],
        }

    nama_strata_ekstrem = f"Extreme (< {AMBANG_DST_EKSTREM:.0f} nT)"
    batas_rf_ekstrem: Dict[str, Dict[str, float]] = {}
    for h in HORIZON:
        baris = df_strata[
            (df_strata["horizon"] == h)
            & (df_strata["stratum"] == nama_strata_ekstrem)
            & (df_strata["model"] == "Random Forest Regressor")
        ]
        if len(baris) != 1:
            raise ValueError(f"Baris Extreme RF pada horizon h={h} tidak ditemukan atau ganda.")
        rec = baris.iloc[0]
        batas_rf_ekstrem[str(h)] = {
            "min_pred": float(rec["min_pred"]),
            "max_pred": float(rec["max_pred"]),
            "rmse_extreme": float(rec["rmse"]),
        }

    X_test_mentah = data_siap.X_mentah["test"]
    daftar_preset: List[Dict[str, Any]] = []
    for spek in SPESIFIKASI_PRESET:
        ts_asal = pd.Timestamp(spek["origin_utc"])
        if ts_asal not in X_test_mentah.index:
            raise KeyError(f"Timestamp preset {spek['origin_utc']} tidak ada di Test Set.")

        vektor_mentah = X_test_mentah.loc[ts_asal, daftar_fitur].to_numpy(dtype=np.float64)
        baris_pred = prediksi_test.loc[ts_asal]

        daftar_preset.append(
            {
                "id": spek["id"],
                "label": spek["label"],
                "description": spek["description"],
                "origin_utc": ts_asal.isoformat(),
                "x_raw": [float(v) for v in vektor_mentah],
                "actual_targets": [float(baris_pred[f"dst_t+{h}"]) for h in HORIZON],
                "actual_rf_preds": [float(baris_pred[f"random_forest_t+{h}"]) for h in HORIZON],
                "actual_lr_preds": [float(baris_pred[f"linear_regression_t+{h}"]) for h in HORIZON],
                "actual_persistence_preds": [float(baris_pred[f"persistence_t+{h}"]) for h in HORIZON],
            }
        )

    return {
        "feature_names": daftar_fitur,
        "scaler_mean": [float(v) for v in penskala.mean_],
        "scaler_scale": [float(v) for v in penskala.scale_],
        "lr_models": model_lr,
        "rf_extreme_bounds": batas_rf_ekstrem,
        "presets": daftar_preset,
    }


def _tolak_konstanta_non_json(token: str) -> None:
    """Tolak NaN/Infinity saat membaca ulang JSON hasil ekspor."""
    raise ValueError(f"Konstanta JSON tidak valid terdeteksi: {token}")


def _validasi_keluaran_json(path_json: Path, prediksi_test: pd.DataFrame) -> Dict[str, float]:
    """Jalankan seluruh self-check otomatis terhadap CSV referensi dan parquet prediksi."""
    teks = path_json.read_text(encoding="utf-8")
    payload = json.loads(teks, parse_constant=_tolak_konstanta_non_json)

    # 1. Validasi studi kasus h=1,3,6 terhadap case_studies_2024.csv dan case_studies_summary.csv.
    df_cs_csv = pd.read_csv(DIREKTORI_TABEL / "case_studies_2024.csv")
    df_sum_csv = pd.read_csv(DIREKTORI_TABEL / "case_studies_summary.csv")

    selisih_maks_deret = 0.0
    selisih_maks_ringkasan = 0.0

    for nama_event in ("May_2024_G5", "Oct_2024_G4"):
        ev_json = payload["case_studies"][nama_event]
        ts_json = ev_json["timestamps_utc"]
        obs_json = np.array(ev_json["dst_observed"], dtype=np.float64)

        for h in (1, 3, 6):
            sub_csv = df_cs_csv[
                (df_cs_csv["event_name"] == nama_event) & (df_cs_csv["horizon"] == h)
            ].reset_index(drop=True)
            if len(sub_csv) != 144:
                raise AssertionError(f"Baris CSV {nama_event} h={h} bukan 144.")

            ts_csv = [pd.Timestamp(t).isoformat() for t in sub_csv["target_timestamp_utc"]]
            if ts_json != ts_csv:
                raise AssertionError(f"Timestamp studi kasus {nama_event} h={h} tidak cocok CSV.")

            h_json = ev_json["horizons"][str(h)]
            for arr_json, kol_csv in [
                (obs_json, "dst_observed"),
                (np.array(h_json["persistence"], dtype=np.float64), "pred_persistence"),
                (np.array(h_json["lr"], dtype=np.float64), "pred_lr"),
                (np.array(h_json["rf"], dtype=np.float64), "pred_rf"),
            ]:
                arr_csv = sub_csv[kol_csv].to_numpy(dtype=np.float64)
                diff = float(np.max(np.abs(arr_json - arr_csv)))
                selisih_maks_deret = max(selisih_maks_deret, diff)
                if diff >= 1e-9:
                    raise AssertionError(
                        f"Selisih {nama_event} h={h} {kol_csv} terlalu besar: {diff}"
                    )

            for kunci_drv, kol_drv in [
                ("bz_gsm", "bz_gsm_at_target"),
                ("vsw", "vsw_at_target"),
                ("ey", "ey_at_target"),
                ("pdyn", "pdyn_at_target"),
            ]:
                drv_json = np.array(
                    [np.nan if v is None else float(v) for v in ev_json["drivers"][kunci_drv]],
                    dtype=np.float64,
                )
                drv_csv = sub_csv[kol_drv].to_numpy(dtype=np.float64)
                if not np.array_equal(np.isnan(drv_json), np.isnan(drv_csv)):
                    raise AssertionError(f"Pola NaN driver {nama_event} {kunci_drv} tidak cocok CSV.")
                valid = ~np.isnan(drv_csv)
                diff_drv = float(np.max(np.abs(drv_json[valid] - drv_csv[valid])))
                selisih_maks_deret = max(selisih_maks_deret, diff_drv)
                if diff_drv >= 1e-9:
                    raise AssertionError(
                        f"Selisih driver {nama_event} h={h} {kunci_drv}: {diff_drv}"
                    )

            for kunci_model, nama_model in [
                ("persistence", "Persistence Baseline"),
                ("lr", "Linear Regression"),
                ("rf", "Random Forest Regressor"),
            ]:
                baris_sum = df_sum_csv[
                    (df_sum_csv["event_name"] == nama_event)
                    & (df_sum_csv["horizon"] == h)
                    & (df_sum_csv["model"] == nama_model)
                ]
                if len(baris_sum) != 1:
                    raise AssertionError(f"Summary CSV {nama_event} h={h} {nama_model} tidak unik.")
                rec_csv = baris_sum.iloc[0]
                rec_json = h_json["summary"][kunci_model]
                for metrik in (
                    "mae",
                    "rmse",
                    "r2",
                    "bias",
                    "obs_min_dst",
                    "pred_min_dst",
                    "pred_at_obs_peak",
                ):
                    diff_s = abs(float(rec_json[metrik]) - float(rec_csv[metrik]))
                    selisih_maks_ringkasan = max(selisih_maks_ringkasan, diff_s)
                    if diff_s >= 1e-9:
                        raise AssertionError(
                            f"Selisih summary {nama_event} h={h} {nama_model} {metrik}: {diff_s}"
                        )

    # 1b. Validasi seluruh 6 studi kasus memiliki tepat 144 jam valid di semua h=1..6 tanpa NaN pada target/prediksi.
    if payload.get("case_study_order") != URUTAN_STUDI_KASUS:
        raise AssertionError("Field case_study_order tidak sesuai urutan 6 peristiwa.")

    for nama_event in URUTAN_STUDI_KASUS:
        ev_json = payload["case_studies"][nama_event]
        if not ev_json.get("category"):
            raise AssertionError(f"Field category kosong pada {nama_event}.")
        if len(ev_json["timestamps_utc"]) != 144 or len(ev_json["dst_observed"]) != 144:
            raise AssertionError(f"Panjang timestamps_utc/dst_observed {nama_event} bukan 144.")
        if any(v is None or not math.isfinite(float(v)) for v in ev_json["dst_observed"]):
            raise AssertionError(f"Terdapat NaN/non-finite pada dst_observed {nama_event}.")
        for h in HORIZON:
            h_json = ev_json["horizons"][str(h)]
            for kunci_model in ("persistence", "lr", "rf"):
                deret = h_json[kunci_model]
                if len(deret) != 144:
                    raise AssertionError(f"Panjang {nama_event} h={h} {kunci_model} bukan 144.")
                if any(v is None or not math.isfinite(float(v)) for v in deret):
                    raise AssertionError(f"Terdapat NaN/non-finite pada {nama_event} h={h} {kunci_model}.")

    # 2. Validasi inferensi LR 53 fitur pada 4 preset x 6 horizon terhadap predictions_test.parquet.
    sim = payload["simulator"]
    scaler_mean = np.array(sim["scaler_mean"], dtype=np.float64)
    scaler_scale = np.array(sim["scaler_scale"], dtype=np.float64)
    if len(sim["feature_names"]) != 53 or len(scaler_mean) != 53 or len(scaler_scale) != 53:
        raise AssertionError("Dimensi fitur/scaler simulator harus tepat 53.")

    selisih_maks_lr = 0.0
    for preset in sim["presets"]:
        ts_asal = pd.Timestamp(preset["origin_utc"])
        x_raw = np.array(preset["x_raw"], dtype=np.float64)
        z = (x_raw - scaler_mean) / scaler_scale

        for indeks_h, h in enumerate(HORIZON):
            lr_h = sim["lr_models"][str(h)]
            intercept = float(lr_h["intercept"])
            coef = np.array(lr_h["coef"], dtype=np.float64)
            y_lr_calc = float(intercept + np.dot(coef, z))
            y_lr_preset = float(preset["actual_lr_preds"][indeks_h])
            y_lr_parquet = float(prediksi_test.loc[ts_asal, f"linear_regression_t+{h}"])

            diff_preset = abs(y_lr_calc - y_lr_preset)
            diff_parquet = abs(y_lr_calc - y_lr_parquet)
            selisih_maks_lr = max(selisih_maks_lr, diff_preset, diff_parquet)
            if diff_preset >= 1e-9 or diff_parquet >= 1e-9:
                raise AssertionError(
                    f"Selisih inferensi LR preset={preset['id']} h={h}: "
                    f"preset={diff_preset}, parquet={diff_parquet}"
                )

    return {
        "max_abs_diff_case_series": selisih_maks_deret,
        "max_abs_diff_case_summary": selisih_maks_ringkasan,
        "max_abs_diff_simulator_lr": selisih_maks_lr,
    }


def main() -> None:
    """Bangun docs/demo_data.json dan jalankan self-check otomatis."""
    data_siap = siapkan_dataset(save_tables=False)
    prediksi_test = pd.read_parquet(PATH_PREDIKSI_TEST)
    penskala = joblib.load(PATH_PENSKALA)

    df_eda_kp_vs_dst = pd.read_csv(DIREKTORI_TABEL / "eda_kp_vs_dst.csv")
    df_global_test = pd.read_csv(DIREKTORI_TABEL / "metrics_global_test.csv")
    df_storm_only_test = pd.read_csv(DIREKTORI_TABEL / "metrics_storm_only_test.csv")
    df_bootstrap_ci = pd.read_csv(DIREKTORI_TABEL / "bootstrap_ci_test.csv")
    df_bootstrap_ci = df_bootstrap_ci[df_bootstrap_ci["metric"].isin(["mae", "rmse", "r2"])].copy()
    df_stratified = pd.read_csv(DIREKTORI_TABEL / "metrics_stratified_test.csv")
    df_ablation = pd.read_csv(DIREKTORI_TABEL / "ablation_autoregressive_dst.csv")
    df_compute = pd.read_csv(DIREKTORI_TABEL / "compute_efficiency.csv")
    df_koef_lr = pd.read_csv(DIREKTORI_TABEL / "linear_coefficients.csv")
    df_kejadian_badai = pd.read_csv(DIREKTORI_TABEL / "test_storm_events.csv")

    records_efisiensi = _dataframe_ke_records(df_compute)
    for rec in records_efisiensi:
        rec["source"] = "Master (artifacts/tables/compute_efficiency.csv)"
        rec["efficiency_note"] = CATATAN_EFISIENSI

    payload = {
        "meta": _bangun_meta(data_siap, df_kejadian_badai),
        "eda_kp_vs_dst": _dataframe_ke_records(df_eda_kp_vs_dst),
        "metrics_global_test": _dataframe_ke_records(df_global_test),
        "metrics_storm_only_test": _dataframe_ke_records(df_storm_only_test),
        "bootstrap_ci_test": _dataframe_ke_records(df_bootstrap_ci),
        "metrics_stratified_test": _dataframe_ke_records(df_stratified),
        "ablation": _dataframe_ke_records(df_ablation),
        "compute_efficiency": records_efisiensi,
        "case_study_order": list(URUTAN_STUDI_KASUS),
        "case_studies": _bangun_studi_kasus(data_siap, prediksi_test),
        "simulator": _bangun_simulator(
            data_siap=data_siap,
            prediksi_test=prediksi_test,
            penskala=penskala,
            df_koef_lr=df_koef_lr,
            df_strata=df_stratified,
        ),
    }

    PATH_KELUARAN_JSON.parent.mkdir(parents=True, exist_ok=True)
    teks_json = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    PATH_KELUARAN_JSON.write_text(teks_json, encoding="utf-8")

    hasil_cek = _validasi_keluaran_json(PATH_KELUARAN_JSON, prediksi_test)
    ukuran_kb = PATH_KELUARAN_JSON.stat().st_size / 1024.0

    print(f"Berhasil mengekspor: {PATH_KELUARAN_JSON} ({ukuran_kb:.2f} KiB)")
    print(f"Self-check case_studies series max_abs_diff : {hasil_cek['max_abs_diff_case_series']:.3e}")
    print(f"Self-check case_studies summary max_abs_diff: {hasil_cek['max_abs_diff_case_summary']:.3e}")
    print(f"Self-check simulator LR max_abs_diff        : {hasil_cek['max_abs_diff_simulator_lr']:.3e}")
    print("Seluruh validasi JSON (allow_nan=False) dan konsistensi data LULUS (< 1e-9).")


if __name__ == "__main__":
    main()
