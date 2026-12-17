# Pelaksanaan Jalur A: Fathan Faqrurozi

Nama: **Fathan Faqrurozi** · NIM: **25031554107**

## Acuan dan batas pekerjaan

Pelaksanaan mengikuti [proposal regresi Dst](proposal/Proposal_Project_Akhir_KA_Dst_Forecasting.docx) dan [pembagian tugas](Pembagian_Tugas_Project_Akhir_KA.docx), khususnya bagian **2.1**. Fokus Jalur A adalah fondasi data deret waktu NASA SPDF OMNI2 (2015-2025): akuisisi dan audit data mentah, penggantian kode cacat sensor resmi NASA, pembuatan `missing_flag` sebelum interpolasi, pemisahan kronologis bebas kebocoran waktu (*anti-leakage*), rekayasa **53 fitur kausal** beserta subset ablasi **45 fitur** tanpa autoregresif `Dst`, pembentukan **6 target kontinu** (`dst_t+1` s.d. `dst_t+6`), penskalaan `StandardScaler` khusus *Train Set*, analisis eksplorasi (`Dst` vs `Kp*10` dan korelasi silang kausal), serta diagnosis multikolinearitas (*Variance Inflation Factor*, VIF).

Jalur A menyerahkan kontrak data `DataSiap` (`src/data_prep.py`), objek penskala `standard_scaler.joblib`, serta tabel audit, EDA, dan VIF di `artifacts/tables/` kepada Jalur B dan Jalur C. Uji ablasi tanpa histori `Dst` (45 fitur pada `h = 3` dan `h = 6` jam) dikoordinasikan bersama Jalur B: Jalur A menyiapkan definisi subset 45 fitur (`daftar_kolom_fitur_tanpa_dst`) dan analisis kolinearitasnya, sedangkan Jalur B melatih model ablasi. Jalur A tidak mengubah penyetelan model, perhitungan metrik Test, maupun artefak hasil milik Jalur B dan Jalur C.

## 1. Akuisisi dan audit data mentah NASA SPDF OMNI2 (2015-2025)

Sumber data berasal dari arsip resmi NASA Goddard Space Flight Center (GSFC) SPDF OMNI2 per jam (<https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/>) yang diunduh dan diurai secara idempoten melalui `scripts/fetch_and_parse_omni2.py` bersama berkas spesifikasi format `data/raw/omni2.text` (`18.021` byte).

| Atribut dataset mentah dan interim | Nilai terverifikasi (`raw_data_audit.md` & `kamus_data.txt`) |
|---|---|
| Rentang waktu UTC | `2015-01-01T00:00:00+00:00` s.d. `2025-12-31T23:00:00+00:00` (11 tahun) |
| Total baris per jam | `96.432` baris (kelengkapan `100,00%` di semua tahun; `8.760` jam/tahun biasa, `8.784` jam pada 2016, 2020, 2024) |
| Duplikat `timestamp_utc` | `0` baris |
| Skema kolom mentah (`.dat`) | `55` kolom per baris (terverifikasi terhadap `omni2.text`) |
| Skema kolom interim | `22` kolom (`timestamp_utc` + `21` variabel terpilih) |
| Berkas keluaran interim | `data/interim/omni2_raw_2015_2025.parquet` (`3.117.548` byte) dan `.csv` (`11.583.441` byte) |
| Status WDC Kyoto (`dst`) | `2015-2020`: **Final Dst**; `2021-2025`: **Provisional Dst** (diakses 2026-12-06) |
| Kelengkapan target `dst` | `96.432` jam valid (`100,00%`); `0` fill value (`99999`) |

Berdasarkan audit `data/interim/raw_data_audit.md` dan `data/kamus_data.txt`, seluruh nilai cacat sensor mentah pada dataset interim dipertahankan sebelum tahap pembersihan. Proporsi fill value tertinggi terdapat pada `plasma_beta` (`973` baris / `1,01%`, kode `999.99`), `alfven_mach` (`929` / `0,96%`, kode `999.9`), `pdyn` (`860` / `0,89%`, kode `99.99`), `proton_density` (`852` / `0,88%`, kode `999.9`), `ey` (`806` / `0,84%`, kode `999.99`), `proton_temp` (`758` / `0,79%`, kode `9999999.`), dan `vsw` (`711` / `0,74%`, kode `9999.`). Komponen IMF `by_gsm` dan `bz_gsm` memiliki `378` fill value (`0,39%`), sedangkan `b_scalar`, `bx_gse_gsm`, `sigma_b_scalar`, dan `sigma_bz` masing-masing `352` (`0,37%`), serta `f10_7` sebanyak `48` (`0,05%`). Variabel `kp_10`, `sunspot_r`, `dst`, dan `ae` terisi `100,00%` (`0` fill value).

## 2. Pembersihan fill value, `missing_flag`, dan split kronologis anti-leakage

Tahap pembersihan pada `src/data_prep.py` menjalankan urutan ketat berikut agar nol informasi dari *Validation* maupun *Test* bocor ke *Train*:

1. **Konversi fill value ke `NaN`:** Seluruh kode cacat resmi NASA pada `NILAI_CACAT_OMNI2` (`src/config.py`) diganti menjadi `NaN` menggunakan `np.isclose(..., rtol=0.0, atol=1e-6)` agar nilai `float64` seperti `999.9`, `999.99`, dan `99.99` cocok secara presisi.
2. **Pembuatan `missing_flag` sebelum interpolasi:** Flag biner `missing_flag` bernilai `1.0` apabila minimal satu dari `12` kolom sensor angin surya/IMF/plasma/AE (`KOLOM_FLAG_HILANG`: `bz_gsm`, `vsw`, `ey`, `pdyn`, `b_scalar`, `bx_gse_gsm`, `by_gsm`, `proton_density`, `proton_temp`, `plasma_beta`, `alfven_mach`, `ae`) bernilai `NaN` pada jam `t`. Penanda ini mencatat `439` jam di Train (`0,72%`), `256` jam di Validation (`1,46%`), dan `301` jam di Test (`1,72%`), atau `996` jam secara total (`1,03%`).
3. **Pemisahan kronologis sebelum interpolasi dan penskalaan:** Data dipisah berdasarkan tahun kalender (`train`: 2015-2021, `val`: 2022-2023, `test`: 2024-2025) terlebih dahulu.
4. **Interpolasi internal terbatas (`limit=6`):** Di dalam masing-masing split secara terpisah, celah internal paling panjang 6 jam berurutan pada `13` kolom fitur inti dan pendukung diisi dengan interpolasi linear (`limit_area="inside"`). Baris yang masih memiliki `NaN` pada salah satu dari 53 fitur (akibat celah > 6 jam atau tepi awal lag 12 jam) atau 6 target (tepi akhir `t+6`) dihapus sehingga seluruh model diuji pada himpunan baris yang 100% identik.

Hasil audit pembersihan (`artifacts/tables/cleaning_audit.csv`) dan statistik `dst` awal per split (`artifacts/tables/eda_summary.csv`):

| Split (Periode) | Jam Awal | Baris NaN Awal (Sel) | Baris NaN Setelah Interp <=6j (Sel) | Sel Diinterpolasi | Baris Dibuang | Baris Bersih (Retensi) | `missing_flag=1` di Bersih | Mean / Std Dst | Min / Maks Dst | Jam `< -234 nT` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (2015-2021) | 61.368 | 439 (3.224) | 239 (1.867) | 1.357 | 524 | **60.844** (99,15%) | 199 | -10,73 / 15,65 nT | -234 / +60 nT | 0 |
| Validation (2022-2023) | 17.520 | 256 (1.860) | 119 (901) | 959 | 293 | **17.227** (98,33%) | 123 | -10,81 / 18,47 nT | -213 / +42 nT | 0 |
| Test (2024-2025) | 17.544 | 301 (2.265) | 77 (587) | 1.678 | 227 | **17.317** (98,71%) | 211 | -13,45 / 26,95 nT | -406 / +71 nT | **33** |
| Total (2015-2025) | 96.432 | 996 (7.349) | 435 (3.355) | 3.994 | 1.044 | **95.388** (98,92%) | 533 | -11,24 / 18,73 nT | -406 / +71 nT | 33 |

Nilai minimum `dst` pada *Train Set* adalah **-234 nT** (`2015-03-17T22:00:00+00:00`), sedangkan *Test Set* mencatat **33 jam** di bawah ambang tersebut (21 jam pada Badai G5 Mei 2024 hingga `-406 nT` dan 12 jam pada Badai G4 Oktober 2024 hingga `-333 nT`). Perbedaan rezim Siklus Matahari ke-25 inilah yang menjadi dasar definisi strata *Extreme* (`Dst < -234 nT`) untuk menguji kemampuan ekstrapolasi model.

## 3. Rekayasa 53 fitur kausal, subset ablasi 45 fitur, dan `StandardScaler`

Seluruh fitur dibangun hanya dari pengamatan pada waktu `<= t` di dalam tiap split menggunakan `daftar_kolom_fitur()` di `src/data_prep.py`:

| Kelompok fitur | Jumlah | Daftar fitur dan definisi kausal (`<= t`) |
|---|---:|---|
| Inti angin surya (`t`) | 5 | `bz_gsm`, `vsw`, `ey`, `pdyn`, `b_scalar` |
| Pendukung OMNI2 (`t`) | 8 | `bx_gse_gsm`, `by_gsm`, `proton_density`, `proton_temp`, `plasma_beta`, `alfven_mach`, `ae`, `dst` |
| Flag kualitas sensor (`t`) | 1 | `missing_flag` (dihitung sebelum interpolasi) |
| Fitur fisika kausal (`<= t`) | 9 | `bs = max(0, -bz_gsm)`, `vbs = vsw * bs / 1000`, `bz_trend_6h = bz_gsm(t) - bz_gsm(t-6)`, `delta_dst_1h = dst(t) - dst(t-1)`, `delta_dst_3h = dst(t) - dst(t-3)`, `rolling_min_bz_6h` (`[t-5..t]`), `rolling_mean_vsw_6h` (`[t-5..t]`), `accum_energy_6h = sum(vsw * bs^2 / 1e5)` (`[t-5..t]`), `bs_duration_6h` (`sum(bs > 0)` pada `[t-5..t]`) |
| Fitur *time-lag* (`t-1,2,3,6,12` jam) | 30 | `bz_gsm_lag_{1,2,3,6,12}h`, `vsw_lag_{1,2,3,6,12}h`, `ey_lag_{1,2,3,6,12}h`, `pdyn_lag_{1,2,3,6,12}h`, `b_scalar_lag_{1,2,3,6,12}h`, `dst_lag_{1,2,3,6,12}h` |
| **Total fitur penuh** | **53** | Urutan kolom dikunci pada `DataSiap.kolom_fitur` |
| **Subset ablasi tanpa `Dst`** | **45** | Menghapus **8 fitur autoregresif `Dst`** (`dst`, `delta_dst_1h`, `delta_dst_3h`, `dst_lag_1h..12h`) |
| **Target *direct multi-horizon*** | **6** | `dst_t+1`, `dst_t+2`, `dst_t+3`, `dst_t+4`, `dst_t+5`, `dst_t+6` (`dst.shift(-h)` dalam nT) |

Penskalaan fitur menggunakan `StandardScaler` dari `scikit-learn` yang di-fit **hanya** pada `60.844` baris *Train Set* (`penskala.n_samples_seen_ == 60844`), kemudian diterapkan ke *Validation Set* (`17.227` baris) dan *Test Set* (`17.317` baris). Seluruh matriks masukan dan target dipastikan tidak memiliki nilai `NaN` atau tak hingga, lalu dikemas bersama `standard_scaler.joblib` di `artifacts/models/`.

## 4. Bukti empiris EDA: `Dst` vs `Kp*10` dan korelasi silang kausal

### 4.1 Mengapa regresi kontinu `Dst` lebih informatif daripada `Kp*10`

Audit kontinuitas `artifacts/tables/eda_kp_vs_dst.csv` pada data sebelum interpolasi membuktikan bahwa `kp_10` tidak memiliki variasi per jam yang sejati karena hanya direpetisi dari indeks 3-jaman:

| Split | Jam | Nilai unik `dst` | Nilai unik `kp_10` | Blok 3 jam konstan `dst` | Blok 3 jam konstan `kp_10` | Nilai berurutan sama `dst` | Nilai berurutan sama `kp_10` | Pearson `r` (`dst` vs `kp_10`) | Spearman `rho` (`dst` vs `kp_10`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 61.368 | 208 | 26 | 3,04% | 100,00% | 15,79% | 73,46% | -0,5747 | -0,5031 |
| Validation | 17.520 | 181 | 25 | 2,26% | 100,00% | 13,08% | 72,58% | -0,5497 | -0,4844 |
| Test | 17.544 | 256 | 28 | 1,86% | 100,00% | 12,02% | 72,76% | -0,6035 | -0,5238 |
| **Semua (2015-2025)** | **96.432** | **286** | **28** | **2,68%** | **100,00%** | **14,61%** | **73,17%** | **-0,5662** | **-0,4911** |

Pada seluruh `96.432` jam, `kp_10` hanya memiliki **28** nilai diskret dan **100,00%** konstan di setiap blok 3 jam UTC, sedangkan `dst` memiliki **286** nilai unik (`-406` hingga `+71 nT`) dengan konstansi blok 3 jam hanya **2,68%**. Dengan demikian, pemodelan regresi kontinu pada `dst` menangkap dinamika penguatan dan pemulihan arus cincin (*ring current*) jam demi jam.

### 4.2 Korelasi silang kausal pada *Train Set* (`eda_cross_correlation.csv`)

Analisis `corr(pemicu(t - lag), dst(t))` untuk `lag = 0..12` jam pada *Train Set* (`2015-2021`) memperlihatkan waktu tunda respons magnetosfer terhadap pemicu eksternal serta peluruhan autokorelasi `dst`:

| Variabel pemicu | Lag puncak (jam) | Korelasi Pearson `r` pada puncak | Jumlah pasangan (`n_pairs`) | Catatan fisis |
|---|---:|---:|---:|---|
| `ae` | 1 | **-0,6270** | 61.367 | Aktivitas substorm dan elektrojet aurora mendahului penguatan arus cincin ~1 jam |
| `vbs` | 2 | **-0,5368** | 61.090 | Laju kopling konveksi `vsw * bs / 1000` memuncak pada tunda 2 jam |
| `vsw` | 2 | **-0,5322** | 61.147 | Aliran angin surya cepat mempertahankan injeksi energi magnetosfer |
| `bs` | 2 | **-0,4746** | 61.116 | Komponen selatan IMF yang disearahkan (*rectified*) memicu rekoneksi sisi siang |
| `b_scalar` | 9 | **-0,4410** | 61.135 | Kompresi medan total saat lintasan CME/CIR bertahan hingga fase utama |
| `ey` | 2 | **-0,4167** | 61.091 | Medan listrik konveksi senja-fajar berkorelasi negatif dengan `dst` |
| `bz_gsm` | 2 | **+0,4045** | 61.116 | Nilai `bz_gsm` makin negatif menurunkan `dst` (tanda positif karena searah) |
| `pdyn` | 12 | **-0,3452** | 60.988 | Kompresi awal menekan magnetopause positif sebelum depresi arus cincin |

Sementara itu, autokorelasi `dst` menurun bertahap dari `r = 1,0000` (`lag 0`, `n = 61.368`) menjadi `0,9721` (`lag 1`, `n = 61.367`), `0,9264` (`lag 2`, `n = 61.366`), `0,8841` (`lag 3`, `n = 61.365`), `0,7867` (`lag 6`, `n = 61.362`), dan `0,6474` (`lag 12`, `n = 61.356`). Pola ini mendasari pemilihan lag `1, 2, 3, 6, 12` jam dalam skema 53 fitur.

## 5. Diagnosis multikolinearitas VIF dan ringkasan uji ablasi

### 5.1 Diagnosis multikolinearitas pada 53 fitur *Train Set* (`multicollinearity_vif.csv`)

Perhitungan VIF pada `60.844` sampel *Train Set* menemukan kolinearitas struktural yang tinggi akibat hubungan aljabar dan ketergantungan antar-lag:

* **Ringkasan sebaran VIF:** `8` fitur memiliki `VIF = inf` (`r2_against_others = 1,0`), `36` fitur memiliki `VIF > 10` (termasuk 8 fitur `inf`), `41` fitur memiliki `VIF > 5`, dan `12` fitur memiliki `VIF <= 5`.
* **8 fitur `VIF = inf`:** `bz_gsm`, `bz_trend_6h`, `delta_dst_1h`, `delta_dst_3h`, `dst`, `dst_lag_3h`, `dst_lag_1h`, dan `bz_gsm_lag_6h`. Hal ini terjadi karena identitas aljabar eksak dari definisi fitur selisih (`bz_trend_6h = bz_gsm - bz_gsm_lag_6h`, `delta_dst_1h = dst - dst_lag_1h`, dan `delta_dst_3h = dst - dst_lag_3h`).
* **VIF berhingga tertinggi:** `rolling_mean_vsw_6h` (`VIF = 1.307,02`, berkorelasi `r = +0,996` dengan `vsw_lag_3h` dan `vsw_lag_2h`), diikuti `vsw_lag_3h` (`266,68`), `vsw_lag_1h` (`214,77`), `vsw_lag_2h` (`203,64`), `vsw` (`125,78`), `ey` (`104,92`, karena `ey = -vsw * bz_gsm * 10^-3` menghasilkan `r = -0,977` dengan `bz_gsm`), `vbs` (`88,64`), `bs` (`82,65`), dan `dst_lag_2h` (`80,80`).
* **VIF terendah (`VIF <= 5`):** `missing_flag` (`1,0029`), `bx_gse_gsm` (`1,2312`), `by_gsm` (`1,2405`), `pdyn_lag_12h` (`2,1260`), `bs_duration_6h` (`2,6684`), `b_scalar_lag_12h` (`2,6842`), `proton_temp` (`3,1048`), `pdyn_lag_6h` (`3,3954`), `accum_energy_6h` (`3,4935`), `dst_lag_12h` (`3,7324`), `ae` (`3,7561`), dan `rolling_min_bz_6h` (`4,5233`).

Implikasi metodologisnya, kolinearitas tinggi tidak mengganggu akurasi prediksi `Linear Regression` pada ruang fitur penuh, namun bobot koefisien individual pada model linear tidak boleh ditafsirkan secara kausal terpisah karena kontribusi terbagi antarfitur yang saling berkolinearitas.

### 5.2 Ringkasan hasil uji ablasi tanpa autoregresif `Dst` (`ablation_autoregressive_dst.csv`)

Untuk menjawab seberapa besar ketergantungan model terhadap riwayat `Dst` dibandingkan sinyal angin surya dan indeks pendukung non-Dst (`45` fitur), perbandingan dilakukan pada horizon `h = 3` dan `h = 6` jam:

| Horizon | Himpunan fitur | Model | Val MAE | Val RMSE | Val R2 | Test MAE | Test RMSE | Test R2 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 3` | Dengan Autoregresif Dst (53) | Linear Regression | 5,25 | 7,49 | 0,834 | 6,16 | 9,81 | 0,869 |
| `h = 3` | Tanpa Autoregresif Dst (45) | Linear Regression | 9,60 | 12,57 | 0,534 | 11,76 | 16,75 | 0,617 |
| `h = 3` | Dengan Autoregresif Dst (53) | Random Forest Regressor | 5,36 | 7,54 | 0,832 | 6,52 | 11,87 | 0,808 |
| `h = 3` | Tanpa Autoregresif Dst (45) | Random Forest Regressor | 9,64 | 12,39 | 0,547 | 11,64 | 16,97 | 0,607 |
| `h = 6` | Dengan Autoregresif Dst (53) | Linear Regression | 7,21 | 10,41 | 0,681 | 8,62 | 14,33 | 0,719 |
| `h = 6` | Tanpa Autoregresif Dst (45) | Linear Regression | 10,32 | 13,60 | 0,455 | 12,72 | 18,41 | 0,537 |
| `h = 6` | Dengan Autoregresif Dst (53) | Random Forest Regressor | 7,39 | 10,50 | 0,675 | 8,87 | 15,44 | 0,675 |
| `h = 6` | Tanpa Autoregresif Dst (45) | Random Forest Regressor | 10,41 | 13,53 | 0,461 | 12,53 | 18,47 | 0,534 |

Penghapusan 8 fitur autoregresif `Dst` meningkatkan RMSE Test pada `h = 3` dari `9,81` menjadi `16,75 nT` untuk `Linear Regression` (`R2` turun dari `0,869` ke `0,617`) dan dari `11,87` menjadi `16,97 nT` untuk `Random Forest Regressor` (`R2` turun dari `0,808` ke `0,607`). Pada `h = 6`, RMSE Test `Linear Regression` naik dari `14,33` ke `18,41 nT` (`R2` `0,719` ke `0,537`) dan `Random Forest` dari `15,44` ke `18,47 nT` (`R2` `0,675` ke `0,534`). Hal ini menegaskan bahwa memori autoregresif `Dst` mendominasi akurasi jangka sangat pendek, sementara parameter angin surya dan indeks non-Dst tetap menjaga daya jelaskan `R2 > 0,53` pada horizon 6 jam.

## 6. Keterbatasan jujur dan cara reproduksi

Keterbatasan yang dicatat secara transparan pada fondasi data Jalur A adalah:

1. **Interpolasi linear internal (`limit=6`, `limit_area="inside"`):** Meskipun pemisahan Train/Validation/Test dilakukan terlebih dahulu sehingga nol informasi melintasi batas split, interpolasi linear di dalam masing-masing split dapat memakai observasi setelah waktu asal prediksi `t` pada celah sensor internal. Selain itu, batas `limit=6` dapat mengisi sebagian tepi celah yang panjang totalnya melebihi 6 jam. Karena itu, pipeline ini tidak diklaim sebagai sistem kausalitas operasional *real-time* murni.
2. **Status Provisional Dst 2021-2025:** Berdasarkan metadata WDC Kyoto yang diakses pada 2026-12-06, rekaman `dst` tahun 2021-2025 masih berstatus *Provisional Dst* sehingga berpotensi mengalami penyesuaian garis dasar minor saat difinalisasi di masa mendatang.
3. **Pergeseran distribusi Siklus Matahari ke-25:** *Train Set* (2015-2021) dan *Validation Set* (2022-2023) tidak mengandung satu pun jam dengan `Dst < -234 nT`, sedangkan *Test Set* (2024-2025) memuat `33` jam ekstrem hingga `-406 nT`.

Untuk mereproduksi seluruh artefak data dan memverifikasi kontrak fitur Jalur A dari root repositori:

```bash
python scripts/fetch_and_parse_omni2.py
python -c "from src.data_prep import siapkan_dataset; siapkan_dataset(save_tables=True)"
python -m unittest tests/test_config_dan_persiapan.py -v
```
