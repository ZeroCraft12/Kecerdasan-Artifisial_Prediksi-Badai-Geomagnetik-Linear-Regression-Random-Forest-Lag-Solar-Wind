# Skrip Video Presentasi Hasil Akhir

**Judul Proyek:** Prediksi Badai Geomagnetik Menggunakan Linear Regression dan Random Forest Regressor Berbasis Fitur Lag Solar Wind  
**Mata Kuliah:** Kecerdasan Artifisial (Semester Gasal 2026/2027)  
**Dosen Pengampu:** Dr. Heri Purnawan, S.Si., M.Si.  
**Institusi:** Program Studi S1 Sains Data, FMIPA, Universitas Negeri Surabaya  
**Identitas Kelompok:** Kelompok 10 | Kelas 2025B  
**Target Durasi Bicara:** ~08:50 (batas panduan: maksimal 10 menit)

## Pembagian Pembicara dan Cakupan Rubrik Tahap 3

| Bagian | Perkiraan Waktu | Pembicara | NIM | Fokus Proyek Kecerdasan Artifisial & Rubrik |
| :--- | :---: | :--- | :---: | :--- |
| Bagian 1 | 00:00 - 02:50 | Fathan Faqrurozi (Jalur A) | `25031554107` | Hook aurora, diagram alur dan penyesuaian [10], penyiapan data & 53 fitur [25], teori regresi vs klasifikasi, anti-leakage, dan VIF [25] |
| Bagian 2 | 02:50 - 05:35 | Najwan Farhan Kusuma (Jalur B) | `25031554045` | Strategi direct multi-horizon, teori 3 model AI [25], tuning RF 48 percobaan [25], interpretabilitas, uji ablasi, dan efisiensi komputasi [30] |
| Bagian 3 | 05:35 - 08:10 | Muhammad Irfan Pratama (Jalur C) | `25031554135` | Teori evaluasi Storm-Only, strata intensitas, dan 24h Block Bootstrap [25], hasil Test Set, saturasi RF vs ekstrapolasi LR, studi kasus 2024, kendala & rencana lanjut [30] |
| Bagian 4 | 08:10 - 08:35 | Muhammad Irfan Pratama (Jalur C) | `25031554135` | Kesimpulan dan penutup |

---

## Bagian 1 (00:00 - 02:50) | Fathan Faqrurozi (Jalur A)

### 00:00 - 00:35 | Hook Aurora dan Masalah Proyek KA
Banyak orang tahu aurora sebagai cahaya warna-warni yang indah di langit kutub. Padahal di balik cahaya itu ada badai geomagnetik, yaitu gangguan medan magnet Bumi akibat angin surya yang juga bisa mengganggu satelit dan jaringan listrik. Pada 11 Mei 2024, terjadi badai ekstrem yang menekan indeks Disturbance Storm-Time atau Dst sampai minus 406 nanotesla, jauh lebih parah daripada semua badai tujuh tahun sebelumnya.

Di proyek Kecerdasan Artifisial ini, kami mencoba menjawab satu pertanyaan inti: seberapa baik model machine learning bisa memprediksi nilai Dst 1 sampai 6 jam ke depan dari data angin surya NASA OMNI2 tahun 2015 sampai 2025, dan model mana yang tetap bisa diandalkan saat muncul badai yang lebih ekstrem daripada data latihnya?

### 00:35 - 01:25 | Diagram Alur dan Penyesuaian Implementasi
Alur kerja sistem AI kami terdiri dari delapan langkah: mengambil 96.432 jam data NASA OMNI2 dengan 22 kolom tanpa duplikat, membersihkan nilai sensor yang rusak, membagi data sesuai urutan waktu, membangun 53 fitur, melakukan penskalaan dan eksplorasi data, melatih tiga model untuk 6 horizon waktu, lalu menguji hasilnya di data 2024 sampai 2025 beserta dua studi kasus badai besar.

Ada dua penyesuaian dari diagram awal di proposal ke kode final kami di `src/data_prep.py`. Pertama, pada diagram awal, pengisian data kosong atau interpolasi terlihat ditulis sebelum pemisahan data. Di implementasi aslinya, kami ganti dulu kode error sensor NASA menjadi NaN dan buat penanda `missing_flag`, lalu langsung memisah data secara berurutan menjadi Train 2015 sampai 2021, Validation 2022 sampai 2023, dan Test 2024 sampai 2025. Setelah terpisah, barulah celah pendek maksimal 6 jam diisi di dalam masing-masing bagian. Kedua, di tahap akhir kami menambah uji ablasi 45 fitur tanpa riwayat Dst dan skrip reproduksi terpisah per jalur.

### 01:25 - 02:50 | Teori Data AI: Regresi Kontinu, Anti-Leakage, Fitur, dan VIF
Dalam proyek machine learning, cara merumuskan masalah sangat menentukan hasil. Kami memilih regresi kontinu pada indeks Dst, bukan klasifikasi atau indeks Kp. Dari audit 96.432 jam data, nilai Kp cuma punya 28 angka dan 100 persen berulang sama di tiap blok 3 jam. Sebaliknya, Dst punya 286 nilai unik dari minus 406 sampai plus 71 nanotesla dan hanya 2,68 persen konstan per 3 jam. Dengan regresi kontinu, model bisa memprediksi seberapa dalam badainya, bukan cuma memberi label kelas.

Lalu kenapa data harus dipisah berurutan sesuai waktu sebelum interpolasi dan `StandardScaler`? Dalam AI untuk data deret waktu, memecah data secara acak atau menghitung skala dari seluruh dataset bisa memicu *look-ahead bias*. Artinya, model secara tidak sengaja mengintip informasi masa depan saat latihan sehingga nilainya terlihat bagus di atas kertas, padahal menipu. Karena `StandardScaler` kami hanya belajar dari 60.844 baris Train, tidak ada informasi Validation atau Test yang bocor. Total data bersih kami 95.388 jam atau 98,92 persen dari data awal, dan semua model diuji pada baris yang persis sama.

Untuk *feature engineering*, kami mengecek pola jeda waktu pada data Train. Penurunan Dst ternyata paling cepat berkorelasi dengan indeks `ae` di jeda 1 jam sebesar minus 0,6270, lalu fitur gabungan `vbs` di jeda 2 jam sebesar minus 0,5368 dan kecepatan angin surya `vsw` sebesar minus 0,5322. Dari pola ini, kami susun 53 fitur yang hanya memakai informasi sampai jam sekarang `t`, termasuk 9 fitur turunan dan 30 fitur riwayat dari 1 sampai 12 jam sebelumnya.

Kami juga mengecek multikolinearitas lewat *Variance Inflation Factor* atau VIF. Hasilnya ada 8 fitur dengan VIF tak hingga dan 36 fitur di atas 10 karena banyak fitur lag saling berkaitan erat. Dalam teori regresi, kondisi ini tidak merusak akurasi prediksi Linear Regression, tetapi kita tidak boleh membaca bobot satu fitur seolah-olah bekerja sendirian.

---

## Bagian 2 (02:50 - 05:35) | Najwan Farhan Kusuma (Jalur B)

### 02:50 - 03:55 | Strategi Multi-Horizon dan Teori Tiga Model AI
Setelah 53 fitur siap, kami masuk ke inti pemodelan Kecerdasan Artifisial. Untuk memprediksi 1 sampai 6 jam ke depan, kami memakai strategi *direct multi-horizon*, yaitu melatih 6 model terpisah untuk masing-masing target `t+1` sampai `t+6` jam. Secara teori peramalan, cara ini mencegah penumpukan error. Kalau memakai cara berantai atau rekursif, salah tebak di jam pertama akan ikut dipakai sebagai input jam kedua hingga keenam, sehingga error cepat melebar saat badai naik mendadak.

Kami membandingkan tepat tiga model. Pertama, *Persistence Baseline*, yang cuma menebak nilai Dst jam depan sama dengan jam sekarang tanpa proses belajar. Model ini menjadi patokan minimal untuk membuktikan apakah AI benar-benar lebih pintar daripada tebakan sederhana.

Kedua, *Linear Regression*, yang menjumlahkan 53 fitur terstandardisasi dengan bobot linear. Kelebihan teoretisnya, karena rumusnya berupa garis lurus tanpa batas atas atau bawah, model ini bisa melakukan ekstrapolasi, artinya tetap bisa menebak angka yang lebih ekstrem daripada data latih.

Ketiga, *Random Forest Regressor*, yaitu gabungan banyak pohon keputusan dengan metode *bagging* dari Breiman. Model ini kuat menangkap pola rumit yang non-linear. Namun secara teori, hasil prediksi tiap pohon hanyalah rata-rata data di ujung daun saat latihan. Akibatnya, Random Forest punya batas keras: ia tidak mungkin menebak lebih rendah daripada rekor terendah di data latih kami, yaitu minus 234 nanotesla.

### 03:55 - 04:40 | Hyperparameter Tuning di Validation Set
Agar pemilihan model adil dan tidak curang melihat Test Set, seluruh *tuning* Random Forest hanya dijalankan di Validation Set tahun 2022 sampai 2023. Kami menguji 16 kombinasi `max_depth`, `min_samples_leaf`, dan `max_features` pada tiga horizon perwakilan, yaitu `h=1`, `h=3`, dan `h=6`, sehingga total ada 48 percobaan awal dengan 50 pohon dan `max_samples` 0,5. Setelah parameter terbaik berdasarkan RMSE Validation ketemu, model final dilatih ulang penuh dengan 200 pohon di Train Set memakai `random_state` 42 agar hasilnya bisa diulang persis sama.

Konfigurasi terpilih memakai `max_features` 0,35 di semua horizon, dengan `min_samples_leaf` 3 di `h=1` dan `2`, lalu naik ke 8 di `h=3` sampai `6`, dan `max_depth` dibatasi 24 di `h=5` dan `6` untuk menahan *overfitting*. Di Validation Set, kedua model AI mengalahkan Persistence di semua horizon, dengan Linear Regression unggul tipis di atas Random Forest, dari RMSE 3,39 berbanding 3,56 nanotesla di `h=1` sampai 10,41 berbanding 10,50 nanotesla di `h=6`.

### 04:40 - 05:35 | Interpretabilitas, Uji Ablasi, dan Efisiensi Model
Di mata kuliah AI, kita tidak cukup melihat akurasi saja, tetapi juga perlu tahu fitur apa yang sebenarnya dipelajari model. Dari *feature importance* Random Forest, nilai Dst saat ini selalu menjadi fitur paling berpengaruh, meski porsinya turun dari 0,4225 di `h=1` menjadi 0,3016 di `h=6`. Di luar riwayat Dst, uji permutasi dan koefisien Linear Regression menunjukkan fitur angin surya seperti `vbs`, `ey`, `bs`, dan `pdyn` ikut aktif mendorong prediksi.

Kami juga menjalankan uji ablasi bersama Jalur A dengan membuang seluruh 8 fitur riwayat Dst sehingga hanya tersisa 45 fitur. Di Test Set `h=3`, RMSE Linear Regression naik dari 9,81 ke 16,75 nanotesla dan R-kuadrat turun dari 0,869 ke 0,617. Namun di `h=6`, R-kuadrat masih bertahan di 0,537. Ini menunjukkan prediksi 1 sampai 3 jam sangat dibantu oleh memori Dst sebelumnya, sementara untuk 6 jam ke depan sinyal angin surya tetap memberi informasi yang kuat.

Dari sisi efisiensi komputasi, perbedaannya sangat jauh. Linear Regression hanya butuh 0,20 sampai 0,22 detik untuk latihan per horizon dan 0,13 sampai 0,18 milidetik untuk memprediksi seribu data. Random Forest 200 pohon butuh 39,45 sampai 53,85 detik dan 13,73 sampai 23,00 milidetik, atau sekitar seratus kali lebih lambat.

---

## Bagian 3 (05:35 - 08:10) | Muhammad Irfan Pratama (Jalur C)

### 05:35 - 06:25 | Teori Evaluasi AI pada Data Deret Waktu
Semua prediksi dari Jalur B kemudian saya uji secara terpisah pada 17.317 jam Test Set tahun 2024 sampai 2025 tanpa mengubah parameter model sama sekali.

Dalam evaluasi AI untuk peristiwa langka seperti badai, metrik rata-rata global saja sering menipu karena sebagian besar jam adalah kondisi tenang. Model bisa terlihat akurat secara keseluruhan padahal gagal parah saat badai datang. Karena itu kami memakai evaluasi khusus *Storm-Only* mengikuti protokol Ye dan rekan-rekan tahun 2025, yang mengambil 25 episode badai besar dengan total sekitar 1.851 sampai 1.856 jam uji.

Kami juga memecah skor berdasarkan tingkat kekuatan badai menurut Gonzalez tahun 1994, ditambah kelompok *Extreme* di bawah minus 234 nanotesla yang berisi 33 jam badai terdalam di Test Set. Untuk mengecek kestabilan skor dengan selang kepercayaan 95 persen, kami memakai *24-hour Block Bootstrap* sebanyak 1.000 pengulangan. Secara teori, pengacakan baris satu per satu tidak cocok untuk data waktu karena data jam ke jam saling terkait. Mengacak per blok 24 jam menjaga pola hariannya agar rentang error yang dihitung lebih realistis.

### 06:25 - 07:20 | Hasil Test Set: Kenapa Model Sederhana Mengalahkan Model Kompleks
Hasil pengujian menunjukkan Linear Regression konsisten punya error paling kecil di semua horizon `t+1` sampai `t+6`, baik secara Global maupun *Storm-Only*. Secara Global, RMSE Linear Regression bergerak dari 4,38 nanotesla dengan R-kuadrat 0,974 di `t+1`, ke 9,81 di `t+3`, hingga 14,33 nanotesla dengan R-kuadrat 0,719 di `t+6`. Di uji *Storm-Only* `t+1`, selisihnya makin terlihat jelas: RMSE Linear Regression hanya 9,23 nanotesla dengan rentang bootstrap sempit 6,87 sampai 11,63, sedangkan Random Forest melompat ke 20,52 nanotesla dengan rentang sangat lebar antara 8,07 sampai 32,26.

Temuan paling menarik muncul saat kita lihat skor per tingkat badai. Pada badai menengah (*Moderate*, minus 100 sampai minus 50 nanotesla, sebanyak 947 jam), Random Forest sebenarnya menang atas Linear Regression di `h=2` sampai `h=6`, misalnya di `h=3` RMSE-nya 15,03 berbanding 15,52 nanotesla. Selama badainya masih berada di dalam rentang data latih, kelebihan non-linear Random Forest bekerja dengan baik.

Namun begitu masuk ke 33 jam badai ekstrem di bawah minus 234 nanotesla, kelemahan teoretis pohon keputusan langsung terbukti. Prediksi terdalam Random Forest mentok di minus 194,69 nanotesla pada `h=1` dan minus 171,20 pada `h=6`, sehingga RMSE-nya meledak dari 133,24 sampai 191,24 nanotesla. Sebaliknya, Linear Regression mampu mengekstrapolasi sampai minus 442,00 nanotesla di `h=1` dan menekan RMSE ekstrem ke 33,17 nanotesla di `h=1` serta 79,93 di `h=3`.

### 07:20 - 08:10 | Studi Kasus Badai 2024, Kendala, dan Pengembangan Lanjut
Perbedaan perilaku kedua model AI ini terlihat langsung di dua badai terbesar tahun 2024. Pada Badai G5 Mei 2024 yang menyentuh minus 406 nanotesla, di `h=1` Linear Regression meraih RMSE 17,32 nanotesla dengan R-kuadrat 0,976, jauh mengungguli Persistence 21,59 dan Random Forest 58,00. Hal serupa terjadi pada Badai G4 Oktober 2024 dengan puncak minus 333 nanotesla, di mana RMSE `h=1` Linear Regression hanya 12,40 nanotesla dibanding Random Forest 32,89. Kurva Random Forest terlihat datar terpotong di sekitar minus 161 sampai minus 195 nanotesla, sementara Linear Regression tetap bisa mengikuti puncaknya.

Kami juga mencatat tiga keterbatasan secara jujur. Pertama, interpolasi celah 6 jam di dalam masing-masing split masih memakai titik sesudahnya, sehingga belum murni sistem *real-time* operasional. Kedua, data Dst tahun 2021 sampai 2025 dari WDC Kyoto masih berstatus *Provisional*. Ketiga, Random Forest mengalami batas saturasi pada badai ekstrem. Untuk pengembangan selanjutnya, interpolasi bisa diganti ke skema *forward-only*, dan arsitektur AI bisa dikembangkan menjadi model hibrida yang menggabungkan kemampuan ekstrapolasi Linear Regression dengan koreksi non-linear Random Forest.

---

## Bagian 4 (08:10 - 08:35) | Kesimpulan dan Penutup

### 08:10 - 08:35 | Muhammad Irfan Pratama
Sebagai kesimpulan, lewat alur data bebas kebocoran dengan 53 fitur kausal, pemodelan direct multi-horizon 1 sampai 6 jam, dan evaluasi berlapis di Test Set 2024 sampai 2025, pelajaran utama proyek Kecerdasan Artifisial kami jelas: model yang lebih kompleks tidak selalu menang. Untuk prediksi badai geomagnetik di era badai ekstrem, Linear Regression menjadi pilihan terbaik secara menyeluruh karena tetap bisa melakukan ekstrapolasi dan seratus kali lebih cepat, sementara Random Forest unggul terbatas pada badai menengah.

Sekian pemaparan hasil proyek akhir dari Kelompok 10 kelas 2025B. Terima kasih.
