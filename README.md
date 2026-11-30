# Analisis Kepadatan dan Klasifikasi Kendaraan pada Lalu Lintas

Tugas akhir Pengolahan Citra Digital, Universitas Gadjah Mada.

Hanafi Khairul Shiddiq, Naila Syakira, Helena Koronka Innarmastia, Gilbard Kinan Nangwaya, Tenno Cahyo Berliantoko

Inputnya berupa satu foto CCTV simpang di Bantul. Program menghitung mobil, motor, bus, dan truk, lalu menghitung berapa persen area jalan yang tertutup kotak kendaraan.

| Berkas | Isi |
|---|---|
| `paper.docx` | Laporan format IEEE |
| `paper.pdf` | Laporan yang sama, disusun dengan LaTeX |
| `analisis_kepadatan_bantul.ipynb` | Notebook: pelatihan, deteksi, evaluasi, dan hasilnya |
| `dataset/` | 236 foto (99 latih, 61 validasi, 76 uji), foto tambahan, anotasi, dan area jalan |
| `model/` | Model yang dilaporkan di paper |

## Menjalankan

Buka notebook di Google Colab, lalu pilih *Runtime → Run all*. Dataset dan model diambil otomatis dari repositori ini. Pelatihan dan evaluasi penuh memakan waktu sekitar 2 jam 40 menit di Colab gratis dan 45 menit di komputer uji kami (6 inti). Hasil run Colab sudah tersimpan di notebook.

## Hasil

Pada 76 foto uji, macro-F1 model paper 59,11%. Pada 31 foto uji dengan *ground truth* lengkap, rata-rata selisih jumlah kendaraan 0,45 per foto dan selisih cakupan 3,32 poin persentase. Notebook melatih ulang model dan menilai keduanya.

Sumber foto: CCTV Pemerintah Kabupaten Bantul / Diskominfo Bantul, CC BY 4.0 menurut metadata pemutar. Garis area jalan dan kotak kendaraan ditambahkan penulis.
