# Naltech Foto Video Studio

Editor video lokal untuk memisahkan subjek, menyesuaikan siluet dan mengganti latar. Jalankan dari folder proyek. Hasil di folder `outputs` akan diganti setiap kali render.

## Sebelum dan sesudah

Setiap pasangan menampilkan momen yang sama dari video asli di kiri dan hasil penyesuaian siluet di kanan. Wajah diburamkan di kedua sisi untuk menjaga privasi. Kedua Reel ini menggunakan pengaturan terpisah dari preset video lokal di repositori ini.

### Mekkah · Senja di Jabal Khandamah

![Perbandingan siluet dengan latar Kota Mekkah saat senja](docs/mekkah.png)

Sumber video [@umrohpictura](https://www.instagram.com/reel/DfMbCh8zjUH/)

### Madinah · Detik ke-17

![Perbandingan siluet perempuan berbaju hijau muda di dekat dinding batu](docs/madinah.png)

Sumber video [@umrohmotion](https://www.instagram.com/reel/Dg1UK_kt3LH/)

## Proyek lokal

- Folder di Mac ini — `~/development/naltech/naltech-foto-video-studio`
- Branch Git lokal — `naltech`
- Skrip utama — [main.py](main.py)

Versi ini memproses video. Foto vertikal bisa dipakai sebagai latar melalui `assets/background.png`. Pengeditan foto secara mandiri belum tersedia di skrip.

## Teknologi

| Komponen | Fungsi |
| --- | --- |
| Python 3.12 | Menjalankan seluruh proses di komputer lokal |
| Robust Video Matting (MobileNetV3) dan ONNX Runtime | Memisahkan subjek dari latar di setiap frame |
| OpenCV dan NumPy | Mengolah siluet, tepi kain, warna dan bayangan |
| FFmpeg melalui imageio-ffmpeg | Membuat MP4 dan menyalin audio asli |
| ImageGen | Membuat gambar latar awal satu kali sebelum render |

## Instalasi dan penggunaan

Buka terminal di folder `naltech-foto-video-studio`. Ganti `/path/ke/video.mp4` dengan lokasi klip yang sesuai dengan [batas penggunaan](#batas-penggunaan).

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -s assets/rvm_mobilenetv3_fp32.onnx || curl -fL https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx -o assets/rvm_mobilenetv3_fp32.onnx
.venv/bin/python main.py "/path/ke/video.mp4"
```

Model sudah tersedia di proyek lokal. Arsip kode tidak menyertakan bobot model atau video pribadi. Sumber model dan lisensinya tersedia di [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting).

Tambahkan `--reuse-masks` setelah nama video untuk memakai ulang 363 mask ketika hanya mengubah tampilan. Hanya gunakan untuk sumber yang sama.

## Hasil render

| File | Isi |
| --- | --- |
| `outputs/Naltech-Foto-Video-Studio-Edit.mp4` | Video hasil edit |
| `outputs/Naltech-Foto-Video-Studio-Before-After.mp4` | Video asli di kiri dan hasil edit di kanan |
| `work/grid.jpg` | Cuplikan untuk memeriksa kaki dan tepi gamis |

## Cara kerja

1. Fungsi `extract_masks` menjalankan Robust Video Matting MobileNetV3 melalui ONNX Runtime di CPU. Empat tensor dari frame sebelumnya membantu menjaga batas orang antarframe. Mask abu-abu disimpan di work.
2. Fungsi `render` memakai OpenCV dan NumPy untuk memilih kontur utama, membedakan kain gelap dan kulit dari lantai, lalu memperhalus tepi.
3. `mx` mengatur pemetaan horizontal subjek. Ubah faktor 0.145 menjadi 0 untuk menonaktifkan efek ramping. Latar tetap terpisah.
4. `contact`, `ao`, `cast` dan `back` mengatur bayangan dekat pijakan, bayangan lembut, proyeksi ke kanan dan kaki belakang. Semuanya perkiraan dari siluet 2D.
5. ImageGen membuat latar senja satu kali. Ganti assets/background.png dengan foto vertikal 9:16 untuk mencoba latar lain. Program tidak memanggil layanan AI eksternal.
6. FFmpeg melalui imageio-ffmpeg menyimpan H.264 dan menyalin audio asli. Skrip memeriksa jumlah frame, frame terakhir dan hash audio. Lihat work/grid.jpg untuk memeriksa ujung gamis.

## Batas penggunaan

Preset ini khusus satu klip vertikal 576 × 1024, 30 fps, 363 frame dengan audio AAC. Letak tempat tidur, batas lantai, warna pakaian dan waktu langkah kaki diatur untuk rekaman ini. Klip lain perlu penyesuaian meskipun ukurannya cocok. Detail kaki yang tertutup kain tidak direkonstruksi.
