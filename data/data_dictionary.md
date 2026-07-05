# Data Dictionary: TUANDROMD Dataset

Dataset ini berisi hasil analisis statis dari file instalasi Android (APK) yang digunakan untuk melatih model pendeteksi malware. Total terdapat 242 kolom.

## Struktur Fitur

Fitur (kolom) dalam dataset ini sebagian besar bersifat biner (1 atau 0):
- **1 (True)**: Aplikasi (APK) tersebut meminta izin atau menggunakan API terkait di dalam *source code* / `AndroidManifest.xml`-nya.
- **0 (False)**: Aplikasi tidak memintanya.

### 1. Android Permissions (Izin Aplikasi)
Sebagian besar kolom (misal: `ACCESS_ALL_DOWNLOADS`, `READ_CONTACTS`, `INTERNET`, `CAMERA`, dll) merupakan representasi dari izin (permissions) yang dideklarasikan oleh pengembang aplikasi.
- **Contoh**: Jika sebuah aplikasi memiliki nilai `1` pada `READ_CONTACTS` dan `SEND_SMS`, artinya aplikasi tersebut berpotensi dapat membaca kontak pengguna secara diam-diam dan mengirim SMS (pola umum pada malware jenis Trojan-SMS).

### 2. API Calls & Komponen Internal
Beberapa kolom yang diawali dengan huruf `L` merepresentasikan *Application Programming Interface* (API) spesifik atau pemanggilan sistem Java/Android.
- **Contoh**: 
  - `Ljava/lang/Runtime;->exec` : Menandakan aplikasi dapat mengeksekusi *command-line* sistem operasi (sering disalahgunakan untuk eksploitasi).
  - `Landroid/telephony/TelephonyManager;->getDeviceId` : Mengambil nomor identitas unik dari perangkat (IMEI), rentan digunakan untuk pencurian identitas.

### 3. Target Variabel (Label)
Kolom terakhir pada dataset berfungsi sebagai target (Y) untuk klasifikasi *supervised machine learning*.
- **Nama Kolom**: `Label`
- **Tipe Data**: Kategori (String)
- **Nilai yang Mungkin**:
  - `malware`: Aplikasi tersebut telah teridentifikasi sebagai aplikasi jahat / berbahaya.
  - `goodware`: Aplikasi tersebut tergolong normal, sah, dan aman digunakan.
