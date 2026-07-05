# Source Dataset: TUANDROMD

## Informasi Umum
- **Nama File Dataset**: `TUANDROMD.csv`
- **Kategori Penggunaan**: Machine Learning, Supervised Classification, Cyber Security (Android Malware Detection)
- **Sifat Data**: Ekstraksi analisis statis dari file APK Android

## Deskripsi Singkat
TUANDROMD (Thapar University Android Malware Dataset) merupakan sekumpulan data publik yang digunakan secara luas untuk riset keamanan seluler. Dataset ini dikompilasi dengan membongkar (reverse-engineering) ribuan aplikasi Android (baik aplikasi sah maupun virus/malware) untuk membedah *permissions* dan *API calls* yang mereka miliki.

## Asal Usul Dataset
Data yang merepresentasikan *malware* maupun *goodware* pada dataset ini diekstraksi menggunakan beragam alat analisis statis. Sampel *malware* umumnya dikumpulkan dari repositori malware yang dikenal seperti VirusShare atau lab keamanan lainnya, sementara *goodware* diunduh langsung dari platform resmi seperti Google Play Store.

## Tujuan Penggunaan di Project Ini
Dalam lingkup ujian (UTS/UAS) Machine Learning, dataset ini digunakan sebagai fondasi untuk merancang model AI pendeteksi malware (menggunakan arsitektur KNN, Naive Bayes, dan SVM) dengan cara mempelajari pola izin dan API mana saja yang berkolerasi kuat terhadap aplikasi jahat. 
