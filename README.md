# Linux Üzerinde El Yazısı Rakam Tanıma (MNIST)

Bu proje, Linux işletim sistemi üzerinde Python sanal ortam (`venv`) ve bağımlılık yönetimi kullanılarak PyTorch ile Evrişimli Sinir Ağı (CNN) tabanlı bir el yazısı rakam tanıma modelinin eğitilmesini, performansının raporlanmasını ve eğitilen modelin dışarıdan yüklenen görüntüler üzerinde hata yönetimli tahmin (inference) yapmasını sağlar.

---

## Proje Dizin Yapısı
### Markdown
```text
mnist_projesi/
├── data/                         # MNIST veri seti (otomatik indirilir)
├── venv/                         # İzole Python sanal ortamı
├── model.py                      # Evrişimli Sinir Ağı (RakamTanimaCNN) mimarisi
├── train.py                      # Model eğitimi, süre ölçümü, test ve hata raporu
├── predict.py                    # Kayıtlı model ile görüntü tahmini ve hata testleri
├── mnist_cnn.pth                 # Eğitilmiş ve kaydedilmiş model ağırlıkları
├── hatali_tahminler_raporu.png   # Test setinde yanlış tahmin edilen örneklerin görseli
├── ornek_rakam.png               # Tahmin testi için örnek rakam görüntüsü
├── gecersiz_dosya.txt            # Geçersiz dosya biçimi testi için metin dosyası
├── requirements.txt              # Proje bağımlılıkları
└── README.md                     # Proje dokümantasyonu
```


## Kurulum ve Ortam Yönetimi

Sistem paketleriyle çakışmayı önlemek için projede izole Python sanal ortamı (`venv`) kullanılmıştır.
### Bash
```t
# 1. Proje dizinine geçin
cd mnist_projesi

# 2. Sanal ortamı oluşturun
python3 -m venv venv

# 3. Sanal ortamı aktif edin (Linux)
source venv/bin/activate

# 4. Bağımlılıkları kurun (torch, torchvision, matplotlib, Pillow)
pip install --upgrade pip
pip install -r requirements.txt
```

## Veri Ön İşleme ve Model MimarisiVeri Seti

60.000 eğitim ve 10.000 test görüntüsünden oluşan MNIST el yazısı rakam veri seti.

### Ön İşleme (Preprocessing)
Dışarıdan yüklenen görüntüler `Pillow` ile 1 kanallı gri tonlamaya (`L` modu) ve `28x28` piksel boyutuna dönüştürülür, tensöre çevrilir ve MNIST istatistiklerine (`mean=0.1307`, `std=0.3081`) göre normalize edilir.

### Model Mimarisi (`model.py`)

* `Conv2d (1 → 32, 3x3)` + `ReLU`   

* `Conv2d (32 → 64, 3x3)` + `ReLU` + `MaxPool2d (2x2)`

* `Dropout (0.25)` + `Flatten`

* `Linear (9216 → 128)` + `ReLU` + `Dropout (0.5)`

* `Linear (128 → 10)`

### Eğitim Ayarları
`CrossEntropyLoss` kayıp fonksiyonu, `Adam` optimizasyon algoritması (`lr=0.001`), `batch_size=64` ve `3 Epoch`. 

## Kullanım

### Modeli Eğitme ve Değerlendirme

Bash
```
python3 train.py
```

Bu komut veri setini indirir, modeli eğitir, eğitim süresini ve test doğruluğunu terminale yazdırır. Eğitilen ağırlıkları `mnist_cnn.pth` olarak, yanlış tahmin edilen ilk 10 örneği ise `hatali_tahminler_raporu.png` olarak kaydeder.

## Tahmin Uygulaması ve Hata Testleri

```
Bash
python3 train.py
```

Kayıtlı modeli diskten yükleyerek örnek görüntü üzerinde tahmin üretir ve hata yönetimi senaryolarını çalıştırır

## Eğitim ve Test Sonuçları

* Epoch Sayısı:3

* Toplam Eğitim Süresi 27.29 saniye

* Test Veri Sayısı: 10.000

* Doğru Tahmin Sayısı: 9.891

* Hatalı Tahmin Sayısı: 109

* Test Doğruluğu: %98.91

* Hatalı Tahminler Görseli: Hatalı tahminlerin büyük çoğunluğunun silik yazılmış veya şekil olarak birbirine benzeyen rakamlardan (örneğin 8–9, 6–0, 7–2) kaynaklandığı gözlemlenmiştir.

## Hata Yönetimi ve Uç Durum Testleri (`predict.py`)
Uygulamanın beklenmeyen girdilerde çökmesini önlemek amacıyla aşağıdaki 4 senaryo test edilmiştir:

### Geçerli Görüntü Tahmini

`ornek_rakam.png` dosyası ön işlemeden geçirilerek `mnist_cnn.pth` ile başarıyla tahmin edilmiştir.

### Geçersiz Dosya Biçimi Testi

Resim olmayan `gecersiz_dosya.txt` verildiğinde `PIL.UnidentifiedImageError` yakalanarak kullanıcıya açıklayıcı hata mesajı döndürülmüştür.

### Bulunamayan Görüntü Dosyası Testi

Dizinde olmayan `olmayan_resim.png` girildiğinde `FileNotFoundError` ile güvenli uyarı verilmiştir.

### Eksik Model Dosyası Testi

 Var olmayan `olmayan_model.pth` yolu verildiğinde `os.path.exists` kontrolü ile modelin eksik olduğu tespit edilip program güvenli şekilde sonlandırılmıştır.
