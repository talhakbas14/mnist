#!/usr/bin/env bash
# ==============================================================================
# Proje : Linux Üzerinde El Yazısı Rakam Tanıma Sistemi (MNIST - PyTorch CNN)
# Grup  : Grup 11 — Mehmet Ali Doğan & Talha Akbaş
# Dosya : setup.sh (Otomatik Ortam ve Bağımlılık Kurulum Betiği)
# ==============================================================================

set -e  # Herhangi bir komutta hata oluşursa betiği durdur

PROJE_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJE_DIZINI"

echo "=================================================================="
echo "  Linux Üzerinde El Yazısı Rakam Tanıma Sistemi - Kurulum Başlıyor"
echo "  Çalışma Dizini: $PROJE_DIZINI"
echo "=================================================================="

# 1. Sistem paketlerinin güncellenmesi ve Python araçlarının kurulması
echo ""
echo "[1/5] Sistem paketleri ve Python sanal ortam (venv) araçları kontrol ediliyor..."
sudo apt update && sudo apt install -y python3 python3-venv python3-pip

# 2. İzole Python sanal ortamının (venv) oluşturulması
echo ""
echo "[2/5] Python sanal ortamı (venv) oluşturuluyor..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "      -> 'venv' sanal ortamı başarıyla oluşturuldu."
else
    echo "      -> Mevcut 'venv' sanal ortamı bulundu, kullanılıyor."
fi

# Sanal ortamı etkinleştir
source venv/bin/activate

# 3. Bağımlılık dosyasının (requirements.txt) kontrolü / oluşturulması
echo ""
echo "[3/5] Bağımlılık listesi (requirements.txt) hazırlanıyor..."
if [ ! -f "requirements.txt" ]; then
    cat << 'EOF' > requirements.txt
torch
torchvision
matplotlib
Pillow
EOF
    echo "      -> 'requirements.txt' oluşturuldu."
else
    echo "      -> Mevcut 'requirements.txt' dosyası bulundu."
fi

# 4. Python kütüphanelerinin kurulması
echo ""
echo "[4/5] Gerekli Python kütüphaneleri kuruluyor (torch, torchvision, matplotlib, Pillow)..."
pip install --upgrade pip
pip install -r requirements.txt

# 5. Proje dosyalarının doğrulanması ve model mimarisi testi
echo ""
echo "[5/5] Proje dosyaları doğrulanıyor..."
EKSIK_DOSYA=0
for dosya in model.py train.py predict.py; do
    if [ -f "$dosya" ]; then
        echo "      [OK] $dosya bulundu."
    else
        echo "      [UYARI] $dosya bu dizinde bulunamadı!"
        EKSIK_DOSYA=1
    fi
done

if [ -f "model.py" ]; then
    echo ""
    echo "      Model mimarisi (RakamTanimaCNN) hızlı doğrulama testi çalıştırılıyor..."
    python3 model.py
fi

echo ""
echo "=================================================================="
echo "  Kurulum Tamamlandı!"
echo "  Kullanım Adımları:"
echo "    1. Sanal ortamı etkinleştirin : source venv/bin/activate"
echo "    2. Modeli eğitin (isteğe bağlı): python3 train.py"
echo "    3. Tahmin ve testleri çalıştırın : python3 predict.py"
echo "=================================================================="
