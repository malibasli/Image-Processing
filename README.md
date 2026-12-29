# Diyabetik Retinopati Fundus Görüntülerinde İyileştirme Yöntemlerinin Karşılaştırmalı Analizi

Bu proje, farklı aydınlatma ve kamera koşullarına sahip diyabetik retinopati (DR) fundus görüntüleri üzerinde **klasik görüntü işleme yöntemlerini** (makine öğrenmesi / derin öğrenme kullanmadan) karşılaştırmalı olarak incelemektedir. Amaç; retina dokusunun doğal rengini koruyarak, optik diskte parlama (doyma) ve gürültü artışına yol açmadan lezyon görünürlüğünü en dengeli biçimde artıran ön işleme yöntemini ve parametrelerini belirlemektir.

---

## 1. Veri Seti ve Kullanılan Görüntüler

Deneylerde iki farklı açık kaynaklı veri setinden seçilmiş toplam **7 adet fundus görüntüsü** kullanılmıştır:

* **APTOS 2019 (4 görüntü):** Farklı aydınlatma ve kadraj özelliklerini temsil etmek üzere seçilmiştir (`APTOS_karanlik`, `APTOS_parlak`, `APTOS_kucuk_fov`, `APTOS_normal`).
* **IDRiD — A. Segmentation (3 görüntü):** Uzman tarafından piksel düzeyinde işaretlenmiş **13 adet lezyon/optik disk maskesi** (`MA`: mikroanevrizma, `HE`: kanama, `EX`: sert eksuda, `SE`: yumuşak eksuda, `OD`: optik disk) içeren görüntülerdir (`IDRID_ince_MA`, `IDRID_yogun_EX`, `IDRID_karma`).

> **Not:** IDRiD uzman maskeleri herhangi bir model eğitimi için değil, yalnızca iyileştirme sonrası lezyon kontrastının (`CNR`) ve optik disk parlamasının sayısal olarak ölçülmesi için kullanılmıştır.

---

## 2. Uygulanan İşlem Adımları (Pipeline)

Tüm deney tek bir Python betiği (`kodlar/fundus_demo_sade.py`) ile sırasıyla şu adımları gerçekleştirir:

1. **Meta Veri Kontrolü (`meta_hazirla`):** `metrikler/secilen_goruntuler_meta.csv` dosyası yoksa veya içindeki dosya yolları geçersizse, `orijinal/` ve `orijinal_maskeler/` klasörlerini tarayarak otomatik olarak oluşturur.
2. **Adım 2 — Dairesel Kırpma ve 512×512 Ölçekleme:** Kırmızı kanal üzerinden retina dairesi tespit edilir. Kenar parlamalarını atıp IDRiD lezyon kaybını en aza indirmek için $0.99 \times r$ oranında dairesel maske uygulanır. Görüntüler `INTER_AREA`, uzman maskeleri ise ikili yapıyı (`0/255`) bozmamak için `INTER_NEAREST` ile `512×512` PNG formatına indirgenir.
3. **Adım 3 — Morfolojik Retina (ROI) Maskesi:** Kırmızı kanal eşikleme, morfolojik açma/kapama, delik doldurma (`floodFill`), en büyük bağlı bileşeni seçme ve hafif erozyon adımlarıyla siyah arka planı retinadan ayıran temiz bir ROI maskesi üretilir. Tüm metrikler yalnızca bu retina alanı içinde hesaplanır.
4. **Adım 4 — Deney 1: Gamma (Güç Yasası) Dönüşümü ($s = r^\gamma$):** Yalnızca parlaklık (`HSV-V`) kanalına uygulanır. 6 sabit değer ($\gamma \in \{0.3, 0.4, 0.6, 1.5, 2.2, 3.0\}$) ile görüntünün ortalama parlaklığına göre otomatik hesaplanan 2 adaptif hedef ($0.55$ ve $0.60$) karşılaştırılır.
5. **Adım 5 — Deney 2: Global Histogram Eşitleme (HE):** Hem *"siyah arka plan dahil (tüm kare) vs. yalnızca retina (ROI maskeli)"* farkı hem de kanal seçiminin (`HSV-V`, `LAB-L`, `RGB`) renk kayması ve kontrast üzerindeki etkisi incelenir.
6. **Adım 6 — Deney 3: CLAHE (Sınırlı Uyarlamalı HE):**
   * **Parametre ızgarası:** $\text{clipLimit} \in \{1.0, 2.0, 3.0, 4.0\}$ × $\text{tileGridSize} \in \{(4,4), (8,8), (16,16)\}$.
   * **Kenar halesi (halo) ablasyonu:** Siyah arka planın kenarlarda yapay hale oluşturmasını önlemek için `distance_transform_edt` ile en yakın retina pikseliyle doldurma (`sinir_dolgulu`) ve dolgusuz (`ham_roi0`) uygulama kıyaslanır.
   * **Kanal ablasyonu:** `HSV-V`, `LAB-L`, `RGB` ve yalnızca yeşil kanal (`G_mono`) çıktıları karşılaştırılır.
7. **Adım 7 — Nihai Karşılaştırma:** Üç deneyden seçilen 11 temsilci ayar aynı tabloda ve grafikte yan yana değerlendirilir.

---

## 3. Değerlendirme Metrikleri

Tüm ölçümler yalnızca retina maskesi (`ROI`) içindeki pikseller üzerinden hesaplanır:

* **Görüntü Kalitesi:** Ortalama parlaklık ($\mu$), parlaklık değişimi (`AMBE` ↓), kontrast ($\sigma$ ↑), Shannon entropisi ($H$ ↑), tam siyah/beyaz kırpma oranı (`clip_toplam_pct` ↓), Immerkaer Laplacian medyan gürültü kestirimi (`gurultu_mad` ↓), kenar halesi (`halo_delta` → 0), renk kayması (`renk_dH_deg` ↓ ve `renk_dAB` ↓).
* **Lezyon Görünürlüğü (yalnızca IDRiD):** Mikroanevrizma (`CNR_MA` ↑), kanama (`CNR_HE` ↑), sert eksuda (`CNR_EX` ↑), yumuşak eksuda (`CNR_SE` ↑) için yeşil kanalda Kontrast-Gürültü Oranı (`CNR`) ve optik disk parlama/doyma oranı (`OD_sat_rgb255_pct` ↓).

---

## 4. Klasör Yapısı

```text
Image Ödevi/
├── kodlar/
│   └── fundus_demo_sade.py      # Tüm deneyi çalıştıran ana Python kodu
├── orijinal/                    # 7 adet ham fundus görüntüsü
├── orijinal_maskeler/           # 13 adet IDRiD uzman maskesi (.tif)
├── metrikler/                   # CSV formatında tüm sayısal sonuç ve özet tablolar
├── grafikler/                   # fig1 – fig6 arası tüm karşılaştırma grafikleri
├── ara_islemler/                # Kırpılmış, maskelenmiş ve iyileştirilmiş tüm PNG çıktılar
│   ├── base_512/
│   ├── maskeler_512/
│   ├── roi_maskeleri/
│   ├── deney1_gamma/
│   ├── deney2_global_he/
│   └── deney3_clahe/
└── README.md
```

---

## 5. Kendi Bilgisayarında Çalıştırma Rehberi

Teslim edilen klasörde çalıştırılmış tüm sonuçlar (`metrikler/`, `grafikler/`, `ara_islemler/`) halihazırda mevcuttur. Deneyi kendi bilgisayarınızda sıfırdan tekrar çalıştırmak için aşağıdaki adımları izleyin:

### Adım 1: Gerekli Kütüphaneleri Kurun
Python 3.9 veya üzeri kurulu olduğundan emin olun ve terminalde şu komutu çalıştırın:

```bash
pip install opencv-python numpy pandas matplotlib pillow scipy ipython
```

### Adım 2: Kodun Başındaki Drive Satırlarını Yerel Yola Çevirin
`kodlar/fundus_demo_sade.py` dosyasını bir metin düzenleyici veya IDE (VS Code vb.) ile açın ve en üstteki Colab/Drive bağlantı satırlarını şu şekilde güncelleyin:

```python
# Bu iki satırı silin veya başına # koyarak yorum satırı yapın:
# from google.colab import drive
# drive.mount("/content/drive")

# Klasör yolunu bilgisayarınızdaki 'Image Ödevi' klasörünü gösterecek şekilde değiştirin:
ODEV = Path(__file__).resolve().parent.parent
BASE_PROJE = ODEV.parent
```

*(Eğer kodu `kodlar/` klasörü dışından veya bir Jupyter Notebook içinden çalıştırıyorsanız, `ODEV = Path("C:/.../Image Ödevi")` şeklinde doğrudan klasör yolunu yazabilirsiniz.)*

### Adım 3: Kodu Çalıştırın
Terminalde `Image Ödevi/` klasörünün içindeyken şu komutu çalıştırın:

```bash
python kodlar/fundus_demo_sade.py
```

### Çalıştırma Sonrası
* Orijinal görüntülerin (`orijinal/`) ve maskelerin (`orijinal_maskeler/`) üzerine **yazılmaz**, yalnızca okunur.
* `metrikler/`, `grafikler/` ve `ara_islemler/` klasörlerindeki tüm CSV ve PNG çıktıları otomatik olarak güncellenir.
* Tablo ve grafiklerin ekranda doğrudan önizlenmesini isterseniz kodu Jupyter Notebook / VS Code Interactive ortamında çalıştırabilirsiniz; normal terminalde çalıştırıldığında tüm çıktılar ilgili klasörlere kaydedilir.

---

## 6. Kaynaklar

* **APTOS 2019 Blindness Detection Dataset** (Kaggle)
* **IDRiD — Indian Diabetic Retinopathy Image Dataset** (Porwal vd., 2018)
* Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing*.