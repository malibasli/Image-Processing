# ===== Fundus görüntü iyileştirme: tüm deney tek hücrede =====
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from google.colab import drive
from IPython.display import display, Image as Goster
from PIL import Image
from scipy.ndimage import distance_transform_edt

drive.mount("/content/drive")

# Klasör yolu farklıysa yalnızca bu satırı değiştir
BASE_PROJE = Path("/content/drive/MyDrive/Bitirme Projesi")
ODEV = BASE_PROJE / "Image Ödevi"

METRIK = ODEV / "metrikler"
GRAFIK = ODEV / "grafikler"
ARA    = ODEV / "ara_islemler"
BASE   = ARA / "base_512"
MASKE  = ARA / "maskeler_512"
ROI    = ARA / "roi_maskeleri"

LEZYONLAR = ["MA", "HE", "EX", "SE"]   # mikroanevrizma, kanama, sert ve yumuşak eksuda

#Görüntü Özelliklerinin Çıkartılması
ORIJINAL = ODEV / "orijinal"
ORIJINAL_MASKE = ODEV / "orijinal_maskeler"


def meta_hazirla():
    """secilen_goruntuler_meta.csv yoksa, yolu bozuksa veya şeması eksikse 21 sütunlu birebir sürümü üretir."""
    METRIK.mkdir(parents=True, exist_ok=True)
    meta = METRIK / "secilen_goruntuler_meta.csv"
    maske_kodlari = LEZYONLAR + ["OD"]
    sutunlar = [
        "veri_seti", "rol", "id_code", "sinif_diagnosis",
        "orig_w", "orig_h", "parlaklik_roi", "std_roi", "siyah_oran_pct",
        "kaynak_yol", "hedef_yol",
    ] + [s for mk in maske_kodlari for s in (f"{mk}_px", f"{mk}_maske_hedef")]
    uzanti = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    # Geçerli 21 sütunlu CSV zaten varsa dokunma; eski 9 sütunlu veya bozuk CSV'yi otomatik yenile
    if meta.is_file():
        try:
            df = pd.read_csv(meta)
            if not df.empty and list(df.columns) == sutunlar:
                yollar = list(df["hedef_yol"]) + [
                    v for k in maske_kodlari
                    for v in df[f"{k}_maske_hedef"].dropna() if str(v).strip()
                ]
                if all(pd.notna(y) and Path(str(y)).is_file() for y in yollar):
                    print(f"Hazır CSV geçerli: {meta} ({len(df)} görüntü, {len(df.columns)} sütun)")
                    return
        except Exception:
            pass

    if not ORIJINAL.is_dir():
        raise FileNotFoundError(f"Görüntü klasörü bulunamadı: {ORIJINAL}")

    # 01_goruntu_secimi.py ile birebir satır sırası (yeni eklenen görüntüler sona alfabetik gelir)
    sira_onceligi = [
        "APTOS_karanlik", "APTOS_parlak", "APTOS_kucuk_fov", "APTOS_normal",
        "IDRID_ince_MA", "IDRID_yogun_EX", "IDRID_karma",
    ]
    sira_no = {r: i for i, r in enumerate(sira_onceligi)}

    # 1.Ay/ klasörü varsa etiket ve kaynak yolu oradan okur; yoksa bilinen 7 görüntü için yedekler devreye girer
    bilinen_sinif = {"4a693dd3921a": 4.0, "cd29c88c9e36": 2.0, "80f6b30ece8c": 0.0, "8e67f2d7e0ee": 0.0}
    bilinen_idrid = {"IDRiD_29", "IDRiD_10", "IDRiD_22"}
    aptos_sinif = dict(bilinen_sinif)
    train_csv = BASE_PROJE / "1.Ay" / "Aptos2019" / "train_1.csv"
    if train_csv.is_file():
        lbl = pd.read_csv(train_csv)
        aptos_sinif.update(zip(
            lbl["id_code"].astype(str).apply(lambda s: Path(s.strip()).stem),
            lbl["diagnosis"],
        ))

    def kaynak_bul(vset, kimlik, uz):
        if vset == "APTOS":
            adaylar = [
                BASE_PROJE / "1.Ay" / "Aptos2019" / "train_images" / "train_images" / f"{kimlik}{uz}",
                BASE_PROJE / "1.Ay" / "Aptos2019" / "train_images" / f"{kimlik}{uz}",
            ]
        else:
            adaylar = [
                BASE_PROJE / "1.Ay" / "IDRID" / "A. Segmentation" / "A. Segmentation"
                / "1. Original Images" / "a. Training Set" / f"{kimlik}{uz}",
            ]
            idrid_kok = BASE_PROJE / "1.Ay" / "IDRID" / "A. Segmentation"
            if not adaylar[0].is_file() and idrid_kok.is_dir():
                bulunan = [
                    q for q in idrid_kok.rglob(f"{kimlik}{uz}")
                    if q.is_file() and "original" in str(q).lower()
                ]
                if bulunan:
                    return str(bulunan[0])
        for a in adaylar:
            if a.is_file():
                return str(a)
        return str(adaylar[0]) if kimlik in (set(bilinen_sinif) | bilinen_idrid) else ""

    def mask_oku_binary(yol):
        """RGBA/LA maskelerde alfa kanalını yok sayarak güvenli bool maske döndürür."""
        with Image.open(yol) as im:
            arr = np.array(im)
        if arr.ndim == 3:
            veri = arr[:, :, :3] if arr.shape[2] >= 3 else arr[:, :, :1]
            return np.any(veri > 0, axis=2)
        return arr > 0

    def hizli_parlaklik_roi(yol):
        """01_goruntu_secimi.py ile birebir boyut, ROI parlaklık/std ve siyah alan hesabı."""
        with Image.open(yol) as im:
            w, h = im.size
            im.draft("RGB", (600, 600))
            im = im.convert("RGB")
            im.thumbnail((520, 520))
            arr = np.array(im)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        roi = gray > 10
        parl = float(gray[roi].mean()) if roi.any() else 0.0
        std = float(gray[roi].std()) if roi.any() else 0.0
        siyah_pct = float((~roi).mean() * 100.0)
        return w, h, round(parl, 2), round(std, 2), round(siyah_pct, 2)

    maskeler = {}
    if ORIJINAL_MASKE.is_dir():
        for p in ORIJINAL_MASKE.iterdir():
            if p.is_file() and p.suffix.lower() in uzanti and "_" in p.stem:
                kimlik, mk = p.stem.rsplit("_", 1)
                if mk.upper() in maske_kodlari:
                    maskeler[(kimlik.lower(), mk.upper())] = p

    satirlar = []
    for p in sorted(ORIJINAL.iterdir()):
        if not p.is_file() or p.suffix.lower() not in uzanti or "__" not in p.stem:
            continue
        rol, kimlik = p.stem.split("__", 1)
        vset = "IDRiD" if rol.upper().startswith("IDRID") or kimlik.upper().startswith("IDRID") else "APTOS"
        w, h, parl, std, siyah_pct = hizli_parlaklik_roi(p)

        satir = {
            "veri_seti": vset,
            "rol": rol,
            "id_code": kimlik,
            "sinif_diagnosis": aptos_sinif.get(kimlik, np.nan) if vset == "APTOS" else np.nan,
            "orig_w": w,
            "orig_h": h,
            "parlaklik_roi": parl,
            "std_roi": std,
            "siyah_oran_pct": siyah_pct,
            "kaynak_yol": kaynak_bul(vset, kimlik, p.suffix.lower()),
            "hedef_yol": str(p),
        }
        for mk in maske_kodlari:
            mp = maskeler.get((kimlik.lower(), mk))
            px_val = int(np.count_nonzero(mask_oku_binary(mp))) if mp is not None else 0
            satir[f"{mk}_px"] = px_val
            satir[f"{mk}_maske_hedef"] = str(mp) if px_val > 0 else ""
        satirlar.append(satir)

    if not satirlar:
        raise FileNotFoundError(f"{ORIJINAL} içinde 'rol__id_code' formatında görüntü yok.")

    satirlar.sort(key=lambda s: (sira_no.get(s["rol"], len(sira_onceligi)), s["rol"], s["id_code"]))
    pd.DataFrame(satirlar, columns=sutunlar).to_csv(meta, index=False)
    print(f"CSV oluşturuldu: {meta} ({len(satirlar)} görüntü, {len(sutunlar)} sütun)")


# ======================================================================
# ORTAK FONKSİYONLAR (tüm adımlar bunları kullanır)
# ======================================================================
def oku_rgb(yol):
    with Image.open(yol) as im:
        return np.array(im.convert("RGB"))


def kaydet(resim, yol):
    Image.fromarray(resim).save(yol, format="PNG")


def elips(boyut):
    """Morfolojik işlemlerde kullanılan elips biçimli çekirdek."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boyut, boyut))


def klasor_hazirla(klasor):
    """Klasörü oluşturur, önceki çalıştırmadan kalan PNG'leri siler."""
    klasor.mkdir(parents=True, exist_ok=True)
    for eski in klasor.glob("*.png"):
        eski.unlink()


def goruntuleri_yukle():
    """Her görüntüyü retina maskesi ve (IDRiD ise) uzman maskeleriyle birlikte verir."""
    for _, s in pd.read_csv(METRIK / "roi_maske_ozeti.csv").iterrows():
        rol, kimlik = s["rol"], s["id_code"]
        yol = BASE / f"{rol}__{kimlik}.png"
        roi = np.array(Image.open(ROI / f"{rol}__{kimlik}.png")) > 0
        base = oku_rgb(yol)
        base[~roi] = 0                       # retina dışı tamamen siyah

        uzman = {}
        if str(s["veri_seti"]).upper() == "IDRID":
            for mk in LEZYONLAR + ["OD"]:
                mp = MASKE / f"{kimlik}_{mk}.png"
                if mp.exists():
                    uzman[mk] = np.array(Image.open(mp)) > 0

        # Kenar bölgeleri: gürültü ve hale ölçümü için
        r8 = roi.astype(np.uint8)
        e6, e16, e40 = (cv2.erode(r8, elips(k)) > 0 for k in (13, 33, 81))

        yield {"bilgi": {"veri_seti": s["veri_seti"], "rol": rol, "id_code": kimlik},
               "rol": rol, "kimlik": kimlik, "yol": yol, "base": base, "roi": roi,
               "uzman": uzman, "ic": e6, "dis_halka": roi & ~e16, "ic_halka": e16 & ~e40}


def entropi(degerler):
    p = np.bincount(degerler, minlength=256) / degerler.size
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def olc(g, cikti, mono=False):
    """Bir çıktı görüntüsünün tüm metriklerini (yalnızca retina içinde) hesaplar."""
    roi, base = g["roi"], g["base"]
    gri_g = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    gri_c = cv2.cvtColor(cikti, cv2.COLOR_RGB2GRAY)
    hsv_g = cv2.cvtColor(base, cv2.COLOR_RGB2HSV)
    hsv_c = cv2.cvtColor(cikti, cv2.COLOR_RGB2HSV)
    piksel = gri_c[roi]
    ort = float(piksel.mean())
    siyah = float((piksel == 0).mean() * 100)
    beyaz = float((piksel == 255).mean() * 100)

    # Gürültü: Laplacian filtresinin medyanından kestirilir (Immerkaer)
    cekirdek = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    lap = cv2.filter2D(gri_c.astype(np.float64), cv2.CV_64F, cekirdek)
    gurultu = float(np.median(np.abs(lap[g["ic"]])) * 1.4826 / 6) if g["ic"].any() else np.nan

    # Hale: dış kenar halkasındaki parlaklık değişimi - iç halkadaki değişim
    hale = np.nan
    if g["dis_halka"].any() and g["ic_halka"].any():
        fark = lambda h: float(gri_c[h].mean()) - float(gri_g[h].mean())
        hale = fark(g["dis_halka"]) - fark(g["ic_halka"])

    # Renk kayması: ton açısı farkı (dH) ve LAB renk farkı (dAB)
    dh = dab = np.nan
    if not mono:
        renkli = roi & (hsv_g[:, :, 1] > 10)
        dh = 0.0
        if renkli.any():
            f = np.abs(hsv_c[:, :, 0][renkli].astype(np.float32) - hsv_g[:, :, 0][renkli])
            dh = float((np.minimum(f, 180 - f) * 2).mean())
        lab_g = cv2.cvtColor(base, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_c = cv2.cvtColor(cikti, cv2.COLOR_RGB2LAB).astype(np.float32)
        d = (lab_c - lab_g)[roi]
        dab = float(np.sqrt(d[:, 1] ** 2 + d[:, 2] ** 2).mean())

    m = {
        "mu_roi_gri": round(ort, 2),
        "v_ort_roi": round(float(hsv_c[:, :, 2][roi].mean()), 2),
        "ambe": round(abs(ort - float(gri_g[roi].mean())), 2),
        "sigma_roi": round(float(piksel.std()), 2),
        "entropi_H": round(entropi(piksel), 4),
        "unik_seviye": int(np.unique(piksel).size),
        "clip_0_pct": round(siyah, 3),
        "clip_255_pct": round(beyaz, 3),
        "clip_toplam_pct": round(siyah + beyaz, 3),
        "bg_gri_ort": round(float(gri_c[~roi].mean()), 2) if (~roi).any() else 0.0,
        "gurultu_mad": round(gurultu, 4),
        "halo_delta": round(hale, 3),
        "renk_dH_deg": round(dh, 3),
        "renk_dAB": round(dab, 3),
        "OD_sat_gri255_pct": np.nan,
        "OD_sat_rgb255_pct": np.nan,
        **{f"CNR_{lk}": np.nan for lk in LEZYONLAR},
    }

    # Optik diskte parlama (doyma) oranı
    od = g["uzman"].get("OD", roi & False) & roi
    if od.any():
        m["OD_sat_gri255_pct"] = round(float((gri_c[od] == 255).mean() * 100), 3)
        m["OD_sat_rgb255_pct"] = round(float((cikti[od].max(axis=1) == 255).mean() * 100), 3)

    # CNR: lezyon ile çevresindeki halka arasındaki kontrast (yeşil kanal)
    yesil = cikti[:, :, 1].astype(np.float64)
    for lk in LEZYONLAR:
        if lk not in g["uzman"]:
            continue
        lez = g["uzman"][lk] & roi
        halka = (cv2.dilate(lez.astype(np.uint8), elips(15)) > 0) & ~lez & roi
        if lez.any() and halka.any():
            sapma = float(yesil[halka].std())
            if sapma > 1e-9:
                m[f"CNR_{lk}"] = round(abs(float(yesil[lez].mean()) - float(yesil[halka].mean())) / sapma, 4)
    return m


# Tablolarda görünen adlar. +1: yüksek iyi, -1: düşük iyi, 0: yalnızca bilgi
KALITE = {
    "mu_roi_gri": ("Parlaklık", 0), "ambe": ("Parlaklık Değişimi ↓", -1),
    "sigma_roi": ("Kontrast ↑", 1), "entropi_H": ("Detay (Entropi) ↑", 1),
    "clip_toplam_pct": ("Tam Siyah/Beyaz % ↓", -1), "gurultu_mad": ("Gürültü ↓", -1),
    "renk_dH_deg": ("Renk Kayması ° ↓", -1),
}
LEZYON = {
    "CNR_MA": ("Mikroanevrizma ↑", 1), "CNR_HE": ("Kanama ↑", 1),
    "CNR_EX": ("Sert Eksuda ↑", 1), "CNR_SE": ("Yumuşak Eksuda ↑", 1),
    "OD_sat_rgb255_pct": ("Optik Disk Parlaması % ↓", -1),
}


def goster_tablo(df, baslik, yonler=None):
    """Başlıklı tablo gösterir; her sütunda en iyi yöntemi yeşil işaretler."""
    stil = df.style.set_caption(baslik).format(precision=2, na_rep="-")
    stil = stil.set_table_styles([
        {"selector": "caption", "props": "font-size:15px; font-weight:bold; text-align:left; padding:8px 0"},
        {"selector": "th, td", "props": "padding:5px 12px; text-align:center"},
    ])

    def en_iyi(sutun, yon):
        aday = sutun.drop("Orijinal", errors="ignore").dropna() * yon
        return ["background-color:#b7e4c7; color:black" if i in aday.index and aday[i] == aday.max()
                else "" for i in sutun.index]

    for sutun, yon in (yonler or {}).items():
        if yon:
            stil = stil.apply(en_iyi, yon=yon, subset=[sutun])
    if yonler is None:
        stil = stil.hide(axis="index")
    display(stil)


def metrik_tablolari(df, adlar, baslik):
    """Seçilen yöntemler için iki tablo: görüntü kalitesi ve lezyon görünürlüğü."""
    def yap(veri, sutunlar, ad):
        t = veri.groupby("ayar")[list(sutunlar)].mean().reindex(list(adlar))
        t = t.rename(index=adlar, columns={k: v[0] for k, v in sutunlar.items()})
        t.index.name = "Yöntem"
        goster_tablo(t, ad, {v[0]: v[1] for v in sutunlar.values()})

    yap(df, KALITE, f"{baslik}: Görüntü kalitesi (tüm görüntülerin ortalaması)")
    yap(df[df["veri_seti"].str.upper() == "IDRID"], LEZYON,
        f"{baslik}: Lezyon görünürlüğü (IDRiD ortalaması)")


def resim_izgarasi(alan, satirlar, sutunlar):
    """satirlar: {rol: {anahtar: resim}}, sutunlar: [(anahtar, başlık)]"""
    eksen = alan.subplots(len(satirlar), len(sutunlar), squeeze=False)
    for i, (rol, resimler) in enumerate(satirlar.items()):
        for j, (anahtar, baslik) in enumerate(sutunlar):
            eksen[i, j].imshow(resimler[anahtar])
            eksen[i, j].axis("off")
            ust = baslik if i == 0 else ""
            eksen[i, j].set_title(f"{ust}\n{rol}".strip() if j == 0 else ust, fontsize=10)


def sekil_kaydet(fig, ad):
    GRAFIK.mkdir(parents=True, exist_ok=True)
    fig.savefig(GRAFIK / ad, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# ADIM 2: Kırpma ve 512x512
# ======================================================================
def adim2():
    """Siyah kenarları kırpar, retinayı daire içine alır ve 512x512 yapar."""
    for d in (BASE, MASKE):
        d.mkdir(parents=True, exist_ok=True)
    R_ORAN = 0.99   # dairenin %99'u tutulur, kenardaki parlama atılır

    def daire_bul(rgb):
        """Kırmızı kanaldan retina dairesinin merkezini ve yarıçapını bulur."""
        h, w = rgb.shape[:2]
        olcek = min(1.0, 640 / max(h, w))
        kucuk = rgb
        if olcek < 1.0:
            kucuk = cv2.resize(rgb, (int(round(w * olcek)), int(round(h * olcek))),
                               interpolation=cv2.INTER_AREA)
        ikili = (cv2.medianBlur(kucuk[:, :, 0], 7) > 10).astype(np.uint8) * 255
        ikili = cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, elips(5))
        ikili = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, elips(7))
        n, _, stats, _ = cv2.connectedComponentsWithStats(ikili, connectivity=8)
        if n <= 1:
            return w / 2, h / 2, max(w, h) / 2
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh = stats[i, :4]
        return (x + bw / 2) / olcek, (y + bh / 2) / olcek, max(bw, bh) / 2 / olcek

    def kare_daire_kes(resim, cx, cy, r):
        """Daireyi kare tuvale oturtur, dairenin dışını siyah yapar."""
        h, w = resim.shape[:2]
        rk, rm = int(round(r)), int(round(R_ORAN * r))
        kenar = 2 * rk
        tuval = np.zeros((kenar, kenar) + resim.shape[2:], dtype=np.uint8)
        x0, y0 = int(round(cx)) - rk, int(round(cy)) - rk
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x0 + kenar), min(h, y0 + kenar)
        tuval[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = resim[sy0:sy1, sx0:sx1]
        yy, xx = np.ogrid[:kenar, :kenar]
        tuval[(xx - rk) ** 2 + (yy - rk) ** 2 > rm ** 2] = 0
        return tuval

    geo, tablo, onizleme = [], [], {}
    for _, s in pd.read_csv(METRIK / "secilen_goruntuler_meta.csv").iterrows():
        rol, kimlik = s["rol"], s["id_code"]
        rgb = oku_rgb(s["hedef_yol"])
        cx, cy, r = daire_bul(rgb)

        # 1) Görüntüyü kes, küçült, kaydet
        base = cv2.resize(kare_daire_kes(rgb, cx, cy, r), (512, 512), interpolation=cv2.INTER_AREA)
        kaydet(base, BASE / f"{rol}__{kimlik}.png")

        # 2) Uzman maskelerine (IDRiD) aynı işlemi uygula
        korunan = []
        for mk in LEZYONLAR + ["OD"]:
            yol = s.get(f"{mk}_maske_hedef")
            if pd.isna(yol) or not Path(str(yol)).is_file():
                continue
            m = np.array(Image.open(yol))
            if m.ndim == 3:
                m = np.any(m[:, :, :3 if m.shape[2] >= 3 else 1] > 0, axis=2)
            m = (m > 0).astype(np.uint8) * 255
            kesik = kare_daire_kes(m, cx, cy, r)
            korunan.append(100 * np.count_nonzero(kesik) / max(1, np.count_nonzero(m)))
            kaydet(cv2.resize(kesik, (512, 512), interpolation=cv2.INTER_NEAREST),
                   MASKE / f"{kimlik}_{mk}.png")

        siyah = (cv2.cvtColor(base, cv2.COLOR_RGB2GRAY) == 0).mean() * 100
        geo.append({"veri_seti": s["veri_seti"], "rol": rol, "id_code": kimlik,
                    "siyah_base512_pct": round(float(siyah), 2)})
        tablo.append({"Görüntü": rol, "Veri seti": s["veri_seti"],
                      "Eski boyut": f"{rgb.shape[1]} x {rgb.shape[0]}", "Yeni boyut": "512 x 512",
                      "Korunan uzman işareti (en az)": f"%{min(korunan):.1f}" if korunan else "maske yok"})
        onizleme[rol] = (rgb, base)

    pd.DataFrame(geo).to_csv(METRIK / "geometri_parametreleri.csv", index=False)

    # Şekil: üst satır orijinal, alt satır kırpılmış
    fig, eksen = plt.subplots(2, len(onizleme), figsize=(3 * len(onizleme), 6.4), squeeze=False)
    for i, (rol, resimler) in enumerate(onizleme.items()):
        for j, (resim, ad) in enumerate(zip(resimler, ("Orijinal", "Kırpılmış"))):
            eksen[j, i].imshow(resim)
            eksen[j, i].set_title(f"{rol}\n{ad}", fontsize=10)
            eksen[j, i].axis("off")
    plt.tight_layout()
    sekil_kaydet(fig, "fig1_circle_crop_kontrol.png")
    goster_tablo(pd.DataFrame(tablo), "Adım 2: Kırpma ve boyutlandırma")


# ======================================================================
# ADIM 3: Morfolojik ROI (retina) maskesi
# ======================================================================
def adim3():
    """Retina bölgesini siyah arka plandan ayıran maskeyi üretir."""
    ROI.mkdir(parents=True, exist_ok=True)
    ORNEKLER = ["APTOS_karanlik", "APTOS_parlak", "IDRID_karma"]

    def roi_uret(rgb):
        # 1) Eşikleme: kırmızı kanalda 8'den parlak pikseller retina sayılır
        esik = (rgb[:, :, 0] > 8).astype(np.uint8) * 255
        # 2) Açma gürültüyü siler, kapama küçük boşlukları birleştirir
        temiz = cv2.morphologyEx(esik, cv2.MORPH_OPEN, elips(5))
        temiz = cv2.morphologyEx(temiz, cv2.MORPH_CLOSE, elips(7))
        # 3) Delik doldurma: dışarıdan ulaşılamayan siyah alanlar deliktir
        cerceve = cv2.copyMakeBorder(temiz, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dis = cerceve.copy()
        cv2.floodFill(dis, None, (0, 0), 255)
        dolu = (cerceve | cv2.bitwise_not(dis))[1:-1, 1:-1]
        # 4) En büyük parçayı tut (tek retina)
        n, etiket, stats, _ = cv2.connectedComponentsWithStats(dolu, connectivity=8)
        if n <= 1:
            raise RuntimeError("ROI maskesi boş çıktı!")
        parca = (etiket == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8) * 255
        # 5) Erozyon: kenardaki geçiş piksellerini hafifçe içeri çeker
        return esik, temiz, parca, cv2.erode(parca, elips(3))

    kayit, tablo, ornek = [], [], {}
    for _, s in pd.read_csv(METRIK / "geometri_parametreleri.csv").iterrows():
        rol, kimlik = s["rol"], s["id_code"]
        rgb = oku_rgb(BASE / f"{rol}__{kimlik}.png")
        asamalar = roi_uret(rgb)
        kaydet(asamalar[-1], ROI / f"{rol}__{kimlik}.png")
        ic = asamalar[-1] > 0

        # Uzman işaretlerinin kaçı maskenin içinde kaldı?
        icinde = []
        for mk in LEZYONLAR + ["OD"]:
            yol = MASKE / f"{kimlik}_{mk}.png"
            if str(s["veri_seti"]).upper() == "IDRID" and yol.exists():
                m = np.array(Image.open(yol)) > 0
                if m.any():
                    icinde.append(100 * (m & ic).sum() / m.sum())

        alan = float(ic.mean() * 100)
        kayit.append({"veri_seti": s["veri_seti"], "rol": rol, "id_code": kimlik,
                      "roi_alan_pct": round(alan, 2)})
        tablo.append({"Görüntü": rol, "Veri seti": s["veri_seti"],
                      "Retina alanı": f"%{alan:.1f}", "Arka plan": f"%{100 - alan:.1f}",
                      "Maske içinde kalan uzman işareti (en az)": f"%{min(icinde):.1f}" if icinde else "maske yok"})
        if rol in ORNEKLER:
            ornek[rol] = dict(enumerate((rgb,) + asamalar))

    pd.DataFrame(kayit).to_csv(METRIK / "roi_maske_ozeti.csv", index=False)

    # Şekil: her satır bir örnek, her sütun bir aşama
    basliklar = ["Giriş", "1) Eşikleme", "2) Açma + Kapama",
                 "3-4) Delik doldurma + En büyük parça", "5) Son maske"]
    plt.rcParams["image.cmap"], eski_harita = "gray", plt.rcParams["image.cmap"]
    fig = plt.figure(figsize=(17, 10), layout="constrained")
    resim_izgarasi(fig, {r: ornek[r] for r in ORNEKLER}, list(enumerate(basliklar)))
    sekil_kaydet(fig, "fig2_morfolojik_roi_maskesi.png")
    plt.rcParams["image.cmap"] = eski_harita
    goster_tablo(pd.DataFrame(tablo), "Adım 3: Retina maskesi")


# ======================================================================
# ADIM 4: Deney 1 - Gamma dönüşümü (s = r^γ)
# ======================================================================
def adim4():
    """γ<1 görüntüyü açar, γ>1 koyulaştırır. Yalnızca parlaklık (HSV-V) kanalına uygulanır."""
    cikis = ARA / "deney1_gamma"
    klasor_hazirla(cikis)
    ORNEKLER = ["APTOS_karanlik", "APTOS_parlak", "IDRID_karma"]
    satirlar, ornek, gammalar = [], {}, {}

    for g in goruntuleri_yukle():
        hsv = cv2.cvtColor(g["base"], cv2.COLOR_RGB2HSV)
        v_ort = float(hsv[:, :, 2][g["roi"]].mean()) / 255

        # 6 sabit gamma + 2 otomatik gamma (görüntünün parlaklığına göre hesaplanır)
        plan = [(f"g{x:.1f}", "sabit", x, np.nan) for x in (0.3, 0.4, 0.6, 1.5, 2.2, 3.0)]
        for hedef in (0.55, 0.60):
            gm = np.log(hedef) / np.log(np.clip(v_ort, 1e-6, 1 - 1e-6))
            plan.append((f"g_adap_{hedef:.2f}", "adaptif", float(np.clip(gm, 0.3, 3.0)), hedef))

        ortak = {**g["bilgi"], "mu_norm_giris_V": round(v_ort, 4)}
        satirlar.append({**ortak, "ayar": "base_roi", "tip": "baseline", "kanal": "ORIJINAL",
                         "gamma": 1.0, "m_hedef": np.nan, "dosya_yolu": str(g["yol"]),
                         **olc(g, g["base"])})
        resimler = {"base_roi": g["base"]}

        for ayar, tip, gamma, hedef in plan:
            tablo = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
            yeni = hsv.copy()
            yeni[:, :, 2] = cv2.LUT(hsv[:, :, 2], tablo)
            out = cv2.cvtColor(yeni, cv2.COLOR_HSV2RGB)
            out[~g["roi"]] = 0
            yol = cikis / f"{g['rol']}__{g['kimlik']}__{ayar}.png"
            kaydet(out, yol)
            satirlar.append({**ortak, "ayar": ayar, "tip": tip, "kanal": "HSV-V",
                             "gamma": round(gamma, 4), "m_hedef": hedef,
                             "dosya_yolu": str(yol), **olc(g, out)})
            resimler[ayar] = out
        if g["rol"] in ORNEKLER:
            ornek[g["rol"]] = resimler
            gammalar[g["rol"]] = plan[-2][2]

    df = pd.DataFrame(satirlar)
    df.to_csv(METRIK / "deney1_gamma_ozeti.csv", index=False)

    # Şekil: üstte dönüşüm eğrileri, altta örnekler
    fig = plt.figure(figsize=(17, 13), layout="constrained")
    ust, alt = fig.subfigures(2, 1, height_ratios=[1, 2])
    ax = ust.subplots()
    r = np.linspace(0, 1, 256)
    for x in (0.3, 0.4, 0.6, 1.0, 1.5, 2.2, 3.0):
        ax.plot(r, r ** x, ls=":" if x == 1 else "-", label=f"γ = {x}")
    for rol, gm in gammalar.items():
        ax.plot(r, r ** gm, ls="--", label=f"Otomatik {rol} (γ={gm:.2f})")
    ax.set(title="Gamma dönüşüm eğrileri", xlabel="Giriş parlaklığı", ylabel="Çıkış parlaklığı")
    ax.legend(fontsize=8, ncol=2)
    resim_izgarasi(alt, {k: ornek[k] for k in ORNEKLER}, [
        ("base_roi", "Orijinal"), ("g0.4", "γ = 0.4"), ("g0.6", "γ = 0.6"),
        ("g1.5", "γ = 1.5"), ("g3.0", "γ = 3.0"), ("g_adap_0.55", "Otomatik γ")])
    sekil_kaydet(fig, "fig3_gamma_egri_ve_grid.png")

    adlar = {"base_roi": "Orijinal",
             **{f"g{x}": f"Gamma {x}" for x in (0.3, 0.4, 0.6, 1.5, 2.2, 3.0)},
             "g_adap_0.55": "Otomatik Gamma (0.55)", "g_adap_0.60": "Otomatik Gamma (0.60)"}
    metrik_tablolari(df, adlar, "Gamma")


# ======================================================================
# ADIM 5: Deney 2 - Global Histogram Eşitleme (HE)
# ======================================================================
def he_tablosu(degerler):
    """Kümülatif histogramdan (CDF) dönüşüm tablosu: s = 255 × CDF(r)."""
    hist = np.bincount(degerler.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist) / hist.sum()
    return np.rint(255 * cdf).astype(np.uint8), hist, cdf


def adim5():
    """İki soru: Maske kullanmak fark ediyor mu? Hangi kanalda eşitlemeli?"""
    cikis = ARA / "deney2_global_he"
    klasor_hazirla(cikis)
    ORNEKLER = ["APTOS_karanlik", "APTOS_kucuk_fov", "IDRID_karma"]
    KANALLAR = {"HSV-V": (cv2.COLOR_RGB2HSV, cv2.COLOR_HSV2RGB, 2),
                "LAB-L": (cv2.COLOR_RGB2LAB, cv2.COLOR_LAB2RGB, 0)}

    def he_uygula(g, kapsam, kanal):
        def esitle(k):
            # tum_kare: histogram siyah arka planla; roi: yalnızca retina pikselleriyle
            kaynak = k if kapsam == "tum" else k[g["roi"]]
            return cv2.LUT(k, he_tablosu(kaynak)[0])

        if kanal == "RGB":
            out = np.dstack([esitle(g["base"][:, :, i]) for i in range(3)])
        else:
            git, don, i = KANALLAR[kanal]
            uzay = cv2.cvtColor(g["base"], git)
            uzay[:, :, i] = esitle(uzay[:, :, i])
            out = cv2.cvtColor(uzay, don)
        if kapsam == "roi":
            out[~g["roi"]] = 0
        return out

    satirlar, ornek, v = [], {}, {}
    for g in goruntuleri_yukle():
        ortak = {**g["bilgi"], "roi_alan_pct": round(float(g["roi"].mean() * 100), 2)}
        satirlar.append({**ortak, "ayar": "base_roi", "kapsam": "baseline", "kanal": "ORIJINAL",
                         "dosya_yolu": str(g["yol"]), **olc(g, g["base"])})
        resimler = {"base_roi": g["base"]}
        for kapsam, kapsam_adi in (("tum", "tum_kare"), ("roi", "roi_maskeli")):
            for kanal in ("HSV-V", "LAB-L", "RGB"):
                ayar = f"{kapsam}_{kanal}"
                out = he_uygula(g, kapsam, kanal)
                yol = cikis / f"{g['rol']}__{g['kimlik']}__{ayar}.png"
                kaydet(out, yol)
                satirlar.append({**ortak, "ayar": ayar, "kapsam": kapsam_adi, "kanal": kanal,
                                 "dosya_yolu": str(yol), **olc(g, out)})
                resimler[ayar] = out
        if g["rol"] in ORNEKLER:
            ornek[g["rol"]] = resimler
            v[g["rol"]] = (cv2.cvtColor(g["base"], cv2.COLOR_RGB2HSV)[:, :, 2], g["roi"])

    df = pd.DataFrame(satirlar)
    df.to_csv(METRIK / "deney2_global_he_ozeti.csv", index=False)

    # Şekil: histogram, CDF eğrileri, çıkış histogramı ve örnekler
    kanal_v, roi = v["APTOS_kucuk_fov"]
    lut_tum, hist_tum, cdf_tum = he_tablosu(kanal_v)
    lut_roi, hist_roi, cdf_roi = he_tablosu(kanal_v[roi])
    fig = plt.figure(figsize=(19, 13), layout="constrained")
    ust, alt = fig.subfigures(2, 1, height_ratios=[1, 2.2])
    a1, a2, a3 = ust.subplots(1, 3)
    a1.plot(hist_tum + 1, color="red", label="Tüm kare")
    a1.plot(hist_roi + 1, color="blue", label="Yalnızca retina")
    a1.set(yscale="log", title="Giriş histogramı (siyah arka plan r=0'da tepe yapar)")
    a2.plot([0, 255], [0, 255], ":", color="gray", label="Değişim yok")
    a2.plot(255 * cdf_tum, color="red", label="Tüm kare CDF")
    a2.plot(255 * cdf_roi, color="blue", label="Retina CDF")
    k_v, k_roi = v["APTOS_karanlik"]
    a2.plot(255 * he_tablosu(k_v[k_roi])[2], "--", color="green", label="Retina CDF (karanlık)")
    a2.set(title=f"Dönüşüm eğrileri (tüm karede siyah → {lut_tum[0]})")
    for tablo, renk, ad in ((None, "gray", "Giriş"), (lut_tum, "red", "Tüm kare HE"), (lut_roi, "blue", "Retina HE")):
        deger = kanal_v[roi] if tablo is None else cv2.LUT(kanal_v, tablo)[roi]
        a3.plot(np.bincount(deger, minlength=256), color=renk, label=ad)
    a3.set(title="Retina içi çıkış histogramı")
    for a in (a1, a2, a3):
        a.legend(fontsize=8)
    resim_izgarasi(alt, {k: ornek[k] for k in ORNEKLER}, [
        ("base_roi", "Orijinal"),
        ("tum_HSV-V", "Tüm kare HSV-V"), ("tum_LAB-L", "Tüm kare LAB-L"), ("tum_RGB", "Tüm kare RGB"),
        ("roi_HSV-V", "Maskeli HSV-V"), ("roi_LAB-L", "Maskeli LAB-L"), ("roi_RGB", "Maskeli RGB")])
    sekil_kaydet(fig, "fig4_he_hist_cdf_ve_grid.png")

    adlar = {"base_roi": "Orijinal",
             "tum_HSV-V": "HE tüm kare (HSV-V)", "tum_LAB-L": "HE tüm kare (LAB-L)", "tum_RGB": "HE tüm kare (RGB)",
             "roi_HSV-V": "HE maskeli (HSV-V)", "roi_LAB-L": "HE maskeli (LAB-L)", "roi_RGB": "HE maskeli (RGB)"}
    metrik_tablolari(df, adlar, "Global HE")


# ======================================================================
# ADIM 6: Deney 3 - CLAHE (bölgesel, sınırlı histogram eşitleme)
# ======================================================================
def adim6():
    """clipLimit: kontrast sınırı. tile: görüntünün kaça bölündüğü (8 = 8x8 parça)."""
    cikis = ARA / "deney3_clahe"
    klasor_hazirla(cikis)
    CLIP, TILE = [1.0, 2.0, 3.0, 4.0], [4, 8, 16]
    ORNEKLER = ["APTOS_karanlik", "APTOS_parlak", "IDRID_karma"]

    # (ayar adı, deney türü, kanal, clip, tile, kenar yöntemi)
    plan = [(f"c{c:.1f}_t{t}", "izgara", "HSV-V", c, t, "sinir_dolgulu") for c in CLIP for t in TILE]
    plan += [("ham_c2.0_t8", "sinir_ablation", "HSV-V", 2.0, 8, "ham_roi0"),
             ("ham_c4.0_t8", "sinir_ablation", "HSV-V", 4.0, 8, "ham_roi0")]
    plan += [(f"{k}_c2.0_t8", "kanal_ablation", k, 2.0, 8, "sinir_dolgulu") for k in ("LAB-L", "RGB", "G_mono")]

    def clahe_uygula(g, yakin, kanal, clip, tile, kenar):
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))

        def esitle(k):
            # Dolgulu: siyah arka plan yerine en yakın retina pikseli konur (kenar halesini önler)
            if kenar == "sinir_dolgulu" and yakin is not None:
                k = k[yakin[0], yakin[1]]
            return clahe.apply(np.ascontiguousarray(k))

        rgb = g["base"]
        if kanal == "RGB":
            out = np.dstack([esitle(rgb[:, :, i]) for i in range(3)])
        elif kanal == "G_mono":
            out = np.dstack([esitle(rgb[:, :, 1])] * 3)
        else:
            hsv = kanal == "HSV-V"
            i = 2 if hsv else 0
            uzay = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV if hsv else cv2.COLOR_RGB2LAB)
            uzay[:, :, i] = esitle(uzay[:, :, i])
            out = cv2.cvtColor(uzay, cv2.COLOR_HSV2RGB if hsv else cv2.COLOR_LAB2RGB)
        out[~g["roi"]] = 0
        return out

    satirlar, ornek = [], {}
    for g in goruntuleri_yukle():
        roi = g["roi"]
        yakin = None if roi.all() else distance_transform_edt(~roi, return_indices=True)[1]
        satirlar.append({**g["bilgi"], "ayar": "base_roi", "tip": "baseline", "kanal": "ORIJINAL",
                         "clip_limit": np.nan, "tile_n": np.nan, "sinir_mod": "yok",
                         "dosya_yolu": str(g["yol"]), **olc(g, g["base"])})
        resimler = {"base_roi": g["base"]}
        for ayar, tip, kanal, clip, tile, kenar in plan:
            out = clahe_uygula(g, yakin, kanal, clip, tile, kenar)
            yol = cikis / f"{g['rol']}__{g['kimlik']}__{ayar}.png"
            kaydet(out, yol)
            satirlar.append({**g["bilgi"], "ayar": ayar, "tip": tip, "kanal": kanal,
                             "clip_limit": clip, "tile_n": tile, "sinir_mod": kenar,
                             "dosya_yolu": str(yol), **olc(g, out, mono=kanal == "G_mono")})
            resimler[ayar] = out
        if g["rol"] in ORNEKLER:
            ornek[g["rol"]] = resimler

    df = pd.DataFrame(satirlar)
    df.to_csv(METRIK / "deney3_clahe_ozeti.csv", index=False)

    # Şekil: iki ısı haritası, kenar halesi grafiği ve örnekler
    fig = plt.figure(figsize=(19, 14), layout="constrained")
    ust, alt = fig.subfigures(2, 1, height_ratios=[1, 2.2])
    a1, a2, a3 = ust.subplots(1, 3)
    izgara = df[df["tip"] == "izgara"]
    for ax, veri, sutun, harita, baslik in (
            (a1, izgara[izgara["veri_seti"].str.upper() == "IDRID"], "CNR_MA", "viridis", "Mikroanevrizma kontrastı"),
            (a2, izgara, "gurultu_mad", "YlOrRd", "Gürültü")):
        m = veri.pivot_table(index="tile_n", columns="clip_limit", values=sutun).loc[TILE, CLIP]
        cizim = ax.imshow(m.values, cmap=harita, aspect="auto")
        ax.set(title=baslik, xlabel="clipLimit", ylabel="tile", xticks=range(4), xticklabels=CLIP,
               yticks=range(3), yticklabels=TILE)
        for (i, j), deger in np.ndenumerate(m.values):
            ax.text(j, i, f"{deger:.2f}", ha="center", va="center", bbox=dict(fc="white", alpha=0.7, lw=0))
        ust.colorbar(cizim, ax=ax)
    hale = df.pivot(index="rol", columns="ayar", values="halo_delta")
    hale = hale[["ham_c2.0_t8", "c2.0_t8", "ham_c4.0_t8", "c4.0_t8"]]
    hale.columns = ["ham c=2", "dolgulu c=2", "ham c=4", "dolgulu c=4"]
    hale.plot.bar(ax=a3, rot=20)
    a3.set(title="Kenar halesi (0'a yakın iyi)", xlabel="")
    resim_izgarasi(alt, {k: ornek[k] for k in ORNEKLER}, [
        ("base_roi", "Orijinal"), ("c1.0_t8", "HSV-V c=1"), ("c2.0_t8", "HSV-V c=2"), ("c4.0_t8", "HSV-V c=4"),
        ("LAB-L_c2.0_t8", "LAB-L c=2"), ("RGB_c2.0_t8", "RGB c=2"), ("G_mono_c2.0_t8", "Yeşil kanal c=2")])
    sekil_kaydet(fig, "fig5_clahe_grid_ve_ablation.png")

    metrik_tablolari(df, {"base_roi": "Orijinal",
                          **{f"c{c:.1f}_t{t}": f"CLAHE c={c:.0f}, {t}x{t}" for c in CLIP for t in TILE}},
                     "CLAHE ayarları")
    metrik_tablolari(df, {"base_roi": "Orijinal", "c2.0_t8": "HSV-V (dolgulu)", "ham_c2.0_t8": "HSV-V (dolgusuz)",
                          "LAB-L_c2.0_t8": "LAB-L", "RGB_c2.0_t8": "RGB", "G_mono_c2.0_t8": "Yalnız yeşil kanal"},
                     "CLAHE kanal ve kenar karşılaştırması (c=2, 8x8)")


# ======================================================================
# ADIM 7: Nihai karşılaştırma
# ======================================================================
def adim7():
    """Üç deneyin seçilmiş ayarlarını yan yana karşılaştırır (Adım 4-6 sonuçlarından)."""
    # (kod, ad, grup, deney dosyası, o dosyadaki ayar adı)
    SECIM = [
        ("base_roi",         "Orijinal",                 "Baseline",  1, "base_roi"),
        ("gamma_sabit_0.6",  "Gamma 0.6",                "Gamma",     1, "g0.6"),
        ("gamma_adap_0.55",  "Otomatik Gamma (0.55)",    "Gamma",     1, "g_adap_0.55"),
        ("gamma_adap_0.60",  "Otomatik Gamma (0.60)",    "Gamma",     1, "g_adap_0.60"),
        ("he_tum_HSV-V",     "HE tüm kare",              "Global HE", 2, "tum_HSV-V"),
        ("he_roi_HSV-V",     "HE maskeli (HSV-V)",       "Global HE", 2, "roi_HSV-V"),
        ("he_roi_RGB",       "HE maskeli (RGB)",         "Global HE", 2, "roi_RGB"),
        ("clahe_c1.0_t8",    "CLAHE c=1, 8x8",           "CLAHE",     3, "c1.0_t8"),
        ("clahe_c2.0_t8",    "CLAHE c=2, 8x8",           "CLAHE",     3, "c2.0_t8"),
        ("clahe_c2.0_t16",   "CLAHE c=2, 16x16",         "CLAHE",     3, "c2.0_t16"),
        ("clahe_LAB-L_c2t8", "CLAHE LAB-L c=2, 8x8",     "CLAHE",     3, "LAB-L_c2.0_t8"),
    ]
    dosyalar = {1: "deney1_gamma_ozeti", 2: "deney2_global_he_ozeti", 3: "deney3_clahe_ozeti"}
    deney = {no: pd.read_csv(METRIK / f"{ad}.csv") for no, ad in dosyalar.items()}
    olcutler = ["mu_roi_gri", "ambe", "sigma_roi", "entropi_H", "unik_seviye", "clip_toplam_pct",
                "bg_gri_ort", "gurultu_mad", "halo_delta", "renk_dH_deg", "renk_dAB",
                "OD_sat_rgb255_pct"] + [f"CNR_{lk}" for lk in LEZYONLAR]

    parcalar = []
    for kod, ad, grup, no, ayar in SECIM:
        p = deney[no][deney[no]["ayar"] == ayar]
        p = p.reset_index(drop=True).assign(yontem_kodu=kod, etiket=ad, grup=grup, ayar=kod)
        parcalar.append(p[["veri_seti", "rol", "id_code", "yontem_kodu", "etiket", "grup",
                           "dosya_yolu", "ayar"] + olcutler])
    # Satırlar görüntü görüntü sıralanır (her görüntü için 11 yöntem)
    detay = pd.concat(parcalar).sort_index(kind="stable").reset_index(drop=True)
    detay.drop(columns="ayar").to_csv(METRIK / "final_karsilastirma_detay.csv", index=False)

    # Yöntem ortalamaları (lezyon ölçütleri yalnızca IDRiD görüntülerinden gelir)
    sira = [s[0] for s in SECIM]
    ort = detay.assign(halo_abs=detay["halo_delta"].abs()).groupby("yontem_kodu").mean(numeric_only=True).loc[sira]
    ozet = ort.rename(columns={"clip_toplam_pct": "clip_pct", "bg_gri_ort": "bg_gri", "renk_dH_deg": "dH_deg",
                               "renk_dAB": "dAB", "OD_sat_rgb255_pct": "OD_rgb_pct"})
    ozet = ozet.drop(columns=["mu_roi_gri", "halo_delta"])
    basamak = {"ambe": 2, "sigma_roi": 2, "entropi_H": 4, "unik_seviye": 1, "clip_pct": 3, "bg_gri": 2,
               "gurultu_mad": 3, "halo_abs": 2, "dH_deg": 3, "dAB": 2, "OD_rgb_pct": 2,
               **{f"CNR_{lk}": 4 for lk in LEZYONLAR}}
    bilgi = pd.DataFrame([s[:3] for s in SECIM], columns=["yontem_kodu", "etiket", "grup"]).set_index("yontem_kodu")
    bilgi.join(ozet.round(basamak)).reset_index().to_csv(METRIK / "final_karsilastirma_ozet.csv", index=False)

    # Şekil: üç grafik ve örnek çıktılar
    kilit = {"base_roi": "Orijinal", "gamma_adap_0.55": "Otomatik\nGamma", "he_roi_HSV-V": "Global\nHE",
             "clahe_c2.0_t8": "CLAHE\n8x8", "clahe_c2.0_t16": "CLAHE\n16x16", "clahe_LAB-L_c2t8": "CLAHE\nLAB-L"}
    t = ort.loc[list(kilit)].rename(index=kilit)
    fig = plt.figure(figsize=(19, 16), layout="constrained")
    ust, alt = fig.subfigures(2, 1, height_ratios=[1, 3])
    a1, a2, a3 = ust.subplots(1, 3)
    t[[f"CNR_{lk}" for lk in LEZYONLAR]].set_axis(
        ["Mikroanevrizma", "Kanama", "Sert eksuda", "Yumuşak eksuda"], axis=1).plot.bar(ax=a1, rot=0)
    a1.set_title("Lezyon kontrastı (yüksek iyi)")
    t["ambe"].plot.bar(ax=a2, rot=0)
    a2.set_title("Parlaklık değişimi (çubuk) ve gürültü (çizgi)")
    sag = a2.twinx()
    sag.plot(range(len(t)), t["gurultu_mad"].values, "ko-")
    sag.set_ylim(0)
    t["OD_sat_rgb255_pct"].plot.bar(ax=a3, rot=0, color="orange")
    a3.set_title("Optik disk parlaması % (düşük iyi)")
    for a in (a1, a2, a3):
        a.set_xlabel("")

    ORNEKLER = ["APTOS_karanlik", "APTOS_parlak", "IDRID_ince_MA", "IDRID_karma"]
    ornek = {r: {k: oku_rgb(detay[(detay["rol"] == r) & (detay["yontem_kodu"] == k)]["dosya_yolu"].iloc[0])
                 for k in kilit} for r in ORNEKLER}
    resim_izgarasi(alt, ornek, [(k, v.replace("\n", " ")) for k, v in kilit.items()])
    sekil_kaydet(fig, "fig6_yontemler_arasi_karsilastirma.png")

    metrik_tablolari(detay, {s[0]: s[1] for s in SECIM}, "NİHAİ KARŞILAŞTIRMA")


# ======================================================================
# ÇALIŞTIRMA
# ======================================================================
def calistir(no, baslik, fonk, sekil):
    print(f"\n{'#' * 20} ADIM {no}: {baslik} {'#' * 20}")
    fonk()
    display(Goster(filename=str(GRAFIK / sekil), width=1200))

meta_hazirla()
calistir(2, "Kırpma ve 512x512", adim2, "fig1_circle_crop_kontrol.png")
calistir(3, "Morfolojik ROI maskesi", adim3, "fig2_morfolojik_roi_maskesi.png")
calistir(4, "Gamma", adim4, "fig3_gamma_egri_ve_grid.png")
calistir(5, "Global HE", adim5, "fig4_he_hist_cdf_ve_grid.png")
calistir(6, "CLAHE", adim6, "fig5_clahe_grid_ve_ablation.png")
calistir(7, "Nihai karşılaştırma", adim7, "fig6_yontemler_arasi_karsilastirma.png")
print("\nTamamlandı. Tüm çıktılar:", ODEV)