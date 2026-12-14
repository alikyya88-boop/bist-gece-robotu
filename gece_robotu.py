"""GECE ROBOTU — "Günün yükselenlerini gece tut"

Her işlem günü:
  17:45-18:00  aksam_listesi.bat  -> 10 hisselik alış listesi
  18:00-18:08  Midas kapanış seansında listeyi al (eşit tutar)
  ertesi gün 09:40-09:55  Midas açılış seansında hepsini sat
  istediğin zaman  sonuc_takip.bat -> kâğıt üzerindeki sonuçlar

Kurallar:
  - BIST Tüm içinden son 20 günde TL hacmi en yüksek 150 hisse
  - Balon hisseler yok: son 1 yılda %150'den, son 6 ayda %90'dan fazla yükselenler çıkar
  - Spekülatif hisseler yok: son 60 günde 3.ten fazla tavan/taban olanlar çıkar
  - Bugün %9,5 ve üstü yükselen (tavana yakın) hisseler çıkar
  - Bugün %1'den az yükselenler, hacmi normalin altında olanlar ve 20 günlük ortalamanın altındakiler çıkar
  - Kalanlar arasından bugün en çok yükselen 10 hisse
"""
import os
import sys
import time
from datetime import datetime, date

import numpy as np
import pandas as pd

AYAR = {
    "portfoy": 30000,        # TL — kendi paranla değiştir
    "hisse_sayisi": 10,
    "likit_sayi": 150,
    "limit_gun_max": 3,      # son 60 günde en fazla kaç kez tavan/taban olmuş olabilir (spekülatif hisse filtresi)
    "tavan_sinir": 9.5,      # bugün bundan fazla yükselen alınmaz
    "balon_1yil": 150,       # son 250 gün getirisi % üst sınırı
    "balon_6ay": 90,         # son 120 gün getirisi % üst sınırı
    "hacim_min": 0.8,        # 17:00 sonrası çalışırsa; 17:00 öncesi otomatik 0.7 (gün bitmediği için)
    "ort20_ustu": True,      # fiyat 20 günlük ortalamanın üstünde olmalı
    "min_yukselis": 1.0,     # bugün en az bu kadar % yükselmiş olmalı
    "kayma": 0.05,           # kâğıt takipte alış ve satışta varsayılan kayma %
}

KLASOR = "veri_gece"
GUNLUK = os.path.join(KLASOR, "gunluk")
KAYIT = os.path.join(KLASOR, "kagit_islemler.csv")


def bp_al():
    try:
        import borsapy as bp
        return bp
    except ImportError:
        print("borsapy kurulu değil:  pip install borsapy pandas numpy")
        sys.exit(1)


def liste_al(bp):
    yol = os.path.join(KLASOR, "liste.csv")
    if os.path.exists(yol) and date.fromtimestamp(os.path.getmtime(yol)) == date.today():
        return pd.read_csv(yol, header=None)[0].tolist()
    s = list(bp.Index("XUTUM").component_symbols)
    pd.Series(s).to_csv(yol, index=False, header=False)
    return s


def gecmis_guncelle(bp, semboller):
    """2 yıllık günlük veri (hacim ve balon hesabı için). 3 günden eskiyse yenilenir."""
    os.makedirs(GUNLUK, exist_ok=True)
    eksik = [s for s in semboller
             if not os.path.exists(os.path.join(GUNLUK, f"{s}.csv"))
             or (date.today() - date.fromtimestamp(os.path.getmtime(os.path.join(GUNLUK, f"{s}.csv")))).days > 3]
    if eksik:
        print(f"{len(eksik)} hissenin geçmiş verisi güncelleniyor (ilk sefer 5-10 dakika, sonra 3 günde bir)...")
    for i, s in enumerate(eksik, 1):
        try:
            d = bp.Ticker(s).history(period="2y", interval="1d")
            if d is not None and not d.empty:
                d.to_csv(os.path.join(GUNLUK, f"{s}.csv"))
        except Exception:
            pass
        if i % 50 == 0:
            print(f"  {i}/{len(eksik)}")
        time.sleep(0.2)


def gunluk_oku(s):
    yol = os.path.join(GUNLUK, f"{s}.csv")
    if not os.path.exists(yol):
        return None
    d = pd.read_csv(yol)
    d["tarih"] = pd.to_datetime(d.iloc[:, 0].astype(str).str[:10])
    return d.drop_duplicates("tarih").set_index("tarih").sort_index()


def likidite(semboller, n):
    """Dünkü kapanışa kadar son 20 günde TL hacmi en yüksek n hisse ve son kapanışları."""
    bugun = pd.Timestamp(date.today())
    satir = []
    for s in semboller:
        d = gunluk_oku(s)
        if d is None:
            continue
        d = d[d.index < bugun]                      # bugünün yarım mumunu kullanma
        if len(d) < 60:
            continue
        satir.append(dict(hisse=s, tlh=(d.Close * d.Volume).tail(20).mean() / 1e6, kapanis=float(d.Close.iloc[-1])))
    return pd.DataFrame(satir).sort_values("tlh", ascending=False).head(n)


def aday_havuzu(semboller):
    return likidite(semboller, AYAR["likit_sayi"])


def anlik_degisim(bp, semboller):
    """Bugünkü (15 dk gecikmeli) fiyat ve dünkü kapanışa göre değişim."""
    bugun = date.today()
    satir = []
    for s in semboller:
        try:
            d = bp.Ticker(s).history(period="3mo", interval="1d")
            if d is None or len(d) < 22:
                continue
            if pd.Timestamp(d.index[-1]).date() != bugun:
                continue                             # bugün işlem görmemiş
            son, onceki = float(d.Close.iloc[-1]), float(d.Close.iloc[-2])
            hk = float(d.Volume.iloc[-1]) / float(d.Volume.iloc[-21:-1].mean())
            ort20 = float(d.Close.iloc[-20:].mean())
            satir.append(dict(hisse=s, fiyat=son, dun=onceki, degisim=(son / onceki - 1) * 100,
                              hacim_kat=hk, ort20_fark=(son / ort20 - 1) * 100))
        except Exception:
            pass
        time.sleep(0.15)
    return pd.DataFrame(satir)


ISTENEN_PAZARLAR = ("YILDIZ", "ANA PAZAR", "ALT PAZAR")
# KAP bazı hisselerde (ör. tahvili olan bankalar) tahvil pazarını döndürüyor; bu yüzden sadece
# açıkça istenmeyen pay pazarları elenir, diğerleri BIST Tüm üyesi olduğu için geçer.
ISTENMEYEN_PAZARLAR = ("YAKIN İZLEME", "PİYASA ÖNCESİ", "NİTELİKLİ YATIRIMCI İŞLEM", "GELİŞEN İŞLETMELER")
PAZAR_DOSYA = os.path.join(KLASOR, "pazar.csv")


def pazar_guncelle(semboller, gun=7, en_fazla=40):
    """Her hissenin pazarını KAP'tan alır, 7 günden eski kayıtları yeniler.
    KAP'a ulaşılamazsa son bilinen pazar kullanılır. Pazar değişikliklerini yazar."""
    kayit = pd.DataFrame(columns=["pazar", "tarih"])
    if os.path.exists(PAZAR_DOSYA):
        kayit = pd.read_csv(PAZAR_DOSYA, index_col=0, keep_default_na=False)
    bugun = pd.Timestamp(date.today())
    eski = [s for s in semboller if s not in kayit.index or not kayit.loc[s, "pazar"]
            or (bugun - pd.Timestamp(kayit.loc[s, "tarih"])).days >= gun][:en_fazla]
    degisen, hata = [], 0
    if eski:
        try:
            from borsapy._providers.kap import get_kap_provider
            kap = get_kap_provider()
        except Exception:
            kap = None
        for s in eski:
            try:
                pz = str((kap.get_company_details(s) or {}).get("market", "")).upper() if kap else ""
            except Exception:
                pz = ""
            if not pz:
                hata += 1
                continue
            onceki = kayit.loc[s, "pazar"] if s in kayit.index else ""
            if onceki and onceki != pz:
                degisen.append(f"{s}: {onceki} -> {pz}")
            kayit.loc[s, ["pazar", "tarih"]] = [pz, bugun.strftime("%Y-%m-%d")]
            time.sleep(0.2)
        kayit.to_csv(PAZAR_DOSYA)
    print(f"Pazar bilgisi: {len(eski)} hisse kontrol edildi"
          + (f", {hata} hisseye KAP'tan ulaşılamadı (son bilinen pazar kullanıldı)" if hata else ""))
    if degisen:
        print("PAZAR DEĞİŞİKLİĞİ: " + "; ".join(degisen))
    return kayit


def pazar_suz(semboller):
    kayit = pazar_guncelle(semboller)
    pz = {s: str(kayit.loc[s, "pazar"]).upper() if s in kayit.index else "" for s in semboller}
    bilinmeyen = [s for s in semboller if not pz[s]]
    if len(bilinmeyen) > 0.3 * len(semboller):
        print(f"UYARI: {len(bilinmeyen)} hissenin pazarı bilinmiyor; pazar filtresi bu çalışmada uygulanmadı.")
        return semboller
    secilen = [s for s in semboller if not any(p in pz[s] for p in ISTENMEYEN_PAZARLAR)]
    disari = [s for s in semboller if pz[s] and s not in secilen]
    print(f"Pazar filtresinden geçen: {len(secilen)} hisse"
          + (f" | diğer pazar (çıkarıldı): {len(disari)}" if disari else "")
          + (f" | pazarı bilinmeyen (geçti): {len(bilinmeyen)}" if bilinmeyen else ""))
    return secilen


def liste():
    bp = bp_al()
    os.makedirs(KLASOR, exist_ok=True)
    simdi = datetime.now()
    if simdi.weekday() >= 5:
        print("Bugün hafta sonu, borsa kapalı.")
        return

    import temel_robot
    T, t_uyari = temel_robot.oku()
    if t_uyari:
        print(t_uyari)
    if T is None:
        print("Temel kriter verisi olmadan liste üretilmedi. ALIM YAPMA.")
        return
    semboller = liste_al(bp)
    gecmis_guncelle(bp, semboller)
    havuz = aday_havuzu(semboller)
    havuz[["hisse"]].to_csv(os.path.join(KLASOR, "likit_liste.csv"), index=False)
    print(f"En likit {len(havuz)} hissenin güncel fiyatı alınıyor (15 dk gecikmeli)...")
    A = anlik_degisim(bp, havuz.hisse.tolist())
    if A.empty:
        print("Bugün için fiyat gelmedi (tatil olabilir). Alım yok.")
        return
    gecen = set(T[T.gecti].hisse)
    yukselen = A[(A.degisim > AYAR["min_yukselis"]) & (A.degisim < AYAR["tavan_sinir"])].sort_values("degisim", ascending=False)
    temel_rapor = temel_robot.rapor(T, adaylar=[h for h in yukselen.hisse if h not in gecen])
    A = A[A.hisse.isin(gecen)]
    print(f"Temel kriterlerden geçen likit hisse: {len(A)}")
    tavan = A[A.degisim >= AYAR["tavan_sinir"]]
    A = A[A.degisim < AYAR["tavan_sinir"]]
    if simdi.hour < 17:
        AYAR["hacim_min"] = 0.7
    zayif = A[(A.hacim_kat < AYAR["hacim_min"]) | ((A.ort20_fark < 0) & AYAR["ort20_ustu"])
              | (A.degisim <= AYAR["min_yukselis"])]
    print(f"Elenen: bugün %{AYAR['min_yukselis']:.0f}'den az yükselen {int((A.degisim <= AYAR['min_yukselis']).sum())}, "
          f"hacmi normalin altında {int((A.hacim_kat < AYAR['hacim_min']).sum())}, "
          f"20 günlük ortalamanın altında {int((A.ort20_fark < 0).sum())} hisse")
    if simdi.hour < 17:
        print("NOT: Gün bitmediği için bugünkü hacim henüz düşük görünür; hacim kuralı 17:45'ten önce doğru çalışmaz.")
    A = A[~A.hisse.isin(zayif.hisse)].sort_values("degisim", ascending=False)
    sec = A.head(AYAR["hisse_sayisi"]).copy()
    tutar = AYAR["portfoy"] / AYAR["hisse_sayisi"]
    sec["lot"] = np.maximum((tutar // (sec.fiyat * 1.10)).astype(int), 1)   # tavandan emirde %10 fazla bloke
    sec["tutar"] = sec.lot * sec.fiyat

    print("\n" + "=" * 58)
    print(f" GECE LİSTESİ  {simdi:%d.%m.%Y %H:%M}   (hisse başı ~{tutar:,.0f} TL)")
    print("=" * 58)
    print(f" {'Hisse':<8}{'Bugün %':>8}{'Hacim':>7}{'Fiyat':>10}{'Lot':>7}{'Tutar TL':>11}")
    for _, r in sec.iterrows():
        print(f" {r.hisse:<8}{r.degisim:>8.2f}{r.hacim_kat:>6.1f}x{r.fiyat:>10.2f}{r.lot:>7d}{r.tutar:>11,.0f}")
    print("-" * 58)
    print(f" Toplam: {sec.tutar.sum():,.0f} TL")
    if len(sec) < AYAR["hisse_sayisi"]:
        print(f" Not: kurala uyan sadece {len(sec)} hisse var; para bu hisselere bölünmedi, kalan nakitte bekler.")
    if len(tavan):
        print(f" Tavana yakın olduğu için alınmayan: {', '.join(tavan.hisse)}")
    print("\n NE YAPACAKSIN:")
    print("  1) 18:00-18:05 kapanış seansında TAVAN fiyattan limit alış gir (kapanış fiyatından dolar).")
    print("     Midas'ta hissede 'brüt takas', 'tek fiyat' gibi TEDBİR uyarısı varsa O HİSSEYİ ALMA.")
    print("  2) Yarın 09:40-09:55: her hisse için ALIŞ FİYATININ %0,2 ÜSTÜNE limit satış gir.")
    print("     (Kârda açılırsa açılış fiyatından satılır; zararda açılırsa maliyetine dönünce satılır.)")
    print("  3) Yarın 13:00: satılmayan kaldıysa emri iptal et, PİYASA emriyle sat.")
    print("=" * 58)
    print("\nTEMEL KRİTER RAPORU")
    print(temel_rapor)

    # kâğıt üzerinde takip kaydı
    sec2 = sec.assign(tarih=date.today().isoformat())[["tarih", "hisse", "fiyat", "lot", "degisim"]]
    if os.path.exists(KAYIT):
        eski = pd.read_csv(KAYIT)
        eski = eski[eski.tarih != date.today().isoformat()]   # aynı gün tekrar çalıştırılırsa son liste geçerli
        sec2 = pd.concat([eski, sec2])
    sec2.to_csv(KAYIT, index=False)
    with open(os.path.join(KLASOR, f"liste_{date.today():%Y%m%d}.txt"), "w", encoding="utf-8") as f:
        f.write(sec.to_string(index=False))


def _saatlik(bp, s):
    try:
        d = bp.Ticker(s).history(period="3mo", interval="1h")
        d = d.copy()
        d["tarih"] = pd.Series(d.index.astype(str), index=d.index).str[:10].values
        d["saat"] = pd.Series(d.index.astype(str), index=d.index).str[11:13].astype(int).values
        return d
    except Exception:
        return None


def sonuc():
    """Kayıtlı listelerin sonucu. Alış: kapanış fiyatı.
    Satış kuralı: açılış >= maliyet+%0,2 ise açılıştan; değilse 13:00'e kadar maliyet+%0,2'ye gelirse oradan;
    gelmezse 13:00 fiyatından. Karşılaştırma için 'sadece açılışta sat' sonucu da yazılır."""
    bp = bp_al()
    if not os.path.exists(KAYIT):
        print("Henüz kayıt yok. Önce aksam_listesi.bat çalıştır.")
        return
    K = pd.read_csv(KAYIT)
    satir, gun_cache, saat_cache = [], {}, {}
    for _, r in K.iterrows():
        if r.hisse not in gun_cache:
            try:
                d = bp.Ticker(r.hisse).history(period="3mo", interval="1d")
                d.index = pd.to_datetime(pd.Series(d.index).astype(str).str[:10]).values
                gun_cache[r.hisse] = d
            except Exception:
                gun_cache[r.hisse] = None
            saat_cache[r.hisse] = _saatlik(bp, r.hisse)
            time.sleep(0.15)
        d, hs = gun_cache[r.hisse], saat_cache[r.hisse]
        if d is None:
            continue
        t = pd.Timestamp(r.tarih)
        if t not in d.index:
            continue
        i = d.index.get_loc(t)
        if i + 1 >= len(d):
            continue                                  # henüz satış günü gelmedi
        al = float(d.Close.iloc[i])
        acilis = float(d.Open.iloc[i + 1])
        ert = d.index[i + 1].strftime("%Y-%m-%d")
        hedef = al * 1.002
        if acilis >= hedef:
            sat, nasil = acilis, "açılış"
        else:
            sat, nasil = None, None
            if hs is not None:
                x = hs[(hs.tarih == ert) & (hs.saat >= 10) & (hs.saat <= 12)].sort_values("saat")
                for _, b in x.iterrows():
                    if b.High >= hedef * 1.001:
                        sat, nasil = max(float(b.Open), hedef), f"maliyete döndü ({int(b.saat)}:00 civarı)"
                        break
                if sat is None and len(x):
                    sat, nasil = float(x.Close.iloc[-1]), "13:00 zararla"
            if sat is None:
                if hs is None or not len(hs[hs.tarih == ert]):
                    continue                          # saatlik veri yok / gün bitmedi
        k = AYAR["kayma"]
        net = (sat * (1 - k / 100) / (al * (1 + k / 100)) - 1) * 100
        net_acilis = (acilis * (1 - k / 100) / (al * (1 + k / 100)) - 1) * 100
        satir.append(dict(tarih=r.tarih, hisse=r.hisse, al=al, sat=sat, nasil=nasil, net=net, net_acilis=net_acilis))
    S = pd.DataFrame(satir)
    if S.empty:
        print("Sonuçlanmış işlem yok (ilk liste ertesi gün 13:00'ten sonra sonuçlanır).")
        return
    print("=" * 62)
    print(" KÂĞIT ÜZERİNDE SONUÇLAR (komisyon 0, kayma dahil)")
    print("=" * 62)
    son_gunler = sorted(S.tarih.unique())[-3:]
    for t, grp in S[S.tarih.isin(son_gunler)].groupby("tarih"):
        print(f" {t}: ortalama {grp.net.mean():+.2f}%   ({len(grp)} hisse, {int((grp.net < 0).sum())} zararlı)")
        for _, x in grp.iterrows():
            print(f"     {x.hisse:<7} al {x.al:>9.2f}  sat {x.sat:>9.2f}  {x.net:+6.2f}%   {x.nasil}")
    G = S.groupby("tarih").net.mean()
    print("-" * 62)
    print(" (Detay: son 3 gün. Tüm geçmiş: veri_gece/kagit_sonuclar.csv)")
    print(f" Gece sayısı: {len(G)}   artı: {(G > 0).sum()}   eksi: {(G <= 0).sum()}")
    print(f" İşlem başına ortalama: {S.net.mean():+.3f}%   zararlı işlem oranı: %{(S.net < 0).mean() * 100:.0f}")
    print(f" (Karşılaştırma - sadece açılışta satsaydık: {S.net_acilis.mean():+.3f}%, zararlı %{(S.net_acilis < 0).mean() * 100:.0f})")
    toplam = (S.groupby("tarih").net.sum() / AYAR["hisse_sayisi"]).sum()
    print(f" Portföye göre toplam: {toplam:+.2f}%  ≈ {AYAR['portfoy'] * toplam / 100:+,.0f} TL")
    print(" Beklenti (geçmiş test): işlem başına +%0,25 civarı, zararlı işlem ~%25")
    print("=" * 62)
    S.to_csv(os.path.join(KLASOR, "kagit_sonuclar.csv"), index=False)


def eposta_gonder(konu, metin):
    adres, sifre = os.environ.get("GMAIL_ADRES"), os.environ.get("GMAIL_SIFRE")
    alici = os.environ.get("ALICI") or adres
    if not adres or not sifre:
        print("(E-posta ayarı yok, sadece ekrana yazıldı)")
        return
    import smtplib, html
    from email.mime.text import MIMEText
    govde = "<pre style='font-family:Consolas,monospace;font-size:13px'>" + html.escape(metin) + "</pre>"
    m = MIMEText(govde, "html", "utf-8")
    m["Subject"], m["From"], m["To"] = konu, adres, alici
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(adres, sifre.replace(" ", ""))
        s.send_message(m)
    print("E-posta gönderildi:", alici)


def calistir_ve_gonder(fonk, konu):
    import io, contextlib, traceback
    tampon = io.StringIO()
    try:
        with contextlib.redirect_stdout(tampon):
            fonk()
    except Exception:
        tampon.write("\nHATA:\n" + traceback.format_exc())
        konu = "HATA - " + konu
    metin = tampon.getvalue()
    print(metin)
    eposta_gonder(konu, metin)


if __name__ == "__main__":
    mod = sys.argv[1] if len(sys.argv) > 1 else "liste"
    # "VERİ", "Veri", "LİSTE" gibi yazımları da kabul et (Türkçe büyük İ dahil)
    mod = mod.casefold().replace("i\u0307", "i").strip()
    bugun = date.today().strftime("%d.%m.%Y")
    if mod == "sonuc" or mod == "sonuç":
        calistir_ve_gonder(sonuc, f"Gece robotu - sonuçlar {bugun}")
    elif mod == "veri":
        import veri_biriktir
        veri_biriktir.main()
    elif mod != "liste":
        print(f"Bilinmeyen mod: {sys.argv[1]!r}. Geçerli modlar: liste / sonuc / veri")
    else:
        simdi = datetime.now()
        isaret = os.path.join(KLASOR, f"gonderildi_{date.today():%Y%m%d}.txt")
        onceden = False
        if os.path.exists(isaret):
            try:
                onceden = datetime.fromisoformat(open(isaret).read().strip()).hour >= 16
            except Exception:
                onceden = True
        if simdi.weekday() >= 5:
            print("Hafta sonu, liste yok.")
        elif onceden:
            print("Bugünün listesi daha önceki bir çalışmada gönderildi, tekrar gönderilmiyor.")
        else:
            dk = simdi.hour * 60 + simdi.minute
            if dk >= 18 * 60 + 5:
                konu = f"GEÇ KALDI - ALIM YAPMA (seans kapandı) - liste {bugun}"
            elif simdi.hour < 16:
                konu = f"DENEME (seans saati değil) - liste {bugun} ({simdi:%H:%M})"
            else:
                konu = f"Gece robotu - akşam listesi {bugun} ({simdi:%H:%M})"
            calistir_ve_gonder(liste, konu)
            os.makedirs(KLASOR, exist_ok=True)
            with open(isaret, "w") as f:
                f.write(simdi.isoformat())
