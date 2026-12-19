"""GECE ROBOTU — 3 kademe

1. KADEME (borsa sinyali): BIST100 Supertrend(14,3), dünkü kapanışa göre.
   AL  -> 2. kademeye geçilir.   SAT -> o gün ALIM YOK (liste sadece bilgi için gelir).
2. KADEME (temel kriterler): temel_robot.py — pazar, halka açıklık, F/K, PD/DD, özkaynak,
   FD/FAVÖK, borçluluk, faktoring/spor hariç.
3. KADEME (seçim): en likit 150 hisse içinden bugün %0-%9,5 yükselen, hacmi normalin
   en az 0,8 katı, fiyatı 20 günlük ortalamanın üstünde olanlardan; sıralama = bugünkü
   yükseliş sırası + oynaklık (ATR) sırası; en iyi 5 hisse.

Alış: 18:00-18:05 kapanış seansı, tavan fiyattan limit.
Satış: ertesi gün 09:40-09:55 alış +%0,5 limit; 13:00'te kalanı piyasadan.
Modlar: liste / sonuc / veri / dolar (dolar: USD/TRY ve BIST100 dolar bazlı veriyi kaydeder)
"""
import os
import sys
import time
from datetime import datetime, date

import numpy as np
import pandas as pd

AYAR = {
    "portfoy": 30000,        # TL — kendi paranla değiştir
    "hisse_sayisi": 5,
    "likit_sayi": 150,
    "limit_gun_max": 3,      # son 60 günde en fazla kaç kez tavan/taban olmuş olabilir (spekülatif hisse filtresi)
    "tavan_sinir": 9.5,      # bugün bundan fazla yükselen alınmaz
    "balon_1yil": 150,       # son 250 gün getirisi % üst sınırı
    "balon_6ay": 90,         # son 120 gün getirisi % üst sınırı
    "hacim_min": 0.8,        # 17:00 sonrası çalışırsa; 17:00 öncesi otomatik 0.7 (gün bitmediği için)
    "ort20_ustu": True,      # fiyat 20 günlük ortalamanın üstünde olmalı
    "min_yukselis": 0.0,     # bugün en az bu kadar % yükselmiş olmalı
    "satis_hedef": 0.5,      # ertesi gün limit satış: alış fiyatı + %0,5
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
            g = d.iloc[:-1]                          # dünkü kapanışa kadar (bugünkü yarım mum hariç)
            pc = g.Close.shift()
            tr = pd.concat([g.High - g.Low, (g.High - pc).abs(), (g.Low - pc).abs()], axis=1).max(axis=1)
            atr = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1] / g.Close.iloc[-1] * 100)
            satir.append(dict(hisse=s, fiyat=son, dun=onceki, degisim=(son / onceki - 1) * 100,
                              hacim_kat=hk, ort20_fark=(son / ort20 - 1) * 100, atr=atr))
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


def supertrend(D, n=14, k=3.0):
    """Supertrend: 1 = AL (yükseliş), 0 = SAT. D: günlük Open/High/Low/Close."""
    h, l, c = D.High.astype(float), D.Low.astype(float), D.Close.astype(float)
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    U = ((h + l) / 2 - k * atr).values
    Dn = ((h + l) / 2 + k * atr).values
    C = c.values
    FU, FD, T = U.copy(), Dn.copy(), np.ones(len(C))
    for i in range(1, len(C)):
        FU[i] = max(U[i], FU[i - 1]) if C[i - 1] > FU[i - 1] else U[i]
        FD[i] = min(Dn[i], FD[i - 1]) if C[i - 1] < FD[i - 1] else Dn[i]
        T[i] = 1 if C[i] > FD[i - 1] else (0 if C[i] < FU[i - 1] else T[i - 1])
    cizgi = np.where(T == 1, FU, FD)
    return pd.DataFrame({"sinyal": T, "cizgi": cizgi, "kapanis": C}, index=D.index)


SON_KAPI = {"durum": None}


def piyasa_kapisi(bp):
    """1. KADEME: BIST100 Supertrend(14,3), DÜNKÜ kapanışa göre. AL ise 2. kademeye geçilir, SAT ise alım yok.
    Hesaplanamazsa güvenli tarafta kalır: SAT sayılır."""
    try:
        d = bp.Index("XU100").history(period="2y", interval="1d")
        d.index = pd.to_datetime(pd.Series(d.index).astype(str).str[:10]).values
        d = d[d.index < pd.Timestamp(date.today())]          # bugünkü mum kapanmadı, dünküne kadar
        st = supertrend(d)
        son = st.iloc[-1]
        durum = "AL" if son.sinyal == 1 else "SAT"
        degisim = st.sinyal.ne(st.sinyal.shift()).cumsum()
        bas = st.index[degisim == degisim.iloc[-1]][0]
        gun = int((degisim == degisim.iloc[-1]).sum())
        uzak = (son.kapanis / son.cizgi - 1) * 100
        return dict(durum=durum, tarih=st.index[-1], bas=bas, gun=gun, kapanis=son.kapanis, cizgi=son.cizgi, uzak=uzak)
    except Exception as e:
        return dict(durum="SAT", hata=str(e)[:200])


def kapi_yaz(K):
    print("=" * 58)
    if "hata" in K:
        print(" 1. KADEME — BORSA SİNYALİ: HESAPLANAMADI")
        print(f"   ({K['hata']})")
        print("   Güvenli tarafta kalınıyor: SAT sayıldı, BUGÜN ALIM YOK.")
    else:
        isim = "AL ✅" if K["durum"] == "AL" else "SAT ⛔"
        print(f" 1. KADEME — BORSA SİNYALİ (BIST100 Supertrend 14,3): {isim}")
        print(f"   {K['tarih']:%d.%m.%Y} kapanış {K['kapanis']:,.0f}  |  çizgi {K['cizgi']:,.0f}  |  fark %{K['uzak']:+.1f}")
        print(f"   Bu sinyal {K['bas']:%d.%m.%Y}'den beri sürüyor ({K['gun']} işlem günü).")
        if K["durum"] == "AL":
            print("   → 2. kademeye geçildi.")
        else:
            print("   → BUGÜN ALIM YOK. Aşağıdaki liste sadece bilgi içindir, ALMA.")
            print(f"   (BIST100 kapanışta {K['cizgi']:,.0f} üstüne çıkarsa yarın AL'a döner.)")
    print("=" * 58)


def liste():
    bp = bp_al()
    os.makedirs(KLASOR, exist_ok=True)
    simdi = datetime.now()
    if simdi.weekday() >= 5:
        print("Bugün hafta sonu, borsa kapalı.")
        return

    kapi = piyasa_kapisi(bp)
    SON_KAPI["durum"] = kapi["durum"]
    kapi_yaz(kapi)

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
    # 3. kademe sıralaması: yükseliş sırası + oynaklık (ATR) sırası (adaylar arasında, filtreden önce)
    aday = A[A.degisim > AYAR["min_yukselis"]].copy()
    aday["skor"] = aday.degisim.rank(pct=True) + aday.atr.rank(pct=True)
    A = A.merge(aday[["hisse", "skor"]], on="hisse", how="left")
    A = A[~A.hisse.isin(zayif.hisse)].sort_values("skor", ascending=False)
    sec = A.head(AYAR["hisse_sayisi"]).copy()
    tutar = AYAR["portfoy"] / AYAR["hisse_sayisi"]
    sec["lot"] = np.maximum((tutar // (sec.fiyat * 1.10)).astype(int), 1)   # tavandan emirde %10 fazla bloke
    sec["tutar"] = sec.lot * sec.fiyat

    print("\n" + "=" * 58)
    if kapi["durum"] != "AL":
        print(" ⛔ 1. KADEME SAT — BU LİSTEYİ ALMA (sadece bilgi)")
    print(f" GECE LİSTESİ  {simdi:%d.%m.%Y %H:%M}   (hisse başı ~{tutar:,.0f} TL)")
    print("=" * 58)
    print(f" {'Hisse':<8}{'Bugün %':>8}{'ATR %':>6}{'Hacim':>7}{'Fiyat':>10}{'Lot':>7}{'Tutar TL':>11}")
    for _, r in sec.iterrows():
        print(f" {r.hisse:<8}{r.degisim:>8.2f}{r.atr:>6.1f}{r.hacim_kat:>6.1f}x{r.fiyat:>10.2f}{r.lot:>7d}{r.tutar:>11,.0f}")
        print(f"          -> yarın satış limiti ≈ {r.fiyat * (1 + AYAR['satis_hedef'] / 100):.2f}  (gerçek alış fiyatın +%{AYAR['satis_hedef']:.1f})")
    print("-" * 58)
    print(f" Toplam: {sec.tutar.sum():,.0f} TL")
    if len(sec) < AYAR["hisse_sayisi"]:
        print(f" Not: kurala uyan sadece {len(sec)} hisse var; para bu hisselere bölünmedi, kalan nakitte bekler.")
    if len(tavan):
        print(f" Tavana yakın olduğu için alınmayan: {', '.join(tavan.hisse)}")
    print("\n NE YAPACAKSIN:")
    if kapi["durum"] != "AL":
        print("  BUGÜN HİÇBİR ŞEY ALMA. (1. kademe SAT)")
        print("  Elinde dünden kalan hisse varsa satış kuralı aynen geçerli:")
        print("  09:40-09:55 alış +%0,5 limit satış, 13:00'te kalanı piyasadan sat.")
    else:
        print("  1) 18:00-18:05 kapanış seansında TAVAN fiyattan limit alış gir (kapanış fiyatından dolar).")
        print("     Midas'ta hissede 'brüt takas', 'tek fiyat' gibi TEDBİR uyarısı varsa O HİSSEYİ ALMA.")
        print("  2) Yarın 09:40-09:55: her hisse için ALIŞ FİYATININ %0,5 ÜSTÜNE limit satış gir.")
        print("     (Daha yüksek açılırsa açılış fiyatından satılır; değilse fiyat hedefe gelince satılır.)")
        print("  3) Yarın 13:00: satılmayan kaldıysa emri iptal et, PİYASA emriyle sat.")
    print("=" * 58)
    print("\nTEMEL KRİTER RAPORU")
    print(temel_rapor)

    # kâğıt üzerinde takip kaydı (kapi: o günün 1. kademe sinyali; SAT günleri toplam sonuca katılmaz)
    sec2 = sec.assign(tarih=date.today().isoformat(), kapi=kapi["durum"], hedef=AYAR["satis_hedef"],
                      n=AYAR["hisse_sayisi"])[["tarih", "hisse", "fiyat", "lot", "degisim", "kapi", "hedef", "n"]]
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


def _satis(al, acilis, ert, hs, hp):
    """Ertesi gün satış kuralı: açılış >= hedef ise açılıştan; değilse 10-13 arası hedefe gelirse oradan; gelmezse 13:00 fiyatı."""
    hedef = al * (1 + hp / 100)
    if acilis >= hedef:
        return acilis, "açılış"
    if hs is None:
        return None, None
    x = hs[(hs.tarih == ert) & (hs.saat >= 10) & (hs.saat <= 12)].sort_values("saat")
    for _, b in x.iterrows():
        if b.High >= hedef * 1.001:
            return max(float(b.Open), hedef), f"hedefe geldi ({int(b.saat)}:00 civarı)"
    if len(x):
        return float(x.Close.iloc[-1]), "13:00 (hedef gelmedi)"
    return None, None


def _gercekci_alis(tarih, hisse, ek_dk=5):
    """Liste mailinin gittiği andan ek_dk sonraki fiyat (veri_arsiv/1dk). Bulunamazsa NaN."""
    try:
        isaret = os.path.join(KLASOR, f"gonderildi_{tarih.replace('-', '')}.txt")
        if not os.path.exists(isaret):
            return np.nan
        with open(isaret, encoding="utf-8") as f:
            zaman = pd.Timestamp(f.read().strip()[:19]) + pd.Timedelta(minutes=ek_dk)
        yol = os.path.join("veri_arsiv", "1dk", f"{tarih}.csv.gz")
        if not os.path.exists(yol):
            return np.nan
        m = pd.read_csv(yol)
        m = m[m.hisse == hisse]
        m = m[m.Date.str[11:16] <= zaman.strftime("%H:%M")]
        return float(m.Close.iloc[-1]) if len(m) else np.nan
    except Exception:
        return np.nan


def sonuc():
    """Kayıtlı listelerin sonucu. Alış: kapanış fiyatı.
    Satış kuralı: açılış >= maliyet+hedef (%0,5; eski kayıtlarda %0,2) ise açılıştan; değilse 13:00'e kadar hedefe gelirse oradan;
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
        hp = float(r.hedef) if "hedef" in K.columns and pd.notna(r.hedef) else 0.2
        n_gun = int(r.n) if "n" in K.columns and pd.notna(r.n) else 10
        sat, nasil = _satis(al, acilis, ert, hs, hp)
        if sat is None:
            continue                                  # saatlik veri yok / gün bitmedi
        k = AYAR["kayma"]
        net = (sat * (1 - k / 100) / (al * (1 + k / 100)) - 1) * 100
        net_acilis = (acilis * (1 - k / 100) / (al * (1 + k / 100)) - 1) * 100
        kp = r.kapi if "kapi" in K.columns and isinstance(r.kapi, str) else "AL"   # eski kayıtlar: kapı yoktu
        # KARŞILAŞTIRMA: kapanış seansı yerine mailden 5 dk sonra (~17:20) alınsaydı (1 dk arşivinden)
        al_g = _gercekci_alis(r.tarih, r.hisse)
        net_g = np.nan
        if al_g == al_g:
            sat_g, _ = _satis(al_g, acilis, ert, hs, hp)
            if sat_g is not None:
                net_g = (sat_g * (1 - k / 100) / (al_g * (1 + k / 100)) - 1) * 100
        satir.append(dict(tarih=r.tarih, hisse=r.hisse, al=al, sat=sat, nasil=nasil, net=net, net_acilis=net_acilis, kapi=kp, n=n_gun,
                          al_gercek=al_g, net_gercek=net_g))
    S = pd.DataFrame(satir)
    if S.empty:
        print("Sonuçlanmış işlem yok (ilk liste ertesi gün 13:00'ten sonra sonuçlanır).")
        return
    print("=" * 62)
    print(" KÂĞIT ÜZERİNDE SONUÇLAR (komisyon 0, kayma dahil)")
    print("=" * 62)
    son_gunler = sorted(S.tarih.unique())[-3:]
    for t, grp in S[S.tarih.isin(son_gunler)].groupby("tarih"):
        etiket = "" if grp.kapi.iloc[0] == "AL" else "   [1. kademe SAT — alınmadı, sadece bilgi]"
        print(f" {t}: ortalama {grp.net.mean():+.2f}%   ({len(grp)} hisse, {int((grp.net < 0).sum())} zararlı){etiket}")
        for _, x in grp.iterrows():
            g = f"   | 17:20'de alınsaydı {x.al_gercek:.2f} -> {x.net_gercek:+.2f}%" if x.net_gercek == x.net_gercek else ""
            print(f"     {x.hisse:<7} al {x.al:>9.2f}  sat {x.sat:>9.2f}  {x.net:+6.2f}%   {x.nasil}{g}")
    A = S[S.kapi == "AL"]
    B = S[S.kapi != "AL"]
    print("-" * 62)
    print(" (Detay: son 3 gün. Tüm geçmiş: veri_gece/kagit_sonuclar.csv)")
    if len(A):
        G = A.groupby("tarih").net.mean()
        print(f" GERÇEKTEN ALINAN GECELER (1. kademe AL): {len(G)}   artı: {(G > 0).sum()}   eksi: {(G <= 0).sum()}")
        print(f" İşlem başına ortalama: {A.net.mean():+.3f}%   zararlı işlem oranı: %{(A.net < 0).mean() * 100:.0f}")
        print(f" (Karşılaştırma - sadece açılışta satsaydık: {A.net_acilis.mean():+.3f}%, zararlı %{(A.net_acilis < 0).mean() * 100:.0f})")
        toplam = (A.groupby("tarih").net.sum() / A.groupby("tarih").n.first()).sum()
        print(f" Portföye göre toplam: {toplam:+.2f}%  ≈ {AYAR['portfoy'] * toplam / 100:+,.0f} TL")
        Ag = A.dropna(subset=["net_gercek"])
        if len(Ag):
            print(f" 17:20'de alınsaydı ({len(Ag)} işlem): işlem başı {Ag.net_gercek.mean():+.3f}%"
                  f"  (aynı işlemlerde robot: {Ag.net.mean():+.3f}%)")
    else:
        print(" Henüz 1. kademe AL gününde alınmış gece yok.")
    if len(B):
        GB = B.groupby("tarih").net.mean()
        tb = (B.groupby("tarih").net.sum() / B.groupby("tarih").n.first()).sum()
        print(f" SAT günleri ({len(GB)} gece) alınsaydı: işlem başı {B.net.mean():+.3f}%, portföye toplam {tb:+.2f}%"
              f"  → kapı {'işe yaradı' if tb < 0 else 'bu sefer kazanç kaçırttı'}")
        Bg = B.dropna(subset=["net_gercek"])
        if len(Bg):
            print(f"   17:20'de alınsaydı ({len(Bg)} işlem): işlem başı {Bg.net_gercek.mean():+.3f}%  (robot: {Bg.net.mean():+.3f}%)")
    print(" Beklenti (geçmiş test, yeni sistem): işlem başına +%0,35 civarı, işlemlerin ~%83'ü kârlı")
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
    if SON_KAPI["durum"] == "SAT" and not konu.startswith("HATA"):
        konu = "1. KADEME SAT - ALIM YOK - " + konu
    metin = tampon.getvalue()
    print(metin)
    eposta_gonder(konu, metin)


if __name__ == "__main__":
    mod = sys.argv[1] if len(sys.argv) > 1 else "liste"
    # "VERİ", "Veri", "LİSTE" gibi yazımları da kabul et (Türkçe büyük İ dahil)
    mod = mod.casefold().replace("i\u0307", "i").strip()
    bugun = date.today().strftime("%d.%m.%Y")
    if mod == "sonuc" or mod == "sonuç":
        # Aynı gün ikinci kez mail atmasın: Robot Saati 13:30'da çalıştırdıysa GitHub'ın yedek
        # zamanlayıcısı (geç kalarak) tekrar çalıştığında sonuç maili gönderilmez. Elle çalıştırma her zaman gönderir.
        isaret = os.path.join(KLASOR, f"sonuc_gonderildi_{date.today():%Y%m%d}.txt")
        if os.path.exists(isaret) and os.environ.get("GITHUB_EVENT_NAME") == "schedule":
            print("Bugünün sonuç maili daha önce gönderildi (yedek zamanlayıcı), tekrar gönderilmiyor.")
        else:
            calistir_ve_gonder(sonuc, f"Gece robotu - sonuçlar {bugun}")
            os.makedirs(KLASOR, exist_ok=True)
            with open(isaret, "w") as f:
                f.write(datetime.now().isoformat())
    elif mod == "veri":
        import veri_biriktir
        veri_biriktir.main()
    elif mod == "dolar":
        import veri_biriktir
        veri_biriktir.dolar_kaydet()
    elif mod != "liste":
        print(f"Bilinmeyen mod: {sys.argv[1]!r}. Geçerli modlar: liste / sonuc / veri / dolar")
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
