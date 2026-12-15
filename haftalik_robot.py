"""HAFTALIK ROBOT — seans içi al, en fazla 10 seans tut (15 dk gecikmeli veri).

1. KADEME (borsa): BIST100 1 SAATLİK grafikte Supertrend(10,3).
   AL ise yeni alım serbest, SAT ise yeni alım yok (eldeki hisseler kendi kuralıyla satılır).
2. KADEME: Yıldız veya Ana pazar + halka açıklık %80'in altında + özkaynak eksi değil + spor hissesi değil.
3. KADEME (hisse):
   Sabah takip listesi = en likit 150 + 2. kademeden geçen + 1 yıllık zirveye %10'dan yakın
   + son 5 günde yükselmiş. Sıra: son 1 ay (20 gün) getirisi.
   AL: saatlik mum kapanışı DÜNKÜ ZİRVENİN üstündeyse (tavana yakın değilse).
   SAT: +%3 limit (alımdan hemen sonra girilir) | 17:00 mum kapanışı dünkü dibin altındaysa
        | en geç 10. seans 17:00.
   DENEME MODU: hisse sayısı sınırı YOK — sinyal veren her hisse alınmış sayılır (sinyal kalitesini ölçmek için).

Çalışma: hafta içi 10:20 sabah listesi, 11:20 ... 17:20 her saat (sadece AL/SAT varsa e-posta), 18:00 gün sonu özeti.
Robot her çalışmada en son TAMAMLANMIŞ saatlik muma bakar (15 dk gecikme dahil).
Kayıtlar: veri_haftalik/
"""
import os
import sys
import time
from datetime import datetime, date, timedelta

import numpy as np
import pandas as pd

AYAR = {
    "islem_tutari": 6000,    # TL — her alım için varsayılan tutar (lot hesabı ve TL sonucu için)
    "hisse_sayisi": None,    # None = sınırsız (deneme modu)
    "likit_sayi": 150,
    "zirve_yakin": -10.0,    # 1 yıllık zirveye uzaklık en fazla %10
    "hedef": 3.0,            # +%3 limit satış
    "max_seans": 10,
    "tavan_sinir": 9.5,      # dünkü kapanışa göre bundan fazla yükselmişse alınmaz
    "alim_ust": 1.0,         # AL mailindeki fiyattan en fazla %1 yukarıya limit alış
    "kayma": 0.05,           # kâğıt takipte alış ve satışta varsayılan kayma %
    "gecikme_dk": 15,        # veri gecikmesi
    "st_n": 10, "st_k": 3.0, # 1. kademe Supertrend
}

KLASOR = "veri_haftalik"
ACIK = os.path.join(KLASOR, "acik_pozisyonlar.csv")
ISLEM = os.path.join(KLASOR, "islemler.csv")
LOG = os.path.join(KLASOR, "calisma_kaydi.csv")
SEANS_SAAT = range(10, 18)   # 10:00 ... 17:00 mumları (saatlik mumun BAŞLANGIÇ saati)


# ----------------------------------------------------------------- yardımcılar
def bp_al():
    import borsapy as bp
    return bp


def _tarih_saat(d):
    s = pd.Series(d.index.astype(str), index=d.index)
    d = d.copy()
    d["tarih"] = s.str[:10].values
    d["saat"] = s.str[11:13].astype(int).values
    return d


def son_tamam_mum(simdi):
    """15 dk gecikmeyle en son TAMAMLANMIŞ saatlik mumun başlangıç saati (bugün). Yoksa None."""
    t = simdi - timedelta(minutes=AYAR["gecikme_dk"]) - timedelta(hours=1)
    return t.hour if t.date() == simdi.date() else None


def saatlik(bp, s, endeks=False, period="5d"):
    try:
        o = bp.Index(s) if endeks else bp.Ticker(s)
        d = o.history(period=period, interval="1h")
        if d is None or d.empty:
            return None
        return _tarih_saat(d)
    except Exception:
        return None


def gunluk(bp, s, period="2y"):
    try:
        d = bp.Ticker(s).history(period=period, interval="1d")
        if d is None or d.empty:
            return None
        d.index = pd.to_datetime(pd.Series(d.index).astype(str).str[:10]).values
        return d[~d.index.duplicated(keep="last")].sort_index()
    except Exception:
        return None


def supertrend(h, l, c, n=10, k=3.0):
    """1 = AL, 0 = SAT (test edilen hesaplamanın aynısı)."""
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
    return pd.DataFrame({"sinyal": T, "cizgi": np.where(T == 1, FU, FD), "kapanis": C}, index=c.index)


# ----------------------------------------------------------------- 1. kademe
def kapi(bp, simdi):
    """BIST100 1 saatlik Supertrend(10,3), en son tamamlanmış muma göre. Hesaplanamazsa SAT."""
    try:
        d = saatlik(bp, "XU100", endeks=True, period="3mo")
        if d is None or len(d) < 50:
            return dict(durum="SAT", hata="BIST100 saatlik verisi alınamadı")
        bugun = simdi.strftime("%Y-%m-%d")
        sm = son_tamam_mum(simdi)
        tamam = (d.tarih < bugun) | ((d.tarih == bugun) & (d.saat <= (sm if sm is not None else -1)))
        d = d[tamam]
        st = supertrend(d.High.astype(float), d.Low.astype(float), d.Close.astype(float), AYAR["st_n"], AYAR["st_k"])
        son = st.iloc[-1]
        return dict(durum="AL" if son.sinyal == 1 else "SAT", mum=f"{d.tarih.iloc[-1]} {d.saat.iloc[-1]:02d}:00",
                    kapanis=float(son.kapanis), cizgi=float(son.cizgi))
    except Exception as e:
        return dict(durum="SAT", hata=str(e)[:200])


def kapi_yazi(K):
    if "hata" in K:
        return f"1. KADEME (BIST100 1s Supertrend): HESAPLANAMADI -> SAT sayıldı, yeni alım yok ({K['hata']})"
    isim = "AL ✅ yeni alım serbest" if K["durum"] == "AL" else "SAT ⛔ yeni alım yok"
    return (f"1. KADEME (BIST100 1 saatlik Supertrend 10,3): {isim}\n"
            f"   son mum {K['mum']}  BIST100 {K['kapanis']:,.0f}  çizgi {K['cizgi']:,.0f}")


# ----------------------------------------------------------------- 2. kademe
SPOR = {"BJKAS", "FENER", "GSRAY", "TSPOR"}


def temel_gecenler():
    """HAFTALIK ROBOT 2. KADEME (kullanıcı kararı 15.12.2026): sadece
       - pazar: Yıldız veya Ana pazar
       - halka açıklık %80'in altında (bilinmiyorsa geçer, uyarı yazılır)
       - özkaynak eksi değil
       - spor hissesi değil (BJKAS, FENER, GSRAY, TSPOR)
    Veri kaynağı: gece robotunun her akşam güncellediği veri_gece/temel.csv."""
    import temel_robot as tr
    T, uyari = tr.oku()
    if T is None:
        return None, uyari
    pz = T.get("pazar_durum", pd.Series("belirsiz", index=T.index)).fillna("belirsiz").astype(str)
    halka = pd.to_numeric(T.get("halka"), errors="coerce")
    ozk = pd.to_numeric(T.get("ozk"), errors="coerce")
    gec = pz.isin(["YILDIZ", "ANA"]) & ~(halka >= 80) & ~(ozk < 0) & ~T.hisse.isin(SPOR)
    bilinmeyen = T[gec & halka.isna()].hisse.tolist()
    if bilinmeyen:
        uyari = (uyari + "\n" if uyari else "") + "Halka açıklığı bilinmeyen (geçti sayıldı): " + ", ".join(bilinmeyen[:15])
    return set(T[gec].hisse), uyari


# ----------------------------------------------------------------- 3. kademe: sabah takip listesi
def likit_liste(bp):
    yol = os.path.join("veri_gece", "likit_liste.csv")
    if os.path.exists(yol) and (datetime.now().date() - date.fromtimestamp(os.path.getmtime(yol))).days <= 4:
        s = pd.read_csv(yol).hisse.tolist()
        if len(s) >= 100:
            return s[:AYAR["likit_sayi"]]
    import gece_robotu as G
    semboller = G.liste_al(bp)
    G.gecmis_guncelle(bp, semboller)
    return G.likidite(semboller, AYAR["likit_sayi"]).hisse.tolist()


def gunluk_ozellik(d, bugun):
    """Dünkü kapanışa kadar olan günlük veriden özellikler."""
    d = d[d.index < pd.Timestamp(bugun)]
    if len(d) < 130:
        return None
    c, h, l = d.Close.astype(float), d.High.astype(float), d.Low.astype(float)
    return dict(dun_tarih=d.index[-1].strftime("%Y-%m-%d"), dun_kapanis=float(c.iloc[-1]), dun_zirve=float(h.iloc[-1]),
                dun_dip=float(l.iloc[-1]),
                ret5=float((c.iloc[-1] / c.iloc[-6] - 1) * 100), ret20=float((c.iloc[-1] / c.iloc[-21] - 1) * 100),
                zirve250=float((c.iloc[-1] / h.rolling(250, min_periods=120).max().iloc[-1] - 1) * 100))


def takip_listesi(bp, yenile=False):
    """Günde bir kez hesaplanır, dosyaya yazılır."""
    os.makedirs(KLASOR, exist_ok=True)
    yol = os.path.join(KLASOR, f"takip_{datetime.now().date():%Y%m%d}.csv")
    if os.path.exists(yol) and not yenile:
        return pd.read_csv(yol), ""
    notlar = []
    likit = likit_liste(bp)
    gecen, uyari = temel_gecenler()
    if uyari:
        notlar.append(uyari)
    if gecen is None:
        return None, "Temel veri yok -> takip listesi üretilemedi, ALIM YAPMA."
    aday = [s for s in likit if s in gecen]
    satir = []
    for s in aday:
        d = gunluk(bp, s)
        if d is None:
            continue
        o = gunluk_ozellik(d, datetime.now().date())
        if o:
            satir.append(dict(hisse=s, **o))
        time.sleep(0.15)
    L = pd.DataFrame(satir)
    if L.empty:
        return None, "Günlük veri alınamadı."
    L["takipte"] = (L.ret5 > 0) & (L.zirve250 > AYAR["zirve_yakin"])
    L = L.sort_values(["takipte", "ret20"], ascending=[False, False])
    L.to_csv(yol, index=False)
    notlar.append(f"Likit {len(likit)} hisse -> 2. kademeden geçen {len(aday)} -> takip listesinde {int(L.takipte.sum())}")
    return L, "\n".join(notlar)


# ----------------------------------------------------------------- kayıtlar
def oku_acik():
    if os.path.exists(ACIK):
        return pd.read_csv(ACIK)
    return pd.DataFrame(columns=["hisse", "alis_tarih", "alis_saat", "al", "lot", "son_bakilan"])


def islem_yaz(satir):
    df = pd.DataFrame([satir])
    if os.path.exists(ISLEM):
        df = pd.concat([pd.read_csv(ISLEM), df])
    df.to_csv(ISLEM, index=False)


def log_yaz(satir):
    df = pd.DataFrame([satir])
    if os.path.exists(LOG):
        df = pd.concat([pd.read_csv(LOG), df])
    df.to_csv(LOG, index=False)


# ----------------------------------------------------------------- satış takibi
def satis_kontrol(bp, A, simdi, olaylar):
    """Açık pozisyonları, son kontrolden bu yana tamamlanan mumlarla kontrol eder."""
    bugun = simdi.strftime("%Y-%m-%d")
    sm = son_tamam_mum(simdi)
    kalan = []
    for _, p in A.iterrows():
        hs = saatlik(bp, p.hisse, period="1mo")
        gd = gunluk(bp, p.hisse, period="3mo")
        if hs is None or gd is None:
            kalan.append(p.to_dict())
            olaylar.append(("UYARI", f"{p.hisse}: veri alınamadı, bu saat kontrol edilemedi"))
            continue
        hs = hs[(hs.saat >= 10) & (hs.saat <= 17)]
        hs = hs[(hs.tarih < bugun) | ((hs.tarih == bugun) & (hs.saat <= (sm if sm is not None else -1)))]
        anahtar = hs.tarih + " " + hs.saat.map(lambda x: f"{x:02d}")
        hs = hs[anahtar > str(p.son_bakilan)]
        gunler = sorted(set(gd.index.strftime("%Y-%m-%d")) | set(hs.tarih))
        al, hedef = float(p.al), float(p.al) * (1 + AYAR["hedef"] / 100)
        satildi = None
        son = str(p.son_bakilan)
        for _, b in hs.sort_values(["tarih", "saat"]).iterrows():
            son = f"{b.tarih} {b.saat:02d}"
            seans_no = len([g for g in gunler if p.alis_tarih <= g <= b.tarih])
            onceki = gd[gd.index < pd.Timestamp(b.tarih)]
            dun_dip = float(onceki.Low.iloc[-1]) if len(onceki) else np.nan
            if float(b.High) >= hedef:
                fiyat = hedef
                if b.saat == 10 and b.tarih > p.alis_tarih:
                    gun_acilis = gd.Open.get(pd.Timestamp(b.tarih), np.nan)
                    if gun_acilis == gun_acilis and gun_acilis > hedef:
                        fiyat = float(gun_acilis)
                satildi = (fiyat, f"+%{AYAR['hedef']:.0f} hedef doldu ({b.tarih} {b.saat}:00 mumu)", "HEDEF")
            elif b.saat == 16 and seans_no >= AYAR["max_seans"]:
                satildi = (float(b.Close), f"{AYAR['max_seans']}. seans doldu", "SAT")
            elif b.saat == 16 and float(b.Close) < dun_dip:
                satildi = (float(b.Close), f"17:00'de dünkü dibin ({dun_dip:.2f}) altında", "SAT")
            if satildi:
                break
        if satildi:
            fiyat, neden, tur = satildi
            k = AYAR["kayma"]
            net = (fiyat * (1 - k / 100) / (al * (1 + k / 100)) - 1) * 100
            islem_yaz(dict(hisse=p.hisse, alis_tarih=p.alis_tarih, alis_saat=p.alis_saat, al=al, lot=p.lot,
                           satis_zaman=son, sat=round(fiyat, 4), net=round(net, 3), neden=neden))
            olaylar.append((tur, f"{p.hisse}: {neden} | alış {al:.2f} -> satış ~{fiyat:.2f} ({net:+.2f}%)"
                            + ("" if tur == "HEDEF" else f"  => ŞİMDİ SAT ({p.lot} lot, piyasa/limit ~{fiyat:.2f})")))
        else:
            q = p.to_dict()
            q["son_bakilan"] = son
            kalan.append(q)
        time.sleep(0.15)
    return pd.DataFrame(kalan, columns=A.columns)


# ----------------------------------------------------------------- alım taraması
def alim_tarama(bp, L, A, K, simdi, olaylar, bilgi):
    sm = son_tamam_mum(simdi)
    if sm is None or sm < 10 or sm > 16:
        bilgi.append("Alım taraması: bu saatte yapılmaz (10:00-17:00 mumları).")
        return A
    if K["durum"] != "AL":
        bilgi.append("Alım taraması: 1. kademe SAT -> yeni alım yok.")
        return A
    bos = 10 ** 6 if not AYAR["hisse_sayisi"] else AYAR["hisse_sayisi"] - len(A)
    if bos <= 0:
        bilgi.append("Alım taraması: pozisyonlar dolu.")
        return A
    bugun = simdi.strftime("%Y-%m-%d")
    bugun_satilan = set()
    if os.path.exists(ISLEM):
        I = pd.read_csv(ISLEM)
        bugun_satilan = set(I[I.satis_zaman.astype(str).str[:10] == bugun].hisse)
    T = L[L.takipte]
    sinyal = []
    for _, r in T.iterrows():
        if r.hisse in set(A.hisse) or r.hisse in bugun_satilan:
            continue
        hs = saatlik(bp, r.hisse, period="5d")
        time.sleep(0.1)
        if hs is None:
            continue
        b = hs[(hs.tarih == bugun) & (hs.saat == sm)]
        if b.empty:
            continue
        c = float(b.Close.iloc[-1])
        if c > r.dun_zirve and c < r.dun_kapanis * (1 + AYAR["tavan_sinir"] / 100):
            sinyal.append(dict(hisse=r.hisse, fiyat=c, ret20=r.ret20, dun_zirve=r.dun_zirve, dun_kapanis=r.dun_kapanis))
    bilgi.append(f"Alım taraması ({sm}:00 mumu): takipteki {len(T)} hisseden AL sinyali veren {len(sinyal)}"
                 + (": " + ", ".join(x["hisse"] for x in sinyal) if sinyal else ""))
    sinyal = sorted(sinyal, key=lambda x: -x["ret20"])[:bos]
    tutar = AYAR["islem_tutari"]
    yeni = []
    for x in sinyal:
        lot = max(int(tutar // (x["fiyat"] * (1 + AYAR["alim_ust"] / 100))), 1)
        ust = min(x["fiyat"] * (1 + AYAR["alim_ust"] / 100), x["dun_kapanis"] * (1 + AYAR["tavan_sinir"] / 100))
        yeni.append(dict(hisse=x["hisse"], alis_tarih=bugun, alis_saat=f"{sm:02d}:00 mumu", al=round(x["fiyat"], 4), lot=lot,
                         son_bakilan=f"{bugun} {sm:02d}"))
        olaylar.append(("AL", f"{x['hisse']}: {lot} lot | sinyal fiyatı {x['fiyat']:.2f} (dünkü zirve {x['dun_zirve']:.2f})\n"
                              f"        ALIŞ ARALIĞI: {x['dun_zirve']:.2f} - {ust:.2f}  -> limit alış en fazla {ust:.2f}\n"
                              f"        ALDIKTAN HEMEN SONRA: alış fiyatının +%{AYAR['hedef']:.0f} üstüne limit SATIŞ gir "
                              f"(~{x['fiyat'] * (1 + AYAR['hedef'] / 100):.2f})"))
    if yeni:
        A = pd.concat([A, pd.DataFrame(yeni)], ignore_index=True)
    return A


# ----------------------------------------------------------------- özet
def ozet_yazi(A, simdi):
    s = []
    if len(A):
        s.append(f"AÇIK POZİSYONLAR ({len(A)}):")
        for _, p in A.iterrows():
            s.append(f"   {p.hisse:<7} alış {p.alis_tarih} {p.alis_saat}  {float(p.al):.2f}  {int(p.lot)} lot"
                     f"  | hedef {float(p.al) * (1 + AYAR['hedef'] / 100):.2f}")
    else:
        s.append("AÇIK POZİSYON YOK.")
    if os.path.exists(ISLEM):
        I = pd.read_csv(ISLEM)
        if len(I):
            tl = (I.net / 100 * AYAR["islem_tutari"]).sum()
            s.append(f"KAPANAN İŞLEMLER: {len(I)} | kârlı %{(I.net > 0).mean() * 100:.0f} | işlem başı ort {I.net.mean():+.2f}%"
                     f" | medyan {I.net.median():+.2f}% | toplam ~{tl:+,.0f} TL (her işlem {AYAR['islem_tutari']:,} TL sayıldı)")
            I["hafta"] = pd.to_datetime(I.satis_zaman.astype(str).str[:10]).dt.strftime("%G-H%V")
            H = I.groupby("hafta").net.agg(["count", "mean"]).tail(4)
            for h, r in H.iterrows():
                s.append(f"   {h}: {int(r['count'])} işlem, işlem başı {r['mean']:+.2f}%")
            for _, x in I.tail(8).iterrows():
                s.append(f"   {x.hisse:<7} {x.alis_tarih} -> {str(x.satis_zaman)[:10]}  {x.net:+.2f}%  {x.neden}")
    s.append("Beklenti (son 3 yıl testi, sınırsız, +%3 hedef, gecikmeli): ayda ~65 işlem, ~%67'si kârlı, işlem başı ort. ~+%0,47.")
    return "\n".join(s)


# ----------------------------------------------------------------- ana akış
def calis(mod="saat"):
    bp = bp_al()
    os.makedirs(KLASOR, exist_ok=True)
    simdi = datetime.now()
    if simdi.weekday() >= 5:
        print("Hafta sonu, borsa kapalı.")
        return None, []
    sm = son_tamam_mum(simdi)
    olaylar, bilgi = [], []
    K = kapi(bp, simdi)
    L, notlar = takip_listesi(bp)
    if L is None:
        print(notlar)
        return "HATA", [("UYARI", notlar)]
    bugun = simdi.strftime("%Y-%m-%d")
    A = oku_acik()
    if len(A):
        A = satis_kontrol(bp, A, simdi, olaylar)
    if mod == "saat":
        A = alim_tarama(bp, L, A, K, simdi, olaylar, bilgi)
    A.to_csv(ACIK, index=False)

    print(f"HAFTALIK ROBOT  {simdi:%d.%m.%Y %H:%M}   (veri 15 dk gecikmeli; son tamamlanan mum: "
          f"{'yok' if sm is None or sm < 10 else f'{sm:02d}:00-{sm + 1:02d}:00'})")
    print("=" * 66)
    print(kapi_yazi(K))
    print("=" * 66)
    for tur in ("AL", "SAT", "HEDEF", "UYARI"):
        x = [m for t, m in olaylar if t == tur]
        if x:
            baslik = {"AL": "🟢 AL", "SAT": "🔴 SAT (şimdi sat)", "HEDEF": "✅ HEDEF DOLDU (limit emrin gerçekleşmiş olmalı)",
                      "UYARI": "⚠ UYARI"}[tur]
            print(baslik)
            for m in x:
                print("   " + m)
            print("-" * 66)
    for b in bilgi:
        print(b)
    print(ozet_yazi(A, simdi))
    if mod in ("sabah", "gunsonu"):
        T = L[L.takipte]
        print("-" * 66)
        print(f"BUGÜNÜN TAKİP LİSTESİ ({len(T)} hisse; fiyat DÜNKÜ ZİRVEYİ saat kapanışında geçerse AL gelir):")
        for _, r in T.head(30).iterrows():
            print(f"   {r.hisse:<7} dünkü zirve {r.dun_zirve:>9.2f} | 1 ay %{r.ret20:+6.1f} | zirveye %{r.zirve250:+5.1f}")
        print(notlar)
    print("=" * 66)
    print("KURALLAR: AL gelince limitle al, hemen +%3 limit satış gir. SAT gelince sat. 1. kademe SAT iken yeni alım yok.")
    log_yaz(dict(zaman=simdi.strftime("%Y-%m-%d %H:%M"), mod=mod, mum=sm, kapi=K["durum"], bist=K.get("kapanis"),
                 cizgi=K.get("cizgi"), takip=int(L.takipte.sum()), acik=";".join(A.hisse) if len(A) else "",
                 olay=" | ".join(f"{t}:{m.split(':')[0]}" for t, m in olaylar)))
    return K["durum"], olaylar


def calistir_ve_gonder(mod):
    import io, contextlib, traceback
    import gece_robotu as G
    tampon = io.StringIO()
    olaylar, durum = [], None
    try:
        with contextlib.redirect_stdout(tampon):
            durum, olaylar = calis(mod)
    except Exception:
        tampon.write("\nHATA:\n" + traceback.format_exc())
        durum = "HATA"
    metin = tampon.getvalue()
    print(metin)
    simdi = datetime.now()
    turler = [t for t, _ in olaylar]
    al = [m.split(":")[0] for t, m in olaylar if t == "AL"]
    sat = [m.split(":")[0] for t, m in olaylar if t in ("SAT", "HEDEF")]
    if durum is None:
        return
    if durum == "HATA":
        konu = f"HAFTALIK - HATA {simdi:%d.%m %H:%M}"
    elif al or sat:
        konu = "HAFTALIK - " + " | ".join(x for x in [("AL: " + ", ".join(al)) if al else "",
                                                     ("SAT: " + ", ".join(sat)) if sat else ""] if x) + f" ({simdi:%H:%M})"
    elif mod == "sabah":
        konu = f"Haftalık robot - sabah listesi {simdi:%d.%m} (1. kademe {durum})"
    elif mod == "gunsonu":
        konu = f"Haftalık robot - gün sonu {simdi:%d.%m} (1. kademe {durum})"
    elif "UYARI" in turler:
        konu = f"HAFTALIK - UYARI {simdi:%d.%m %H:%M}"
    else:
        print("(Yeni AL/SAT yok, e-posta gönderilmedi.)")
        return
    G.eposta_gonder(konu, metin)


if __name__ == "__main__":
    mod = sys.argv[1] if len(sys.argv) > 1 else "saat"
    calistir_ve_gonder("sabah" if mod.startswith("sabah") else ("gunsonu" if mod.startswith("gunsonu") else "saat"))
