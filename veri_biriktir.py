"""1, 5, 15 dakikalık ve 1 saatlik veri biriktirici (GitHub sürümü).
Likit hisseler (gece robotunun havuzu) + XU100 + XU030 için son birkaç günün mumlarını indirir,
her gün için tek bir sıkıştırılmış dosya yazar:  veri_arsiv/1dk/2026-12-11.csv.gz
Var olan gün dosyalarına dokunmaz; eksik günleri (kaynak verdiği sürece) tamamlar.
"""
import os
import time
from datetime import datetime

import pandas as pd

ARSIV = "veri_arsiv"
ARALIKLAR = {
    "1dk": ("1m", ["7d", "5d", "1d"]),
    "5dk": ("5m", ["3mo", "2mo", "1mo", "5d"]),
    "15dk": ("15m", ["1y", "6mo", "3mo", "1mo"]),
    "1saat": ("1h", ["2y", "1y", "6mo"]),
}


def semboller():
    yol = os.path.join("veri_gece", "likit_liste.csv")
    s = pd.read_csv(yol).hisse.tolist() if os.path.exists(yol) else []
    if not s:
        import borsapy as bp
        s = list(bp.Index("XU100").component_symbols)
    return ["XU100", "XU030"] + s


def temel_yenile(n=200):
    """En likit n hisse için temel kriter verisini (bilanço, F/K, PD/DD, pazar...) yeniler."""
    try:
        import borsapy as bp
        import gece_robotu
        import temel_robot
        hepsi = list(bp.Index("XUTUM").component_symbols)
        gece_robotu.gecmis_guncelle(bp, hepsi)
        L = gece_robotu.likidite(hepsi, n)
        T = temel_robot.guncelle(L.hisse.tolist(), dict(zip(L.hisse, L.kapanis)))
        print(temel_robot.rapor(T))
        # Günlük kopya: 2. kademe analizleri için temel verinin geçmişi (gün başına ~60 KB)
        arsiv = os.path.join("veri_gece", "temel_arsiv")
        os.makedirs(arsiv, exist_ok=True)
        T.to_csv(os.path.join(arsiv, f"temel_{datetime.now():%Y%m%d}.csv.gz"), index=False, compression="gzip")
    except Exception as e:
        import traceback
        print("Temel veri güncellenemedi:", e)
        traceback.print_exc()


def temel_tum():
    """BIST'teki TÜM hisseler için 2. kademe (temel kriter) değerlendirmesi.
    Çıktı: veri_gece/temel_tum.csv (ham) ve veri_gece/temel_tum_tablo.csv (Excel'de açılır, Türkçe başlıklı)."""
    import borsapy as bp
    import gece_robotu
    import temel_robot
    hepsi = sorted(set(bp.Index("XUTUM").component_symbols))
    print(f"BIST Tüm: {len(hepsi)} hisse değerlendirilecek (yaklaşık {len(hepsi) * 4 // 60} dakika)...")
    gece_robotu.gecmis_guncelle(bp, hepsi)
    L = gece_robotu.likidite(hepsi, 100000)
    fiyat = dict(zip(L.hisse, L.kapanis))
    T = temel_robot.guncelle(hepsi, fiyat, dosya=os.path.join("veri_gece", "temel_tum.csv"))
    O = temel_robot.okunur_tablo(T)
    O.to_csv(os.path.join("veri_gece", "temel_tum_tablo.csv"), index=False, encoding="utf-8-sig", sep=";")
    print(f"\nGEÇEN: {int(T.gecti.sum())}   KALAN: {int((~T.gecti).sum())}")
    print("Tam liste: veri_gece/temel_tum_tablo.csv (Excel ile açılır)")
    print("\nGEÇEN HİSSELER:\n" + ", ".join(sorted(T[T.gecti].hisse)))
    from collections import Counter
    c = Counter()
    for x in T[~T.gecti].sebep.fillna(""):
        for k in [y.split(" ")[0] + (" " + y.split(" ")[1] if len(y.split(" ")) > 1 and y.split(" ")[1] in ("borç/FAVÖK", "borç/özkaynak", "borç/varlık", "açıklık", "yok", "bilanço") else "") for y in x.split("; ") if y]:
            c[k] += 1
    print("\nEN SIK KALMA NEDENLERİ: " + ", ".join(f"{k} ({v})" for k, v in c.most_common(12)))


def dolar_kaydet():
    """USD/TRY günlük kur geçmişini veri_gece/usdtry.csv dosyasına yazar (eskisiyle birleştirir).
    Ayrıca BIST100'ün dolar bazlı günlük değerini veri_gece/xu100_usd.csv dosyasına yazar."""
    import borsapy as bp
    os.makedirs("veri_gece", exist_ok=True)
    yol = os.path.join("veri_gece", "usdtry.csv")
    kur = None
    for p in ["max", "10y", "5y", "2y", "1y", "1mo"]:
        try:
            d = bp.FX("USD").history(period=p)
            if d is not None and not d.empty:
                kur = d.copy()
                break
        except Exception as e:
            print(f"USD/TRY ({p}) alınamadı: {e}")
    if kur is None:
        print("USD/TRY verisi alınamadı.")
        return
    kur.index = pd.Index(pd.Series(kur.index.astype(str)).str[:10].values, name="tarih")
    if os.path.exists(yol):
        eski = pd.read_csv(yol, index_col=0)
        kur = pd.concat([eski[~eski.index.isin(kur.index)], kur]).sort_index()
    kur.to_csv(yol, float_format="%.4f")
    print(f"USD/TRY: {len(kur)} gün kaydedildi ({kur.index.min()} - {kur.index.max()}) -> {yol}")
    try:
        x = bp.Index("XU100").history(period="max", interval="1d")
        x.index = pd.Index(pd.Series(x.index.astype(str)).str[:10].values, name="tarih")
        kc = kur["Close"] if "Close" in kur.columns else kur.iloc[:, -1]
        kc = kc[~kc.index.duplicated(keep="last")]
        u = x[["Open", "High", "Low", "Close"]].div(kc.reindex(x.index).ffill(), axis=0).dropna()
        u.to_csv(os.path.join("veri_gece", "xu100_usd.csv"), float_format="%.4f")
        print(f"BIST100 dolar bazlı: {len(u)} gün -> veri_gece/xu100_usd.csv")
    except Exception as e:
        print("BIST100 dolar bazlı hesaplanamadı:", e)


def main():
    import borsapy as bp
    try:
        dolar_kaydet()
    except Exception as e:
        print("Dolar kaydı hatası:", e)
    # NOT (19.12.2026): temel_yenile() uzun sürüp işi süre sınırında kestirebildiği için
    # önce fiyat arşivi yazılır, temel veri en sona alındı.
    liste = semboller()
    print(f"{len(liste)} sembol")
    for ad, (aralik, donemler) in ARALIKLAR.items():
        klasor = os.path.join(ARSIV, ad)
        os.makedirs(klasor, exist_ok=True)
        parcalar = []
        for s in liste:
            n = bp.Index(s) if s.startswith("XU") else bp.Ticker(s)
            for p in donemler:
                try:
                    d = n.history(period=p, interval=aralik)
                    if d is not None and not d.empty:
                        d = d.copy()
                        d["hisse"] = s
                        d.index = pd.Index(d.index.astype(str), name="Date")
                        parcalar.append(d)
                        break
                except Exception:
                    pass
            time.sleep(0.2)
        if not parcalar:
            print(f"{ad}: veri gelmedi")
            continue
        hepsi = pd.concat(parcalar)
        hepsi["gun"] = hepsi.index.str[:10]
        yazilan = []
        for gun, grp in hepsi.groupby("gun"):
            yol = os.path.join(klasor, f"{gun}.csv.gz")
            simdi = datetime.now()
            if os.path.exists(yol) or (gun == simdi.strftime("%Y-%m-%d") and simdi.hour * 60 + simdi.minute < 18 * 60 + 15):
                continue   # var olan güne dokunma; bugünü seans bitmeden yazma
            grp.drop(columns="gun").to_csv(yol, compression="gzip", float_format="%.4f")
            yazilan.append(gun)
        toplam = len([f for f in os.listdir(klasor) if f.endswith(".csv.gz")])
        print(f"{ad}: {len(yazilan)} yeni gün eklendi | arşivde toplam {toplam} gün")
    temel_yenile()


if __name__ == "__main__":
    main()
