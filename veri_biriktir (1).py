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
    except Exception as e:
        import traceback
        print("Temel veri güncellenemedi:", e)
        traceback.print_exc()


def main():
    import borsapy as bp
    temel_yenile()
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


if __name__ == "__main__":
    main()
