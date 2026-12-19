"""TEMEL KRİTERLER (kullanıcının kriterleri) + doğrulama.

Her akşam (veri işi, ~18:47) likit hisseler için:
  - İş Yatırım şirket kartı: F/K, PD/DD, FD/FAVÖK, halka açıklık   (KAYNAK 1)
  - Son bilançolar (İş Yatırım mali tablo) -> kendi hesabımız       (KAYNAK 2)
  - Pazar: BIST Yıldız endeksi üyeliği + KAP pazar bilgisi
Sonuç: veri_gece/temel.csv  (hisse başına: değerler, geçti/kaldı, sebep, uyarılar)

DOĞRULAMA:
  - İki kaynağın F/K ve PD/DD değeri %30'dan fazla farklıysa "TUTARSIZ" uyarısı; karar için
    iki kaynaktan BİRİ bile kriteri geçemiyorsa hisse alınmaz (temkinli taraf).
  - Son bilanço çok eskiyse (çeyrek sonundan 200 günden fazla) "ESKİ BİLANÇO" -> alınmaz.
  - Pazarı kesinleşmeyen hisse -> alınmaz (raporda listelenir).
  - temel.csv 3 günden eskiyse akşam listesi uyarı verir.
"""
import os
import time
from datetime import date, datetime

import numpy as np
import pandas as pd

KLASOR = "veri_gece"
TEMEL_DOSYA = os.path.join(KLASOR, "temel.csv")
SPOR = {"BJKAS", "FENER", "GSRAY", "TSPOR"}

KRITER = {
    "pazar": ("YILDIZ", "ANA"),
    "halka_max": 80,
    "fk_max": {"gyo": 15, "banka": 10, "sigorta": 10, "sanayi": 40},
    "pddd_max": {"gyo": 1.30, "banka": 1.50, "sigorta": 3.0, "sanayi": 4.0},
    "fdfavok_max": 15,                       # sadece sanayi
    "sanayi_netborc_favok_max": 3,
    "sanayi_netborc_ozk_max": 1,
    "gyo_netborc_varlik_max": 0.4,
    "banka_kredi_mevduat_max": 1.2,
    "sigorta_teknik_ozk_max": 5,
}
TUTARSIZLIK = 0.30
ESKI_GUN = 200   # yıl sonu bilançosu Mart ortasına kadar açıklanabiliyor


# ---------------------------------------------------------------- yardımcılar
def _kalem(df, desen, ilk=True, topla=False):
    """Kalem adına göre satır(lar) — aynı adlı satırlar olabileceği için konumla seçilir."""
    import re
    maske = [bool(re.search(desen, str(i))) for i in df.index]
    if not any(maske):
        return pd.Series(np.nan, index=df.columns)
    x = df[maske].apply(pd.to_numeric, errors="coerce")
    return x.sum(min_count=1) if topla else x.iloc[0 if ilk else -1]


def _son_ceyrekler(n=4):
    bugun = date.today()
    out, y, q = [], bugun.year, ((bugun.month - 1) // 3) * 3
    if q == 0:
        y, q = y - 1, 12
    while len(out) < n:
        out.append((y, q))
        q -= 3
        if q <= 0:
            y, q = y - 1, 12
    return out  # yeniden eskiye


def _tablo(isy, s, grup, donemler):
    """İş Yatırım her istekte en fazla 4 dönem veriyor."""
    df = isy._fetch_financial_table(symbol=s, table_name="BILANCO_PASIF", financial_group=grup, periods=donemler[:4])
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.loc[:, [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").abs().sum() > 0]]
    return df


def _gyo_mu(s):
    return s.endswith("GYO") or s.endswith("GY") or s == "RGYAS"


def _ttm(cum, son, y, q):
    if q == 4:
        return cum.get(son, np.nan)
    a, b = f"{y-1}Q4", f"{y-1}Q{q}"
    if a in cum.index and b in cum.index:
        return cum[son] + cum[a] - cum[b]
    return np.nan


# ---------------------------------------------------------------- tek hisse
def hisse_temel(isy, s, fiyat):
    """İki kaynaktan temel değerleri döndürür (sözlük)."""
    r = {"hisse": s, "guncelleme": date.today().isoformat()}
    # KAYNAK 1: İş Yatırım şirket kartı
    m = {}
    for bekle in (0, 3, 8):   # bağlantı/geç cevap hatasında 2 kez daha dene
        if bekle:
            time.sleep(bekle)
        try:
            m = isy.get_company_metrics(s) or {}
        except Exception:
            m = {}
        if m.get("free_float") is not None:
            break
    r.update(isy_fk=m.get("pe_ratio"), isy_pddd=m.get("pb_ratio"), isy_fdfavok=m.get("ev_ebitda"),
             halka=m.get("free_float"), isy_mcap=m.get("market_cap"))
    # KAYNAK 2: bilanço
    df, grup = pd.DataFrame(), None
    for g in ("XI_29", "UFRS"):
        try:
            df = _tablo(isy, s, g, _son_ceyrekler(4))
            if not df.empty:
                grup = g
                break
        except Exception:
            pass
        time.sleep(0.2)
    if df.empty:
        r.update(tip="veri_yok")
        return r
    df = df[sorted(df.columns)]
    son = df.columns[-1]
    y, q = int(son[:4]), int(son[-1])
    # TTM için geçen yılın aynı çeyreği ve yıl sonu
    if q != 4:
        try:
            ek = _tablo(isy, s, grup, [(y - 1, 12), (y - 1, q * 3), (y - 2, 12), (y - 2, q * 3)])
            df = pd.concat([df, ek[[c for c in ek.columns if c not in df.columns]]], axis=1)
        except Exception:
            pass
    isim = " ".join(map(str, df.index))
    if "I. MEVDUAT" in isim or "I. TOPLANAN FONLAR" in isim:
        tip = "banka"   # katılım bankaları "toplanan fonlar" kullanır
        ozk = _kalem(df, r"^XVI\. ÖZKAYNAKLAR|^ÖZKAYNAK$")
        nk = _kalem(df, r"^XXIII\. NET DÖNEM KARI")
        if nk.isna().all():
            nk = _kalem(df, r"NET DÖNEM KAR|Dönem Net Kar")
        serm = _kalem(df, r"^1[46]\.1 Ödenmiş Sermaye")
        fon = _kalem(df, r"^I\. (MEVDUAT|TOPLANAN FONLAR)")[son]
        kred = _kalem(df, r"^VI\. KREDİLER")[son]
        r.update(kredi_mevduat=kred / fon if fon and fon > 0 else np.nan)
    elif "Sigortacılık Teknik Karşılıkları" in isim:
        tip = "sigorta"
        ozk, nk = _kalem(df, r"^\s*Özsermaye Toplamı"), _kalem(df, r"^\s*F-Dönem Net Karı")
        serm = _kalem(df, r"^\s*A- Ödenmiş Sermaye")
        r.update(teknik_ozk=_kalem(df, r"^\s*E-\s*Sigortacılık Teknik Karşılıkları", topla=True)[son] / ozk[son])
    else:
        tip = "gyo" if _gyo_mu(s) else "sanayi"
        ozk, nk = _kalem(df, r"^\s*Ana Ortaklığa Ait Özkaynaklar"), _kalem(df, r"^Ana Ortaklık Payları")
        serm = _kalem(df, r"^\s*Ödenmiş Sermaye")
        favok_cum = _kalem(df, r"^FAALİYET KARI \(ZARARI\)") + _kalem(df, r"^Amortisman Giderleri").fillna(0)
        netborc = (_kalem(df, r"^\s*Finansal Borçlar$", topla=True) - _kalem(df, r"^\s*Nakit ve Nakit Benzerleri")
                   - _kalem(df, r"^\s*Finansal Yatırımlar").fillna(0))[son]
        favok = _ttm(favok_cum, son, y, q)
        r.update(favok_ttm=favok, netborc=netborc,
                 netborc_favok=netborc / favok if favok and favok > 0 else np.nan,
                 netborc_ozk=netborc / ozk[son] if ozk[son] else np.nan,
                 netborc_varlik=netborc / _kalem(df, r"^TOPLAM VARLIKLAR")[son])
    nk_ttm = _ttm(nk, son, y, q)
    isy_mcap = r.get("isy_mcap")
    if isy_mcap and isy_mcap == isy_mcap and isy_mcap > 0:
        mcap = float(isy_mcap)
    else:
        mcap = fiyat * serm[son] if fiyat and serm[son] == serm[son] else np.nan
    r.update(tip=tip, grup=grup, son_ceyrek=son, ozk=ozk[son], nk_ttm=nk_ttm, mcap=mcap,
             fk=mcap / nk_ttm if nk_ttm and nk_ttm > 0 else np.nan,
             pddd=mcap / ozk[son] if ozk[son] and ozk[son] > 0 else np.nan)
    if tip in ("sanayi", "gyo"):
        fav = r.get("favok_ttm")
        r["fdfavok"] = (mcap + r["netborc"]) / fav if fav and fav > 0 else np.nan
    return r


# ---------------------------------------------------------------- kriterler
def _gecmez(deger, sinir):
    """Değer yoksa (zarar / eksi özkaynak) ya da sınırın üstündeyse True."""
    return deger is None or not np.isfinite(deger) or deger > sinir


def degerlendir(r):
    K, tip, sebep, uyari = KRITER, r.get("tip"), [], []
    s = r["hisse"]
    if s in SPOR:
        sebep.append("spor")
    if tip == "veri_yok":
        sebep.append("bilanço yok (faktoring/leasing vb.)")
        return sebep, uyari
    pz = r.get("pazar_durum", "belirsiz")
    if pz not in K["pazar"]:
        sebep.append(f"pazar: {pz}")
    if r.get("halka") is None or not np.isfinite(r.get("halka") or np.nan):
        uyari.append("halka açıklık bilinmiyor")
    elif r["halka"] >= K["halka_max"]:
        sebep.append(f"halka açıklık %{r['halka']:.0f}")
    # eskilik
    try:
        y, q = int(r["son_ceyrek"][:4]), int(r["son_ceyrek"][-1])
        gun = (pd.Timestamp(date.today()) - (pd.Timestamp(y, q * 3, 1) + pd.offsets.MonthEnd(0))).days
        if gun > ESKI_GUN:
            sebep.append(f"eski bilanço ({r['son_ceyrek']})")
    except Exception:
        sebep.append("bilanço tarihi okunamadı")
    # F/K ve PD/DD: iki kaynak. Kendi hesabımız yapılamadıysa (eksik çeyrek) İş Yatırım değeri kullanılır.
    def _sayi(x):
        try:
            return float(x)
        except Exception:
            return np.nan
    nk_ttm = _sayi(r.get("nk_ttm"))
    for ad, kendi, isy, sinir, hesaplanamadi in (
            ("F/K", _sayi(r.get("fk")), _sayi(r.get("isy_fk")), K["fk_max"][tip], not np.isfinite(nk_ttm)),
            ("PD/DD", _sayi(r.get("pddd")), _sayi(r.get("isy_pddd")), K["pddd_max"][tip], False)):
        if hesaplanamadi:
            if np.isfinite(isy):
                uyari.append(f"{ad} hesaplanamadı (eksik çeyrek), İş Yatırım değeri kullanıldı")
                if isy > sinir:
                    sebep.append(f"{ad} (İş Yatırım) {isy}")
            else:
                sebep.append(f"{ad} yok (iki kaynakta da)")
            continue
        if _gecmez(kendi, sinir):
            sebep.append(f"{ad} {'yok' if not np.isfinite(kendi) else round(kendi, 1)}")
        elif np.isfinite(isy):
            if isy > sinir:
                sebep.append(f"{ad} (İş Yatırım) {isy}")
            if abs(isy - kendi) / max(abs(kendi), 1e-9) > TUTARSIZLIK:
                uyari.append(f"{ad} tutarsız: hesap {kendi:.1f} / İş Yatırım {isy}")
    if (r.get("ozk") or -1) < 0:
        sebep.append("özkaynak eksi")
    if tip == "sanayi":
        fav = _sayi(r.get("favok_ttm"))
        fdf, isy_fdf = _sayi(r.get("fdfavok")), _sayi(r.get("isy_fdfavok"))
        if not np.isfinite(fav):
            if np.isfinite(isy_fdf):
                uyari.append("FD/FAVÖK hesaplanamadı (eksik çeyrek), İş Yatırım değeri kullanıldı")
                if isy_fdf > K["fdfavok_max"]:
                    sebep.append(f"FD/FAVÖK (İş Yatırım) {isy_fdf}")
            else:
                sebep.append("FD/FAVÖK yok (iki kaynakta da)")
        elif _gecmez(fdf, K["fdfavok_max"]):
            sebep.append(f"FD/FAVÖK {'yok' if not np.isfinite(fdf) else round(fdf, 1)}")
        if (r.get("netborc_favok") or 0) > K["sanayi_netborc_favok_max"]:
            sebep.append(f"net borç/FAVÖK {r['netborc_favok']:.1f}")
        if (r.get("netborc_ozk") or 0) > K["sanayi_netborc_ozk_max"]:
            sebep.append(f"net borç/özkaynak {r['netborc_ozk']:.2f}")
    elif tip == "gyo" and (r.get("netborc_varlik") or 0) > K["gyo_netborc_varlik_max"]:
        sebep.append(f"net borç/varlık {r['netborc_varlik']:.2f}")
    elif tip == "banka":
        km = _sayi(r.get("kredi_mevduat"))
        if not np.isfinite(km):
            uyari.append("mevduatı yok (kalkınma/yatırım bankası): kredi/mevduat kriteri uygulanmadı")
        elif km > K["banka_kredi_mevduat_max"]:
            sebep.append(f"kredi/mevduat {km:.2f}")
    elif tip == "sigorta" and (r.get("teknik_ozk") or 0) > K["sigorta_teknik_ozk_max"]:
        sebep.append(f"teknik karşılık/özkaynak {r['teknik_ozk']:.1f}")
    return sebep, uyari


# ---------------------------------------------------------------- pazar
def _kap_pay_pazari(kap, s):
    """KAP şirket sayfasında birden fazla pazar olabilir (ör. tahvil pazarı). Pay pazarını seçer."""
    import re
    try:
        oid = kap.get_member_oid(s)
        html = kap._client.get(f"{kap.COMPANY_INFO_URL}/{oid}", timeout=15).text if oid else ""
        hepsi = [m.strip().upper() for m in re.findall(r'href="/tr/Pazarlar\?market=[^"]*">([^<]+)</a>', html)]
        for anahtar in ("YILDIZ", "ANA PAZAR", "ALT PAZAR", "YAKIN İZLEME", "PİYASA ÖNCESİ", "GELİŞEN"):
            for m in hepsi:
                if anahtar in m:
                    return m
        if hepsi:
            return hepsi[0]
    except Exception:
        pass
    try:
        return str((kap.get_company_details(s) or {}).get("market", "")).upper()
    except Exception:
        return ""


def pazar_durumlari(semboller):
    """YILDIZ: BIST Yıldız endeksi üyeleri (güvenilir). Diğerleri KAP'tan: ANA / ALT / ... / belirsiz."""
    import borsapy as bp
    try:
        yildiz = set(bp.Index("XYLDZ").component_symbols)
    except Exception:
        yildiz = set()
    kayit = {}
    if os.path.exists(os.path.join(KLASOR, "pazar.csv")):
        kayit = pd.read_csv(os.path.join(KLASOR, "pazar.csv"), index_col=0, keep_default_na=False)["pazar"].to_dict()
    try:
        from borsapy._providers.kap import get_kap_provider
        kap = get_kap_provider()
    except Exception:
        kap = None
    out = {}
    for s in semboller:
        if s in yildiz:
            out[s] = "YILDIZ"
            continue
        pz = ""
        if kap:
            pz = _kap_pay_pazari(kap, s)
            time.sleep(0.15)
        bilinen = ("ANA PAZAR", "ALT PAZAR", "YILDIZ", "YAKIN İZLEME")
        if not any(b in str(pz).upper() for b in bilinen):   # KAP boş ya da tanınmayan cevap verdiyse
            pz = str(kayit.get(s, "")).upper()                # yedek liste (veri_gece/pazar.csv)
        pz = str(pz).upper()
        if "ANA PAZAR" in pz:
            out[s] = "ANA"
        elif "ALT PAZAR" in pz:
            out[s] = "ALT"
        elif "YILDIZ" in pz:
            out[s] = "YILDIZ"   # KAP kaynağı (endeks listesi alınamadıysa ya da endeks güncellenmediyse)
        elif "YAKIN İZLEME" in pz:
            out[s] = "YAKIN İZLEME"
        else:
            out[s] = "belirsiz"
    return out, len(yildiz)


# ---------------------------------------------------------------- ana işlem
def guncelle(semboller, fiyatlar, dosya=None):
    """veri işinde çağrılır. semboller: likit hisseler; fiyatlar: {hisse: son kapanış}. dosya: farklı çıktı dosyası."""
    from borsapy._providers.isyatirim import get_isyatirim_provider
    isy = get_isyatirim_provider()
    pazar, yildiz_sayi = pazar_durumlari(semboller)
    eski_halka = _son_bilinen_halka()
    satir, hata, doldurulan = [], 0, []
    for s in semboller:
        try:
            r = hisse_temel(isy, s, fiyatlar.get(s))
        except Exception as e:
            r = {"hisse": s, "tip": "hata", "guncelleme": date.today().isoformat(), "hata": str(e)[:100]}
            hata += 1
        h = r.get("halka")
        if (h is None or not np.isfinite(float(h))) and s in eski_halka:
            r["halka"], r["halka_kaynak"] = eski_halka[s], "önceki kayıt"   # halka açıklık günden güne değişmez
            doldurulan.append(s)
        r["pazar_durum"] = pazar.get(s, "belirsiz")
        if r.get("tip") == "hata":
            sebep, uyari = ["veri alınamadı"], []
        else:
            sebep, uyari = degerlendir(r)
        r["gecti"] = not sebep
        r["sebep"] = "; ".join(sebep)
        r["uyari"] = "; ".join(uyari)
        satir.append(r)
        time.sleep(0.2)
    T = pd.DataFrame(satir)
    os.makedirs(KLASOR, exist_ok=True)
    T.to_csv(dosya or TEMEL_DOSYA, index=False)
    print(f"Temel veri güncellendi: {len(T)} hisse | geçen {int(T.gecti.sum())} | elenen {int((~T.gecti).sum())}"
          f" | hata {hata} | BIST Yıldız endeksi üyesi {yildiz_sayi}")
    if doldurulan:
        print("Halka açıklık bugün alınamadı, son bilinen değer kullanıldı: " + ", ".join(doldurulan))
    return T


def _son_bilinen_halka():
    """Önceki temel dosyalarından her hissenin son bilinen halka açıklık değeri."""
    out = {}
    for yol in (os.path.join(KLASOR, "temel_tum.csv"), TEMEL_DOSYA):   # sonraki dosya öncekinin üzerine yazar
        try:
            T = pd.read_csv(yol)
            T = T[pd.to_numeric(T.get("halka"), errors="coerce").notna()]
            out.update(dict(zip(T.hisse, pd.to_numeric(T.halka))))
        except Exception:
            pass
    return out


def okunur_tablo(T):
    """Excel'de açılacak sade tablo: her hisse için GEÇTİ/KALDI ve nedeni."""
    def f(x, n=1):
        try:
            x = float(x)
            return round(x, n) if np.isfinite(x) else ""
        except Exception:
            return ""
    tipad = {"sanayi": "Sanayi/Hizmet", "gyo": "GYO", "banka": "Banka", "sigorta": "Sigorta", "veri_yok": "Veri yok (faktoring/leasing vb.)", "hata": "Hata"}
    O = pd.DataFrame({
        "Hisse": T.hisse,
        "Sonuç": np.where(T.gecti, "GEÇTİ", "KALDI"),
        "Kalma nedeni": T.get("sebep", ""),
        "Uyarı": T.get("uyari", ""),
        "Pazar": T.get("pazar_durum", ""),
        "Şirket tipi": T.get("tip", "").map(lambda t: tipad.get(t, t)),
        "Son bilanço": T.get("son_ceyrek", ""),
        "Halka açıklık %": [f(x, 1) for x in T.get("halka", [])],
        "F/K": [f(x) for x in T.get("fk", [])],
        "F/K (İş Yatırım)": [f(x) for x in T.get("isy_fk", [])],
        "PD/DD": [f(x, 2) for x in T.get("pddd", [])],
        "PD/DD (İş Yatırım)": [f(x, 2) for x in T.get("isy_pddd", [])],
        "FD/FAVÖK": [f(x) for x in T.get("fdfavok", [])],
        "Net borç/FAVÖK": [f(x, 2) if t == "sanayi" else "" for x, t in zip(T.get("netborc_favok", []), T.get("tip", []))],
        "Net borç/Özkaynak": [f(x, 2) if t == "sanayi" else "" for x, t in zip(T.get("netborc_ozk", []), T.get("tip", []))],
        "Net borç/Varlık (GYO)": [f(x, 2) if t == "gyo" else "" for x, t in zip(T.get("netborc_varlik", []), T.get("tip", []))],
        "Kredi/Mevduat (Banka)": [f(x, 2) for x in T.get("kredi_mevduat", [])],
        "Teknik karş./Özkaynak (Sigorta)": [f(x, 2) for x in T.get("teknik_ozk", [])],
        "Güncelleme": T.get("guncelleme", ""),
    })
    return O.sort_values(["Sonuç", "Hisse"], ascending=[False, True])


def oku():
    """Akşam listesi için: (tablo, uyarı metni)."""
    if not os.path.exists(TEMEL_DOSYA):
        return None, "UYARI: temel veri dosyası yok -> temel kriterler uygulanamadı, LİSTEYE GÜVENME."
    T = pd.read_csv(TEMEL_DOSYA, keep_default_na=False, na_values=[""])
    T["gecti"] = T.gecti.astype(str).str.lower().eq("true")
    yas = (pd.Timestamp(date.today()) - pd.to_datetime(T.guncelleme).max()).days
    uyari = ""
    if yas > 3:
        uyari = f"UYARI: temel veri {yas} gün önce güncellenmiş (eski)."
    return T, uyari


def rapor(T, adaylar=None):
    """E-posta için kısa temel veri raporu."""
    satirlar = []
    guncel = pd.to_datetime(T.guncelleme).max().date()
    satirlar.append(f"Temel veri tarihi: {guncel} | {len(T)} hisse | geçen {int(T.gecti.sum())}")
    dag = T.pazar_durum.value_counts().to_dict()
    satirlar.append("Pazar: " + ", ".join(f"{k} {v}" for k, v in dag.items()))
    tut = T[T.uyari.fillna("").str.contains("tutarsız")]
    if len(tut):
        satirlar.append(f"Kaynaklar arası tutarsızlık ({len(tut)}): " + ", ".join(tut.hisse.head(15)))
    eski = T[T.sebep.fillna("").str.contains("eski bilanço")]
    if len(eski):
        satirlar.append(f"Bilançosu eski ({len(eski)}): " + ", ".join(eski.hisse.head(15)))
    bel = T[T.pazar_durum.eq("belirsiz")]
    if len(bel):
        satirlar.append(f"Pazarı belirsiz, alınmadı ({len(bel)}): " + ", ".join(bel.hisse.head(20)))
    if adaylar is not None and len(adaylar):
        x = T.set_index("hisse").reindex(adaylar)
        x = x[x.gecti.ne(True)]
        if len(x):
            satirlar.append("Bugün yükselenlerden temel kriterle elenenler:")
            for h, rr in x.head(12).iterrows():
                satirlar.append(f"   {h:<7} {rr.sebep if isinstance(rr.sebep, str) else 'temel veri yok'}")
    return "\n".join(satirlar)
