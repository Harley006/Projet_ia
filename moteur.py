# -*- coding: utf-8 -*-
"""
Moteur de dimensionnement d'un micro-réseau hybride (PV + batterie + groupe).

Ce fichier ne contient que des définitions : rien ne se calcule à l'import.
Point d'entrée : etude_site(...)  (voir app.py pour l'interface web).

ATTENTION : les fonctions de prévision et de simulation lisent des variables
globales (df, charge, rf, ...) remplies par preparer_site(). Elles ne sont donc
pas réentrantes : etude_site() prend un verrou (DEVERROU) pour qu'un seul calcul
tourne à la fois.
"""
import matplotlib
matplotlib.use("Agg")

import io
import os
import re
import math
import time
import threading
import datetime

import numpy as np
import pandas as pd
import requests
import pvlib
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from sklearn.ensemble import RandomForestRegressor
from timezonefinder import TimezoneFinder

DEVERROU = threading.RLock()

# =============================================================================
# 1. PARAMÈTRES MODIFIABLES (prix en FCFA, hypothèses)
# =============================================================================
PRIX_DIESEL = 705                       # FCFA/L (valeur par défaut)

PV_MODULE_FCFA, PV_MODULE_W = 80_000, 280      # panneau de 280 W à 80 000 FCFA
ONDULEUR_FCFA_KW = 130_000                     # onduleur PV, FCFA par kW AC
FACTEUR_INSTALL = 1.10                         # +10 % structure, câblage, protections, pose
RATIO_DCAC = 1.2                               # kWc de panneaux / kW d'onduleur
CALIBRES_KW = (5, 10, 15, 20, 30, 50, 100)     # calibres d'onduleurs disponibles

BATTERIE_FCFA_KWH = 160_000                    # batterie lithium, FCFA par kWh
GROUPE_FCFA, GROUPE_KVA, COS_PHI = 1_100_000, 7, 0.8   # groupe 7 kVA à 1 100 000 FCFA
GROUPE_FCFA_KW = round(GROUPE_FCFA / (GROUPE_KVA * COS_PHI))   # ≈ 196 429 FCFA/kW

NB_ANNEES_METEO = 6          # années de météo téléchargées (la dernière sert à simuler)
CLE = "LCOE_FCFA/kWh"

ECO = dict(taux=0.08, vie_pv=20, vie_gen=15, vie_bat_cal=10,
           capex_pv=round((PV_MODULE_FCFA / (PV_MODULE_W / 1000)
                           + ONDULEUR_FCFA_KW / RATIO_DCAC) * FACTEUR_INSTALL),
           capex_bat=BATTERIE_FCFA_KWH,
           capex_gen=GROUPE_FCFA_KW,
           om_pv=0.015, om_gen_h=600)

# =============================================================================
# 2. MONNAIE (l'affichage seul change ; tous les calculs sont en FCFA)
# =============================================================================
TAUX = {"FCFA": 1.0, "EUR": 655.957, "USD": 600.0}   # FCFA pour 1 unité (USD à mettre à jour)
MONNAIE_PAYS = {
    "Gabon": "FCFA", "Cameroun": "FCFA", "Congo": "FCFA", "Tchad": "FCFA",
    "Centrafrique": "FCFA", "Guinée équatoriale": "FCFA",
    "Sénégal": "FCFA", "Côte d'Ivoire": "FCFA", "Mali": "FCFA",
    "Burkina Faso": "FCFA", "Bénin": "FCFA", "Togo": "FCFA", "Niger": "FCFA",
    "France": "EUR", "États-Unis": "USD",
}
MONNAIE, TAUX_LOCAL = "FCFA", 1.0


def definir_monnaie(pays, code=None, fcfa_par_unite=None):
    global MONNAIE, TAUX_LOCAL
    code = code or MONNAIE_PAYS.get(pays)
    if fcfa_par_unite is not None:
        TAUX[code] = fcfa_par_unite
    if code is None or code not in TAUX:
        raise ValueError(f"Monnaie inconnue pour '{pays}'.")
    MONNAIE, TAUX_LOCAL = code, TAUX[code]
    return MONNAIE, TAUX_LOCAL


def loc(montant_fcfa):
    return montant_fcfa / TAUX_LOCAL


def fmt(montant_fcfa):
    return f"{loc(montant_fcfa):,.0f} {MONNAIE}".replace(",", " ")


# =============================================================================
# 3. MÉTÉO (NASA POWER) ET LOCALISATION
# =============================================================================
def telecharger_meteo(lat, lon, debut, fin, fuseau):
    params = "ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,T2M,RH2M,WS10M"
    url = ("https://power.larc.nasa.gov/api/temporal/hourly/point"
           f"?parameters={params}&community=RE"
           f"&longitude={lon}&latitude={lat}"
           f"&start={debut}&end={fin}&format=JSON")
    derniere = None
    for essai in range(3):
        try:
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            d = pd.DataFrame(r.json()["properties"]["parameter"])
            break
        except Exception as e:           # réseau ou serveur NASA
            derniere = e
            time.sleep(3 * (essai + 1))
    else:
        raise RuntimeError(f"Téléchargement NASA POWER impossible : {derniere}")
    d.index = pd.to_datetime(d.index, format="%Y%m%d%H")
    d = d.replace(-999, np.nan)
    d.index = d.index.tz_localize("UTC").tz_convert(fuseau)
    d = d.interpolate(limit=3)
    d["kt"] = (d["ALLSKY_SFC_SW_DWN"] / d["CLRSKY_SFC_SW_DWN"]).where(d["CLRSKY_SFC_SW_DWN"] > 20)
    return d


def localiser(ville):
    r = requests.get("https://nominatim.openstreetmap.org/search",
                     params={"q": ville, "format": "json", "limit": 1,
                             "addressdetails": 1, "accept-language": "fr"},
                     headers={"User-Agent": "projet-microreseau-E4"}, timeout=30)
    r.raise_for_status()
    trouve = r.json()
    if not trouve:
        raise ValueError(f"Ville introuvable : '{ville}'. Essayez 'Ville, Pays'.")
    p = trouve[0]
    return float(p["lat"]), float(p["lon"]), p.get("address", {}).get("country", "")


def obtenir_meteo(lat, lon, fuseau, cle):
    an_fin = datetime.date.today().year - 1
    an_deb = an_fin - NB_ANNEES_METEO + 1
    os.makedirs("cache_meteo", exist_ok=True)
    fichier = os.path.join("cache_meteo", f"site_{cle}_{an_deb}_{an_fin}.csv")
    if os.path.exists(fichier):
        d = pd.read_csv(fichier, index_col=0)
        d.index = pd.to_datetime(d.index, utc=True).tz_convert(fuseau)
        return d
    morceaux = [telecharger_meteo(lat, lon, f"{an}0101", f"{an}1231", fuseau)
                for an in range(an_deb, an_fin + 1)]
    d = pd.concat(morceaux)
    d = d[~d.index.duplicated()]
    d.to_csv(fichier)
    return d


# =============================================================================
# 4. CHARGE ÉLECTRIQUE (synthétique, paramétrée)
# =============================================================================
def generer_charge(index, base_kw, pics, facteur_weekend=1.0,
                   sensibilite_T=0.0, T=None, bruit=0.10, graine=0):
    rng = np.random.default_rng(graine)
    h = index.hour + index.minute / 60

    p = np.full(len(index), float(base_kw))
    for centre, largeur, amplitude in pics:
        d = np.abs(h - centre)
        d = np.minimum(d, 24 - d)
        p += amplitude * np.exp(-0.5 * (d / largeur) ** 2)
    p = pd.Series(p, index=index)

    p[index.dayofweek >= 5] *= facteur_weekend

    if T is not None:
        p *= 1 + sensibilite_T * (T - 25).clip(lower=0)

    eps = np.zeros(len(index))
    bruits = rng.normal(0, bruit * 0.44, len(index))
    for i in range(1, len(index)):
        eps[i] = 0.9 * eps[i - 1] + bruits[i]

    return (p * (1 + eps)).clip(lower=0).rename("charge_kw")


PROFILS = {
    "ecole":       dict(base_kw=0.5, pics=[(10, 2.5, 10), (14, 2.0, 8)],
                        facteur_weekend=0.1, sensibilite_T=0.01),
    "dispensaire": dict(base_kw=2.0, pics=[(10, 3.0, 6)],
                        facteur_weekend=0.6, sensibilite_T=0.02),
    "village":     dict(base_kw=5.0, pics=[(7, 1.5, 15), (19.5, 2.0, 40)],
                        facteur_weekend=1.0, sensibilite_T=0.01),
}


# =============================================================================
# 5. COMPOSANTS : PV, BATTERIE, GROUPE
# =============================================================================
class PanneauPV:
    def __init__(self, p_kwc, lat, lon, inclinaison=None, azimut=None,
                 gamma=-0.0035, eta_onduleur=0.96, pertes=0.90, albedo=0.2):
        self.p_kwc = p_kwc
        self.lat, self.lon = lat, lon
        self.inclinaison = max(10, abs(lat)) if inclinaison is None else inclinaison
        self.azimut = (180 if lat >= 0 else 0) if azimut is None else azimut
        self.gamma = gamma
        self.eta_onduleur = eta_onduleur
        self.pertes = pertes
        self.albedo = albedo

    def puissance(self, meteo, col_ghi="ALLSKY_SFC_SW_DWN"):
        milieu = meteo.index + pd.Timedelta(minutes=30)
        pos = pvlib.solarposition.get_solarposition(milieu, self.lat, self.lon)
        pos.index = meteo.index

        ghi = meteo[col_ghi].fillna(0).clip(lower=0)
        decomp = pvlib.irradiance.erbs(ghi, pos["zenith"], meteo.index.dayofyear)

        poa = pvlib.irradiance.get_total_irradiance(
            self.inclinaison, self.azimut,
            pos["zenith"], pos["azimuth"],
            dni=decomp["dni"], ghi=ghi, dhi=decomp["dhi"],
            albedo=self.albedo)["poa_global"].fillna(0)

        T_air = meteo["T2M"].ffill().bfill()
        vent = meteo["WS10M"].ffill().bfill()
        T_cell = pvlib.temperature.faiman(poa, T_air, vent)

        p_dc = pvlib.pvsystem.pvwatts_dc(poa, T_cell, self.p_kwc, self.gamma)
        return (p_dc * self.pertes * self.eta_onduleur).clip(lower=0).rename("pv_kw")


class Batterie:
    def __init__(self, capacite_kwh, p_max_kw, rendement_aller_retour=0.90,
                 soc_min=0.20, soc_max=0.95, soc_init=0.50,
                 cycles_vie=3000, perte_fin_vie=0.20):
        self.cap0 = capacite_kwh
        self.p_max = p_max_kw
        self.eta = np.sqrt(rendement_aller_retour)
        self.soc_min, self.soc_max = soc_min, soc_max
        self.cycles_vie = cycles_vie
        self.perte_fin_vie = perte_fin_vie
        self.e = soc_init * capacite_kwh
        self.decharge_cumulee = 0.0

    @property
    def capacite(self):
        usure = min(self.decharge_cumulee / self.cap0 / self.cycles_vie, 1.0)
        return self.cap0 * (1 - self.perte_fin_vie * usure)

    @property
    def soc(self):
        return self.e / self.capacite

    def charge_max(self, dt=1.0):
        place = self.soc_max * self.capacite - self.e
        return max(0.0, min(self.p_max, place / (self.eta * dt)))

    def decharge_max(self, dt=1.0):
        dispo = self.e - self.soc_min * self.capacite
        return max(0.0, min(self.p_max, dispo * self.eta / dt))

    def appliquer(self, p_kw, dt=1.0):
        if p_kw >= 0:
            p = min(p_kw, self.charge_max(dt))
            self.e += p * self.eta * dt
        else:
            p = -min(-p_kw, self.decharge_max(dt))
            self.e += p * dt / self.eta
            self.decharge_cumulee += -p * dt
        self.e = min(self.e, self.capacite)
        return p


class Groupe:
    def __init__(self, p_nom_kw, a=0.08145, b=0.246, charge_min=0.30,
                 cout_om_h=0.0):
        self.p_nom = p_nom_kw
        self.a, self.b = a, b
        self.p_min = charge_min * p_nom_kw
        self.cout_om_h = cout_om_h

    def conso_l(self, p_kw, dt=1.0):
        if p_kw <= 0:
            return 0.0
        return (self.a * self.p_nom + self.b * p_kw) * dt

    def cout(self, p_kw, prix_l, dt=1.0):
        if p_kw <= 0:
            return 0.0
        return self.conso_l(p_kw, dt) * prix_l + self.cout_om_h * dt


# =============================================================================
# 6. OPTIMISATION (MILP sur 24 h) ET SIMULATION
# =============================================================================
def optimiser_fenetre(pv_prev, charge_prev, bat, groupe, prix_l,
                      cout_usure=12, cout_delestage=3000, dt=1.0, reserve=0.0):
    pv_prev = np.clip(np.asarray(pv_prev, dtype=float), 0, None)
    ch_prev = np.asarray(charge_prev, dtype=float)
    H = len(pv_prev)
    cap = bat.capacite
    e_min = min((bat.soc_min + reserve) * cap, bat.e)
    e_max = max(bat.soc_max * cap, bat.e)

    G, U, CH, DI, ECR, DEL, E = (k * H for k in range(7))
    N = 7 * H + 1

    c = np.zeros(N)
    c[G:G+H]     = prix_l * groupe.b * dt
    c[U:U+H]     = (prix_l * groupe.a * groupe.p_nom + groupe.cout_om_h) * dt
    c[DI:DI+H]   = cout_usure * dt
    c[DEL:DEL+H] = cout_delestage * dt
    c[E + H]     = -0.8 * prix_l * groupe.b

    lb, ub = np.zeros(N), np.zeros(N)
    ub[G:G+H]     = groupe.p_nom
    ub[U:U+H]     = 1
    ub[CH:CH+H]   = bat.p_max
    ub[DI:DI+H]   = bat.p_max
    ub[ECR:ECR+H] = pv_prev
    ub[DEL:DEL+H] = np.inf
    lb[E:E+H+1], ub[E:E+H+1] = e_min, e_max
    lb[E], ub[E] = bat.e, bat.e

    integrality = np.zeros(N)
    integrality[U:U+H] = 1

    A = np.zeros((4 * H, N))
    lb_c, ub_c = np.zeros(4 * H), np.zeros(4 * H)
    for t in range(H):
        A[t, G+t], A[t, DI+t], A[t, CH+t] = 1, 1, -1
        A[t, ECR+t], A[t, DEL+t] = -1, 1
        lb_c[t] = ub_c[t] = ch_prev[t] - pv_prev[t]

        r = H + t
        A[r, E+t+1], A[r, E+t] = 1, -1
        A[r, CH+t], A[r, DI+t] = -bat.eta * dt, dt / bat.eta

        r = 2 * H + t
        A[r, G+t], A[r, U+t] = 1, -groupe.p_min
        lb_c[r], ub_c[r] = 0, np.inf

        r = 3 * H + t
        A[r, G+t], A[r, U+t] = 1, -groupe.p_nom
        lb_c[r], ub_c[r] = -np.inf, 0

    res = milp(c, constraints=LinearConstraint(A, lb_c, ub_c),
               integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": 10, "mip_rel_gap": 0.01})

    if res.x is None:
        return None
    return {"u": np.round(res.x[U:U+H]).astype(int).tolist(),
            "p_g": res.x[G:G+H].tolist()}


def simuler(pv, charge, bat, groupe, prix_l, prevoir=None,
            debut=24, fin=None, H=24, pas=6, dt=1.0):
    fin = len(pv) if fin is None else fin
    n = fin - debut
    (conso, non_servie, ecrete, soc, pg_log,
     mode, carence, alerte) = (np.zeros(n) for _ in range(8))

    i = debut
    while i < fin:
        Heff = min(H, fin - i)
        plan = None
        if prevoir is not None:
            pv_p, ch_p = prevoir(i, Heff)
            plan = optimiser_fenetre(pv_p[:Heff], ch_p[:Heff], bat, groupe, prix_l, dt=dt)

        for k in range(min(pas, Heff)):
            t, j = i + k, i + k - debut
            demande, prod = charge[t], pv[t]

            carence[j] = 1 if prod + bat.decharge_max(dt) < demande - 1e-6 else 0

            p_g = 0.0
            if plan is not None and plan["u"][k] == 1:
                p_g = float(np.clip(plan["p_g"][k], groupe.p_min, groupe.p_nom))
            p_plan = p_g
            alerte[j] = 1 if p_plan > 0 else 0

            besoin = p_g + prod - demande
            p_bat = bat.appliquer(besoin, dt)
            reste = besoin - p_bat

            if reste < -1e-6:
                manque = -reste
                if p_g == 0:
                    p_nouv = min(max(manque, groupe.p_min), groupe.p_nom)
                else:
                    p_nouv = min(p_g + manque, groupe.p_nom)
                manque -= p_nouv - p_g
                p_g = p_nouv
                if manque < 0:
                    bat.appliquer(-manque, dt)
                    manque = 0.0
                non_servie[j] = manque * dt
            else:
                ecrete[j] = reste * dt

            if p_g > 0:
                mode[j] = 1 if p_plan > 0 and p_g <= p_plan + 1e-6 else 2

            conso[j] = groupe.conso_l(p_g, dt)
            pg_log[j] = p_g
            soc[j] = bat.soc
        i += pas

    return pd.DataFrame({"conso_l": conso, "p_g": pg_log, "non_servie_kwh": non_servie,
                         "ecrete_kwh": ecrete, "soc": soc, "mode": mode,
                         "carence": carence, "alerte": alerte})


# =============================================================================
# 7. PRÉVISION SOLAIRE (variables globales remplies par preparer_site)
# =============================================================================
SITE = {}
df = charge = pv = rf = None
p_pv_arr = p_clair = ch_arr = kt = kt_moy6 = kt_moy24 = None
heure = jour = ghi = clr = T = RH = WS = None
debut = fin = debut_an = fin_an = 0
ch_periode = None


def prevoir_parfait(i, H):
    return p_pv_arr[i:i + H], ch_arr[i:i + H]


def prevoir_persistance(i, H):
    return kt[i - 1] * p_clair[i:i + H], ch_arr[i - 24:i - 24 + H]


def features(o, h):
    c = o + h
    return np.column_stack([
        kt[o], kt[o-1], kt[o-2], kt_moy6[o], kt_moy24[o],
        T[o], RH[o], WS[o], h,
        np.sin(2*np.pi*heure[c]/24), np.cos(2*np.pi*heure[c]/24),
        np.sin(2*np.pi*jour[c]/365.25), np.cos(2*np.pi*jour[c]/365.25),
        clr[c]])


def jeu(o_debut, o_fin, pas=3):
    origines = np.arange(o_debut, o_fin, pas)
    o = np.repeat(origines, 24)
    h = np.tile(np.arange(1, 25), len(origines))
    c = o + h
    ok = (clr[c] > 20) & ~np.isnan(ghi[c])
    o, h, c = o[ok], h[ok], c[ok]
    y = np.clip(ghi[c] / clr[c], 0, 1.2)
    return features(o, h), y, o, h, c


def prevoir_rf_hybride(i, H):
    """Persistance pour l'heure 1, fondu vers le Random Forest dès l'heure 3."""
    o = i - 1
    h = np.arange(1, H + 1)
    kt_rf = np.clip(rf.predict(features(np.full(H, o), h)), 0, 1)
    poids = np.clip((h - 1) / 2, 0, 1)
    kt_prev = (1 - poids) * kt[o] + poids * kt_rf
    return kt_prev * p_clair[i:i + H], ch_arr[i - 24:i - 24 + H]


# =============================================================================
# 8. ÉCONOMIE
# =============================================================================
def crf(taux, n):
    return taux * (1 + taux) ** n / ((1 + taux) ** n - 1)


def bilan(nom, log, charge_periode, kwc, cap_kwh, p_gen_kw, prix_l,
          cycles, eco=ECO, cycles_vie=3000):
    ech = 8760 / len(log)
    litres = log["conso_l"].sum() * ech
    heures_g = (log["p_g"] > 0).sum() * ech
    servi = (charge_periode.sum() - log["non_servie_kwh"].sum()) * ech
    cycles_an = cycles * ech
    vie_bat = min(eco["vie_bat_cal"], cycles_vie / cycles_an) if cycles_an > 0 else eco["vie_bat_cal"]

    c_pv = eco["capex_pv"] * kwc * (crf(eco["taux"], eco["vie_pv"]) + eco["om_pv"])
    c_bat = eco["capex_bat"] * cap_kwh * crf(eco["taux"], vie_bat)
    c_gen = (eco["capex_gen"] * p_gen_kw * crf(eco["taux"], eco["vie_gen"])
             + eco["om_gen_h"] * heures_g)
    c_fuel = litres * prix_l
    total = c_pv + c_bat + c_gen + c_fuel
    return {"cas": nom, "diesel_L/an": round(litres), "vie_bat_ans": round(vie_bat, 1),
            "carburant_FCFA": round(c_fuel), "total_FCFA/an": round(total),
            "LCOE_FCFA/kWh": round(total / servi)}


def bilan_diesel(charge_periode, p_gen_kw, prix_l, eco=ECO):
    ech = 8760 / len(charge_periode)
    g = Groupe(p_nom_kw=p_gen_kw)
    litres = sum(g.conso_l(p) for p in charge_periode) * ech
    heures = (charge_periode > 0).sum() * ech
    c_gen = eco["capex_gen"] * p_gen_kw * crf(eco["taux"], eco["vie_gen"]) + eco["om_gen_h"] * heures
    total = c_gen + litres * prix_l
    return {"cas": "Diesel seul", "diesel_L/an": round(litres), "vie_bat_ans": 0,
            "carburant_FCFA": round(litres * prix_l), "total_FCFA/an": round(total),
            "LCOE_FCFA/kWh": round(total / (charge_periode.sum() * ech))}


def executer(nom, prevoir, kwc=100, cap_kwh=200, p_gen=60,
             prix_l=None, pv_arr=None, cycles_vie=3000):
    prix_l = PRIX_DIESEL if prix_l is None else prix_l
    pv_arr = p_pv_arr * kwc / 100 if pv_arr is None else pv_arr
    b = Batterie(cap_kwh, cap_kwh / 4, cycles_vie=cycles_vie)
    g = Groupe(p_nom_kw=p_gen)
    log = simuler(pv_arr, ch_arr, b, g, prix_l, prevoir=prevoir,
                  debut=debut_an, fin=fin_an)
    res = bilan(nom, log, ch_periode, kwc, cap_kwh, p_gen, prix_l,
                b.decharge_cumulee / b.cap0, cycles_vie=cycles_vie)
    return res, log


def onduleurs_pv(kwc, ratio=None):
    """Retourne (nombre, calibre_kW) d'onduleurs PV ; au moins 2 appareils."""
    ratio = RATIO_DCAC if ratio is None else ratio
    p_ac = kwc / ratio
    bons = []
    for c in CALIBRES_KW:
        n = max(2, math.ceil(p_ac / c))
        if p_ac <= n * c <= 1.15 * p_ac:
            bons.append((n, c))
    if bons:
        return min(bons)
    c = min(CALIBRES_KW, key=lambda c: abs(max(2, math.ceil(p_ac / c)) * c - p_ac))
    return max(2, math.ceil(p_ac / c)), c


# =============================================================================
# 9. PRÉPARATION DU SITE ET ÉTUDE COMPLÈTE
# =============================================================================
def preparer_site(ville, kwh_jour, profil, prix_diesel, heures=24, h_debut=0):
    global SITE, df, charge, pv, p_pv_arr, p_clair, ch_arr
    global kt, kt_moy6, kt_moy24, heure, jour, ghi, clr, T, RH, WS
    global rf, debut, fin, debut_an, fin_an, ch_periode, PRIX_DIESEL

    lat, lon, pays = localiser(ville)
    fuseau = TimezoneFinder().timezone_at(lat=lat, lng=lon) or "UTC"
    SITE = {"nom": ville, "lat": lat, "lon": lon, "fuseau": fuseau, "pays": pays}
    PRIX_DIESEL = prix_diesel

    df = obtenir_meteo(lat, lon, fuseau, re.sub(r"\W+", "_", ville.lower()))

    charge = generer_charge(df.index, **PROFILS[profil], T=df["T2M"].ffill().bfill())
    if heures < 24:
        masque = ((df.index.hour - h_debut) % 24) < heures
        charge = charge.where(masque, 0.0)
    charge = charge * (kwh_jour / 24) / charge.mean()
    ch_arr = charge.to_numpy()

    pv = PanneauPV(p_kwc=100, lat=lat, lon=lon)
    p_pv_arr = pv.puissance(df).to_numpy()
    p_clair = pv.puissance(df.assign(ALLSKY_SFC_SW_DWN=df["CLRSKY_SFC_SW_DWN"])).to_numpy()

    kt = df["kt"].ffill().bfill().clip(0, 1).to_numpy()
    heure = df.index.hour.to_numpy()
    jour = df.index.dayofyear.to_numpy()
    ghi = df["ALLSKY_SFC_SW_DWN"].to_numpy()
    clr = df["CLRSKY_SFC_SW_DWN"].fillna(0).to_numpy()
    T = df["T2M"].ffill().bfill().to_numpy()
    RH = df["RH2M"].ffill().bfill().to_numpy()
    WS = df["WS10M"].ffill().bfill().to_numpy()
    kt_moy6 = pd.Series(kt).rolling(6, min_periods=1).mean().to_numpy()
    kt_moy24 = pd.Series(kt).rolling(24, min_periods=1).mean().to_numpy()

    n = len(df)
    debut, fin = n - 8760, n
    debut_an, fin_an = debut, fin
    ch_periode = ch_arr[debut_an:fin_an]

    # Entraînement : toutes les années AVANT la dernière (qui sert à simuler)
    X, y, *_ = jeu(24, debut - 24, pas=6)
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=20,
                               max_features=0.6, n_jobs=-1, random_state=42)
    rf.fit(X, y)
    rf.set_params(n_jobs=1)


def prevision_jours(kwc, nb_jours=7):
    n = len(df)
    jours, prevu_h, reel_h = [], [], []
    for d in range(nb_jours, 0, -1):
        s = n - 24 * d
        prevu = prevoir_rf_hybride(s, 24)[0] * kwc / 100
        reel = p_pv_arr[s:s + 24] * kwc / 100
        jours.append({"jour": df.index[s].date(),
                      "prévu_kWh": round(prevu.sum()), "mesuré_kWh": round(reel.sum())})
        prevu_h.extend(prevu)
        reel_h.extend(reel)
    t = pd.DataFrame(jours).set_index("jour")
    t["écart_%"] = ((t["prévu_kWh"] / t["mesuré_kWh"].replace(0, np.nan) - 1) * 100).round(0)
    return t, np.array(prevu_h), np.array(reel_h)


def _etude_site(ville, kwh_jour, profil, prix_diesel, heures, h_debut,
                p_gen_client, groupe_possede, pv_max, valider_mpc):
    if profil not in PROFILS:
        raise ValueError(f"Profil inconnu : {profil}")
    if kwh_jour <= 0:
        raise ValueError("La consommation doit être positive.")

    preparer_site(ville, kwh_jour, profil, prix_diesel, heures, h_debut)
    try:
        definir_monnaie(SITE["pays"])
    except ValueError:
        definir_monnaie("Gabon")

    avertissements = []
    pointe = float(ch_periode.max())
    if p_gen_client and p_gen_client > 0:
        p_gen = float(p_gen_client)
    else:
        p_gen = float(max(5, 5 * math.ceil(pointe / 5)))
    capex_gen_hyb = 0.0 if groupe_possede else ECO["capex_gen"] * p_gen
    energie = ch_periode.sum()
    pv_base = kwh_jour * 365 / (p_pv_arr[debut_an:fin_an].sum() / 100)

    # --- Recherche du dimensionnement (stratégie par règles, rapide) ---
    cache, m_pv, m_bat = {}, [0.4, 0.6, 0.8, 1.0, 1.3, 1.6], [0.25, 0.5, 0.75, 1.0, 1.5]
    choix = None
    for tour in range(3):
        pv_liste = sorted({max(1, round(pv_base * m)) for m in m_pv})
        bat_liste = sorted({5 * max(1, round(kwh_jour * m / 5)) for m in m_bat})
        if pv_max:
            pv_liste = [k for k in pv_liste if k <= pv_max] or [int(pv_max)]
        for kwc in pv_liste:
            for cap in bat_liste:
                if (kwc, cap) not in cache:
                    res, log = executer("g", None, kwc=kwc, cap_kwh=cap, p_gen=p_gen)
                    cache[(kwc, cap)] = {
                        "PV_kWc": kwc, "Bat_kWh": cap,
                        "non_servi_kWh": log["non_servie_kwh"].sum(),
                        "capex_FCFA": ECO["capex_pv"] * kwc + ECO["capex_bat"] * cap
                                      + capex_gen_hyb,
                        CLE: res[CLE]}
        grille = pd.DataFrame(list(cache.values()))
        ok = grille[grille["non_servi_kWh"] <= 0.001 * energie]
        if ok.empty:
            if tour == 2:
                raise ValueError("Aucun dimensionnement ne garantit la continuité : "
                                 "groupe trop petit ou plafond PV trop bas.")
            m_pv = m_pv + [m_pv[-1] * 1.5]
            m_bat = m_bat + [m_bat[-1] * 1.5, m_bat[-1] * 2.5]
            continue
        cand = ok[ok[CLE] <= 1.03 * ok[CLE].min()]
        choix = cand.sort_values("capex_FCFA").iloc[0]
        bord_pv = (choix["PV_kWc"] == grille["PV_kWc"].max()) and not pv_max
        bord_bat = choix["Bat_kWh"] == grille["Bat_kWh"].max()
        if not (bord_pv or bord_bat):
            break
        if bord_pv:
            m_pv = m_pv + [m_pv[-1] * 1.3, m_pv[-1] * 1.7]
        if bord_bat:
            m_bat = m_bat + [m_bat[-1] * 1.3, m_bat[-1] * 1.7]
    if choix is None:
        raise ValueError("Aucun dimensionnement trouvé.")

    kwc, cap = int(choix["PV_kWc"]), int(choix["Bat_kWh"])

    # --- Validation du couple retenu : règles, et IA si demandé ---
    pilotages = [("Règles", None)]
    if valider_mpc:
        pilotages.append(("IA (MPC + RF)", prevoir_rf_hybride))
    essais = {}
    for nom, prev in pilotages:
        essais[nom] = executer(nom, prev, kwc=kwc, cap_kwh=cap, p_gen=p_gen)
    ok_c = {k: v for k, v in essais.items()
            if v[1]["non_servie_kwh"].sum() <= 0.001 * energie}
    nom_ret = min(ok_c or essais, key=lambda k: essais[k][0][CLE])
    res, log = essais[nom_ret]
    if not ok_c:
        avertissements.append("Aucun pilotage ne garantit la continuité sur l'année simulée.")

    # --- Référence diesel seul ---
    if groupe_possede and p_gen >= pointe:
        p_dsl, capex_dsl = p_gen, 0.0
    else:
        p_dsl = 1.2 * pointe
        capex_dsl = ECO["capex_gen"] * p_dsl
    ref = bilan_diesel(ch_periode, p_dsl, PRIX_DIESEL, ECO)

    # --- Devis ---
    nb_pan = math.ceil(kwc * 1000 / PV_MODULE_W)
    n_ond, cal_ond = onduleurs_pv(kwc)
    l_pan = nb_pan * PV_MODULE_FCFA
    l_ond = n_ond * cal_ond * ONDULEUR_FCFA_KW
    l_pose = (l_pan + l_ond) * (FACTEUR_INSTALL - 1)
    l_bat = ECO["capex_bat"] * cap
    devis = pd.DataFrame([
        {"Désignation": f"Panneau PV {PV_MODULE_W} W", "Quantité": nb_pan,
         "Prix unitaire": PV_MODULE_FCFA, "Montant": l_pan},
        {"Désignation": f"Onduleur PV {cal_ond} kW", "Quantité": n_ond,
         "Prix unitaire": cal_ond * ONDULEUR_FCFA_KW, "Montant": l_ond},
        {"Désignation": "Structure, câblage, protections, pose", "Quantité": 1,
         "Prix unitaire": round(l_pose), "Montant": l_pose},
        {"Désignation": "Batterie lithium (kWh)", "Quantité": cap,
         "Prix unitaire": ECO["capex_bat"], "Montant": l_bat},
        {"Désignation": f"Groupe électrogène {p_gen:.0f} kW "
                        + ("(existant, fourni par le client)" if groupe_possede else "(neuf)"),
         "Quantité": 1, "Prix unitaire": round(capex_gen_hyb), "Montant": capex_gen_hyb}])
    capex = float(devis["Montant"].sum())

    # --- Retour sur investissement (simple) ---
    c_pv = l_pan + l_ond + l_pose
    heures_g = int((log["p_g"] > 0).sum())
    expl_hyb = res["carburant_FCFA"] + ECO["om_gen_h"] * heures_g + ECO["om_pv"] * c_pv
    expl_dsl = ref["carburant_FCFA"] + ECO["om_gen_h"] * int((ch_periode > 0).sum())
    economie = expl_dsl - expl_hyb
    surcout = capex - capex_dsl
    retour = max(0.0, surcout / economie) if economie > 0 else None

    if p_gen < pointe:
        avertissements.append(
            f"Le groupe ({p_gen:.0f} kW) est plus petit que la pointe ({pointe:.0f} kW) : "
            "la batterie doit couvrir la différence, ce qui augmente son coût.")
    avertissements.append(
        "La référence « diesel seul » suppose un groupe neuf à 120 % de la pointe qui "
        "alimente tout le site ; elle est défavorable au diesel, donc le retour affiché "
        "peut être optimiste. Comparez avec la consommation réelle de carburant du client.")
    avertissements.append(
        "La charge est un profil type, pas un relevé réel : le résultat est une "
        "estimation indicative, à confirmer par une étude sur site.")

    perf = []
    for nom, (r, lg) in essais.items():
        perf.append({"Pilotage": nom, "Diesel (L/an)": r["diesel_L/an"],
                     "Coût du kWh": fmt(r[CLE]), "Heures de secours": int((lg["mode"] == 2).sum()),
                     "Non servi (kWh)": round(lg["non_servie_kwh"].sum())})
    perf.append({"Pilotage": "Diesel seul", "Diesel (L/an)": ref["diesel_L/an"],
                 "Coût du kWh": fmt(ref[CLE]), "Heures de secours": 0, "Non servi (kWh)": 0})
    performance = pd.DataFrame(perf)

    tab, prevu_h, reel_h = prevision_jours(kwc)
    prod = pd.Series(p_pv_arr * kwc / 100, index=df.index)
    quotidien = prod.resample("D").sum().iloc[:-1]
    mensuel = quotidien.groupby(quotidien.index.month).mean()

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    x = np.arange(len(reel_h)) / 24
    ax[0].plot(x, reel_h, label="mesuré")
    ax[0].plot(x, prevu_h, label="prévu (IA)")
    ax[0].set_xlabel("jours"); ax[0].set_ylabel("puissance PV (kW)")
    ax[0].set_title("Prévision à 24 h (7 derniers jours)"); ax[0].legend()
    ax[1].bar(mensuel.index, mensuel.values)
    ax[1].set_xlabel("mois"); ax[1].set_ylabel("kWh/jour")
    ax[1].set_title("Production PV moyenne par mois")
    fig.tight_layout()

    return {
        "site": dict(SITE), "kwh_jour": kwh_jour, "pointe_kw": pointe,
        "profil": profil, "heures": heures, "h_debut": h_debut,
        "kwc": kwc, "nb_panneaux": nb_pan, "onduleurs": (n_ond, cal_ond),
        "bat_kwh": cap, "groupe_kw": p_gen, "groupe_possede": groupe_possede,
        "devis": devis, "capex": capex, "capex_diesel_seul": capex_dsl,
        "retour_ans": retour, "pilotage_retenu": nom_ret,
        "performance": performance,
        "reduction_diesel_pct": 100 * (1 - res["diesel_L/an"] / ref["diesel_L/an"]),
        "diesel_L_an": res["diesel_L/an"], "diesel_seul_L_an": ref["diesel_L/an"],
        "vie_batterie_ans": res["vie_bat_ans"], "lcoe": res[CLE], "lcoe_diesel": ref[CLE],
        "prevision_7j": tab, "prod_moyenne_kwh_jour": float(quotidien.mean()),
        "figure": fig, "avertissements": avertissements,
        "monnaie": MONNAIE,
    }


def etude_site(ville, kwh_jour, profil="village", prix_diesel=705,
               heures=24, h_debut=0, p_gen_client=0, groupe_possede=False,
               pv_max=None, valider_mpc=False):
    """Étude complète. Un seul calcul à la fois (verrou). Renvoie un dictionnaire."""
    with DEVERROU:
        return _etude_site(ville, kwh_jour, profil, prix_diesel, heures, h_debut,
                           p_gen_client, groupe_possede, pv_max, valider_mpc)


def devis_excel(res):
    """Devis au format .xlsx (octets), prêt pour un bouton de téléchargement."""
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as w:
        d = res["devis"].copy()
        d.loc[len(d)] = ["MONTANT TOTAL (FCFA)", "", "", res["capex"]]
        d.to_excel(w, index=False, sheet_name="Devis")
    return tampon.getvalue()


def rapport_texte(res):
    """Rapport lisible en texte (utile dans Colab ou pour un test rapide)."""
    s = res["site"]
    n_ond, cal = res["onduleurs"]
    L = [f"SITE : {s['nom']} ({s['lat']:.2f}, {s['lon']:.2f}) | {s['fuseau']}",
         f"CHARGE : {res['kwh_jour']:.0f} kWh/jour | pointe {res['pointe_kw']:.0f} kW | "
         f"profil '{res['profil']}'", "",
         "=== DIMENSIONNEMENT ===",
         f"Panneaux : {res['kwc']} kWc ({res['nb_panneaux']} panneaux de {PV_MODULE_W} W)",
         f"Onduleurs PV : {n_ond} x {cal} kW",
         f"Batterie lithium : {res['bat_kwh']} kWh",
         f"Groupe : {res['groupe_kw']:.0f} kW", "", "=== DEVIS ==="]
    aff = res["devis"].copy()
    for c in ("Prix unitaire", "Montant"):
        aff[c] = aff[c].map(fmt)
    L += [aff.to_string(index=False), f"MONTANT TOTAL : {fmt(res['capex'])}"]
    if res["retour_ans"] is None:
        L.append("Retour sur investissement : aucun (le diesel seul reste moins cher)")
    else:
        L.append(f"Retour sur investissement : {res['retour_ans']:.1f} an(s)")
    L += ["", "=== PERFORMANCE ===", res["performance"].to_string(index=False),
          f"Réduction de diesel : {res['reduction_diesel_pct']:.1f} %", "",
          "=== PRÉVISION SOLAIRE (7 jours) ===", res["prevision_7j"].to_string(), ""]
    L += ["! " + a for a in res["avertissements"]]
    return "\n".join(L)
