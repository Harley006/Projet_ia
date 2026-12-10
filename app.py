import re
import streamlit as st
import matplotlib.pyplot as plt
import moteur
from moteur import etude_site, devis_excel, fmt, PROFILS

st.set_page_config(page_title="Micro-réseau solaire hybride", layout="wide")
st.title("Dimensionnement d'un micro-réseau solaire hybride")
st.caption("Panneaux + batterie lithium + groupe électrogène. "
           "Estimation indicative, à confirmer par une étude sur site.")

with st.form("saisie"):
    c1, c2 = st.columns(2)
    with c1:
        ville = st.text_input("Ville (ex : Libreville, Gabon)", "Libreville, Gabon")
        conso = st.number_input("Consommation (kWh par jour)", min_value=1.0, value=360.0)
        profil = st.selectbox("Type de site", list(PROFILS))
        prix = st.number_input("Prix du diesel (FCFA/L)", min_value=1.0, value=705.0)
    with c2:
        heures = st.slider("Heures de service par jour", 1, 24, 24)
        h_debut = st.slider("Début du service (heure)", 0, 23, 0)
        p_gen = st.number_input("Groupe du client (kW, 0 = choix automatique)",
                                min_value=0.0, value=0.0)
        possede = st.checkbox("Le client possède déjà ce groupe")
        mpc = st.checkbox("Comparer avec le pilotage IA (MPC) : plus long (5 à 15 min)")
    envoi = st.form_submit_button("Calculer")

if envoi:
    try:
        with st.spinner("Calcul en cours (1 à 5 minutes, un seul calcul à la fois)..."):
            res = etude_site(ville, conso, profil, prix, heures=heures, h_debut=h_debut,
                             p_gen_client=p_gen, groupe_possede=possede, valider_mpc=mpc)
        st.session_state["res"] = res
        st.session_state["nom"] = re.sub(r"\W+", "_", ville.lower())
    except Exception as e:
        st.session_state.pop("res", None)
        st.error(f"Calcul impossible : {e}")

res = st.session_state.get("res")
if res:
    pays = res["site"]["pays"]
    moteur.definir_monnaie(pays if pays in moteur.MONNAIE_PAYS else "Gabon")
    n_ond, cal = res["onduleurs"]
    s = res["site"]
    st.subheader(f"{s['nom']}  ({s['lat']:.2f}, {s['lon']:.2f})")

    st.markdown("### Dimensionnement")
    a, b, c, d = st.columns(4)
    a.metric("Panneaux", f"{res['kwc']} kWc", f"{res['nb_panneaux']} panneaux")
    b.metric("Onduleurs PV", f"{n_ond} × {cal} kW")
    c.metric("Batterie lithium", f"{res['bat_kwh']} kWh")
    d.metric("Groupe", f"{res['groupe_kw']:.0f} kW", "existant" if res["groupe_possede"] else "neuf")

    st.markdown("### Devis")
    aff = res["devis"].copy()
    for col in ("Prix unitaire", "Montant"):
        aff[col] = aff[col].map(fmt)
    st.dataframe(aff, hide_index=True, width="stretch")
    e, f_, g = st.columns(3)
    e.metric("Montant total", fmt(res["capex"]))
    f_.metric("Retour sur investissement",
              "aucun" if res["retour_ans"] is None else f"{res['retour_ans']:.1f} an(s)")
    g.metric("Coût du kWh", fmt(res["lcoe"]), f"diesel seul : {fmt(res['lcoe_diesel'])}",
             delta_color="off")
    st.download_button("Télécharger le devis (Excel)", devis_excel(res),
                       file_name=f"devis_{st.session_state['nom']}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    st.markdown("### Performance sur un an")
    st.dataframe(res["performance"], hide_index=True, width="stretch")
    st.write(f"Réduction de diesel : **{res['reduction_diesel_pct']:.1f} %** "
             f"(pilotage retenu : {res['pilotage_retenu']}) · "
             f"durée de vie estimée de la batterie : {res['vie_batterie_ans']} ans")

    st.markdown("### Prévision solaire")
    st.pyplot(res["figure"])
    plt.close(res["figure"])
    st.dataframe(res["prevision_7j"], width="stretch")
    st.write(f"Production moyenne : {res['prod_moyenne_kwh_jour']:.0f} kWh/jour")

    for msg in res["avertissements"]:
        st.warning(msg)
