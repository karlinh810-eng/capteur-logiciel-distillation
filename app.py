"""Tableau de bord – capteur logiciel pour colonne de distillation (projet P2).
Lancement : streamlit run app.py
Hypothèses de travail (à valider avec l'encadrant) : retard de l'analyseur, limite de qualité."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error

URL = "https://raw.githubusercontent.com/hkaneko1985/adaptive_soft_sensors/master/debutanizer_y_10.csv"
# Hors-ligne : URL = "debutanizer_y_10.csv" (fichier placé à côté de app.py)
RETARDS = [5, 10, 15, 20, 25]
NOMS = {"x1": "Température de tête", "x2": "Pression de tête", "x3": "Débit de reflux",
        "x4": "Débit vers procédé suivant", "x5": "Température 6e plateau",
        "x6": "Température de fond I", "x7": "Température de fond II"}
X_COLS = list(NOMS)
PAS, W = 40, 700


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def ajouter_retards(data):
    out = {}
    for c in X_COLS:
        out[c] = data[c]
        for k in RETARDS:
            out[f"{c}_lag{k}"] = data[c].shift(k)
    X = pd.DataFrame(out, index=data.index)
    return X[X.notna().all(axis=1)]


def ajuste_pls(Xt, yt, Xv, yv, cols=None, k=None):
    cols = list(Xt.columns) if cols is None else cols
    sc = StandardScaler().fit(Xt[cols])
    if k is None:
        k = min(range(1, 16), key=lambda kk: rmse(
            yv, PLSRegression(n_components=kk, scale=False).fit(sc.transform(Xt[cols]), yt)
            .predict(sc.transform(Xv[cols])).ravel()))
    m = PLSRegression(n_components=k, scale=False).fit(sc.transform(Xt[cols]), yt)
    return {"sc": sc, "pls": m, "cols": cols, "k": k}


def predit(mod, X):
    return mod["pls"].predict(mod["sc"].transform(X[mod["cols"]])).ravel()


def plus_longue_serie(s):
    v, best, cur = s.values, 1, 1
    for i in range(1, len(v)):
        cur = cur + 1 if v[i] == v[i - 1] else 1
        best = max(best, cur)
    return best


def detecte_gel(serie, debut, fenetre):
    v = serie.values
    for p in range(max(debut, fenetre - 1), len(v)):
        if np.all(v[p - fenetre + 1:p + 1] == v[p]):
            return p
    return None


@st.cache_resource(show_spinner="Entraînement du capteur logiciel…")
def preparer():
    df = pd.read_csv(URL, index_col=0)
    X_all = ajouter_retards(df)
    y_all = df["y"].loc[X_all.index]
    n = len(X_all)
    i_tr, i_va = int(0.6 * n), int(0.8 * n)
    Xtr, ytr = X_all.iloc[:i_tr], y_all.iloc[:i_tr]
    Xva, yva = X_all.iloc[i_tr:i_va], y_all.iloc[i_tr:i_va]
    base = ajuste_pls(Xtr, ytr, Xva, yva)
    secours = {c: ajuste_pls(Xtr, ytr, Xva, yva, cols=[k for k in Xtr.columns if k.split("_lag")[0] != c])
               for c in X_COLS}
    pos = {nom: i for i, nom in enumerate(df.index)}
    fin_tr = pos[Xtr.index[-1]]
    fen = {c: max(12, plus_longue_serie(df[c].iloc[:fin_tr + 1]) + 5) for c in X_COLS}
    e_val = pd.Series(yva.values - predit(base, Xva)).rolling(60).mean().dropna()
    return dict(df=df, X_all=X_all, y_all=y_all, i_va=i_va, base=base, secours=secours, pos=pos,
                fen=fen, seuil_q=float(np.percentile(ytr, 85)),
                seuil_d=float(abs(e_val.mean()) + 3 * e_val.std()))


M = preparer()
df, X_all, y_all, i_va, base = M["df"], M["X_all"], M["y_all"], M["i_va"], M["base"]
X_test_idx = X_all.index[i_va:]
pos0 = M["pos"][X_test_idx[0]]
n_test = len(X_test_idx)
y_t = y_all.iloc[i_va:].values

# ------------------------------------------------------------------ barre latérale
st.set_page_config(page_title="Capteur logiciel – distillation", layout="wide")
sb = st.sidebar
sb.header("Simulation")
t = sb.slider("Instant courant (échantillon du test)", 60, n_test - 1, 200, key="t")
sb.subheader("Panne ou dérive d'un capteur")
capteur = sb.selectbox("Capteur concerné", ["Aucun"] + X_COLS, key="capteur",
                       format_func=lambda c: c if c == "Aucun" else f"{c} – {NOMS[c]}")
type_panne = sb.selectbox("Type", ["Figé", "Biais constant", "Dérive progressive"], key="panne")
debut = sb.slider("Début de la panne (échantillon du test)", 0, n_test - 1, 80, key="debut")
amp = sb.slider("Amplitude (biais ou dérive totale, échelle 0–1)", -0.3, 0.3, -0.15, 0.01, key="amp")
sb.subheader("Protections")
repli = sb.checkbox("Repli automatique (capteur figé)", True, key="repli")
reest = sb.checkbox("Ré-estimation du modèle (dérive)", False, key="reest")
delai = sb.number_input("Retard de l'analyseur (échantillons) – hypothèse", 1, 40, 10, key="delai")
seuil_q = sb.slider("Limite de qualité (échelle 0–1)", 0.1, 0.8, round(M["seuil_q"], 2), 0.01, key="seuil_q")

# ------------------------------------------------------------------ simulation de la panne
d = df.copy()
if capteur != "Aucun":
    p_deb = pos0 + debut
    reste = len(d) - p_deb
    if type_panne == "Figé":
        d.loc[d.index[p_deb:], capteur] = df[capteur].iloc[p_deb - 1]
    elif type_panne == "Biais constant":
        d.loc[d.index[p_deb:], capteur] = df[capteur].iloc[p_deb:].values + amp
    else:
        d.loc[d.index[p_deb:], capteur] = df[capteur].iloc[p_deb:].values + np.linspace(0, amp, reste)
X_f = ajouter_retards(d)
X_f_test = X_f.loc[X_test_idx]
p_princ = predit(base, X_f_test)

# détection des capteurs figés (règle : valeur strictement identique trop longtemps)
# x4 (débit vers le procédé suivant) reste naturellement constant : la règle y donnerait de fausses alarmes
NON_SURVEILLES = {"x4"}
det = {c: (None if c in NON_SURVEILLES else detecte_gel(d[c], pos0, M["fen"][c])) for c in X_COLS}
pos_cibles = np.array([M["pos"][i] for i in X_test_idx])
p_final = p_princ.copy()
if reest:
    for deb in range(0, n_test, PAS):
        fin_lab = i_va + deb - int(delai)
        deb_lab = max(0, fin_lab - W + 1)
        Xw, yw = X_f.iloc[deb_lab:fin_lab + 1], y_all.iloc[deb_lab:fin_lab + 1]
        mod = ajuste_pls(Xw, yw, Xw, yw, k=base["k"])
        bloc = X_f_test.iloc[deb:deb + PAS]
        p_final[deb:deb + len(bloc)] = predit(mod, bloc)
modele_actif = "Modèle principal"
if repli:
    for c in X_COLS:
        if det[c] is not None and det[c] <= pos_cibles[t]:
            p_sec = predit(M["secours"][c], X_f_test)
            p_final = np.where(pos_cibles >= det[c], p_sec, p_final)
            modele_actif = f"Modèle de secours (sans {c})"

# surveillance de la dérive : erreur glissante sur les analyses déjà reçues
e_glis = pd.Series(y_t - p_final).rolling(60).mean().shift(int(delai))
alerte_derive = bool(pd.notna(e_glis.iloc[t]) and abs(e_glis.iloc[t]) > M["seuil_d"])
alerte_qualite = bool(p_final[t] > seuil_q)

# ------------------------------------------------------------------ affichage
st.title("Capteur logiciel – composition du produit de distillation")
st.caption("Jeu Debutanizer Column (échelle 0–1). Les valeurs de y « réel » sont les résultats de l'analyseur, utilisés ici comme référence.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Teneur estimée en butane (ŷ)", f"{p_final[t]:.3f}")
c2.metric("Limite de qualité", f"{seuil_q:.2f}")
c3.metric("Modèle actif", modele_actif)
c4.metric("Écart ŷ − y (analyse du jour)", f"{p_final[t] - y_t[t]:+.3f}")

if alerte_qualite:
    st.error("ALERTE QUALITÉ : la teneur estimée dépasse la limite. Action requise sur la colonne.")
else:
    st.success("Qualité conforme : la teneur estimée est sous la limite.")
if alerte_derive:
    st.warning("ALERTE DÉRIVE : l'erreur moyenne du capteur logiciel dépasse le seuil. Vérifier les capteurs ou ré-estimer le modèle.")

fen_aff = 200
a = max(0, t - fen_aff)
x = np.arange(a, t + 1)
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
ax[0].plot(x, y_t[a:t + 1], color="gray", lw=1.2, label="y réel (analyseur)")
ax[0].plot(x, p_final[a:t + 1], color="tab:blue", lw=1.1, label="ŷ capteur logiciel")
ax[0].axhline(seuil_q, color="red", ls="--", label="limite de qualité")
hors = np.where(p_final[a:t + 1] > seuil_q)[0]
ax[0].scatter(x[hors], p_final[a:t + 1][hors], color="red", s=8, zorder=3)
if capteur != "Aucun" and debut >= a:
    ax[0].axvline(debut, color="orange", ls=":", label=f"début panne {capteur}")
ax[0].set_ylabel("Teneur en butane"); ax[0].legend(loc="upper left", fontsize=8); ax[0].grid(alpha=.3)
ax[1].plot(x, e_glis.iloc[a:t + 1], color="tab:purple", label="erreur moyenne glissante")
ax[1].axhline(M["seuil_d"], color="red", ls="--"); ax[1].axhline(-M["seuil_d"], color="red", ls="--", label="seuil de dérive")
ax[1].set_xlabel("Échantillon (période de test)"); ax[1].set_ylabel("y − ŷ"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout()
st.pyplot(fig)

st.subheader("État des capteurs")
lignes = []
for c in X_COLS:
    figé = det[c] is not None and det[c] <= pos_cibles[t]
    lignes.append({"Capteur": f"{c} – {NOMS[c]}", "Valeur (0–1)": round(float(d[c].iloc[pos0 + t]), 3),
                   "Statut": "DÉFAILLANT (figé)" if figé else ("OK (non surveillé)" if c in NON_SURVEILLES else "OK")})
st.dataframe(pd.DataFrame(lignes).set_index("Capteur"))

with st.expander("Hypothèses et limites"):
    st.markdown(
        "- Le capteur est un PLS construit uniquement avec des mesures faciles ; son R² sur le test est modeste (≈ 0,4), "
        "comme discuté dans le rapport.\n"
        "- Le repli ne détecte que les capteurs **figés** ; un biais ou une dérive ne sont repérés que par l'alerte de dérive globale.\n"
        "- Le capteur x4 reste naturellement constant sur de longues périodes : il n'est pas surveillé par la règle du capteur figé.\n"
        "- Retard de l'analyseur et limite de qualité : **hypothèses de travail**, à confirmer avec l'encadrant.")
