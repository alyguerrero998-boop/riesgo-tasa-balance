"""
Riesgo de tasa de interes del balance bancario (IRRBB).

Etapas:
    1. Estimacion del beta de los depositos a la vista con un modelo de ajuste parcial.
    2. Brecha de repreciacion por bandas de tiempo.
    3. Valor economico del capital (EVE) y su cambio bajo seis choques estandar,
       con prepago hipotecario que depende de la tasa.
    4. Duracion y convexidad frente a revaluacion completa.
    5. Margen financiero a 12 meses (NII) bajo choques paralelos; efecto del beta.
    6. Simulacion Monte Carlo con un modelo de Vasicek calibrado: NII en riesgo y
       EVE en riesgo.

Requiere haber corrido antes:  python src/generar_datos.py
Uso (desde la raiz del repositorio):  python src/analisis.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import generar_datos as gen

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
DIR_RES = RAIZ / "resultados"
DIR_RES.mkdir(exist_ok=True)

# ---- supuestos del analisis (ver documento teorico, seccion 5) ----
CHOQUE_PARALELO = 0.02      # +/- 200 pb
CHOQUE_CORTO = 0.03         # +/- 300 pb en el extremo corto
CHOQUE_LARGO = 0.015        # +/- 150 pb en el extremo largo
UMBRAL_ATIPICO = 0.15       # 15 % del capital de nivel 1
HORIZONTE_NII = 12          # meses
N_SIM = 20_000
SEMILLA = 11
BANDAS = [0, 1, 3, 6, 12, 24, 36, 60, 120, 10_000]
ETIQ_BANDAS = ["<= 1 m", "1-3 m", "3-6 m", "6-12 m", "1-2 a", "2-3 a", "3-5 a", "5-10 a", "> 10 a"]


def cargar():
    tasas = pd.read_csv(DIR_DATOS / "tasas_mensuales.csv", parse_dates=["fecha"])
    pos = pd.read_csv(DIR_DATOS / "posiciones_balance.csv")
    with open(DIR_DATOS / "supuestos_simulacion.json", encoding="utf-8") as f:
        sup = json.load(f)
    return tasas, pos, sup


# --------------------------------------------------------------------------
# Curva y choques
# --------------------------------------------------------------------------
class Curva:
    def __init__(self, r0_pct):
        self.r0 = r0_pct

    def y(self, t_anios):
        """Rendimiento cero base, en decimal."""
        return gen.ns_rendimiento(t_anios, self.r0) / 100.0


def choque_escenario(nombre):
    """Cambio en el rendimiento (decimal) como funcion del plazo en anios."""
    Sp, Ss, Sl = CHOQUE_PARALELO, CHOQUE_CORTO, CHOQUE_LARGO
    corto = lambda t: Ss * np.exp(-np.asarray(t) / 4.0)
    largo = lambda t: Sl * (1.0 - np.exp(-np.asarray(t) / 4.0))
    if nombre == "Paralelo al alza":
        return lambda t: Sp * np.ones_like(np.asarray(t, dtype=float))
    if nombre == "Paralelo a la baja":
        return lambda t: -Sp * np.ones_like(np.asarray(t, dtype=float))
    if nombre == "Empinamiento":
        return lambda t: -0.65 * np.abs(corto(t)) + 0.90 * np.abs(largo(t))
    if nombre == "Aplanamiento":
        return lambda t: 0.80 * np.abs(corto(t)) - 0.60 * np.abs(largo(t))
    if nombre == "Corto al alza":
        return lambda t: corto(t)
    if nombre == "Corto a la baja":
        return lambda t: -corto(t)
    raise ValueError(nombre)


ESCENARIOS = ["Paralelo al alza", "Paralelo a la baja", "Empinamiento", "Aplanamiento",
              "Corto al alza", "Corto a la baja"]


# --------------------------------------------------------------------------
# Flujos de cada posicion
# --------------------------------------------------------------------------
def flujos_posicion(fila, d0_pct, cpr=0.0):
    """
    Devuelve (t_meses, interes, principal) de una posicion sensible.
    - bullet: intereses mensuales y principal al vencimiento.
    - reprecio: principal e intereses acumulados en la fecha de reprecio.
    - francesa: amortizacion mensual con prepago (SMM derivado del CPR).
    - lineal (depositos nucleo): vencimiento uniforme en `plazo_meses`.
    """
    M, tasa, n = fila["monto_mdp"], fila["tasa_pct"] / 100.0, int(fila["plazo_meses"])
    im = tasa / 12.0
    tipo = fila["amortizacion"]
    if tipo == "bullet":
        t = np.arange(1, n + 1)
        inter = np.full(n, M * im)
        prin = np.zeros(n); prin[-1] = M
        return t, inter, prin
    if tipo == "reprecio":
        return np.array([n]), np.array([M * im * n]), np.array([M])
    if tipo == "lineal":
        t = np.arange(1, n + 1)
        saldo_ini = M * (1 - (t - 1) / n)
        return t, saldo_ini * im, np.full(n, M / n)
    if tipo == "francesa":
        smm = 1 - (1 - cpr) ** (1 / 12)
        B = M
        t = np.arange(1, n + 1)
        inter, prin = np.zeros(n), np.zeros(n)
        for k in range(n):
            resto = n - k
            pago = B * im / (1 - (1 + im) ** (-resto)) if im > 0 else B / resto
            i_k = B * im
            sch = pago - i_k
            pre = (B - sch) * smm
            inter[k], prin[k] = i_k, sch + pre
            B -= sch + pre
        return t, inter, prin
    raise ValueError(tipo)


def cpr_para(dy_fn, sup):
    """CPR hipotecario: base mas 2 pp por cada 1 pp de baja del rendimiento a 7 anios."""
    p = sup["prepago_hipotecario"]
    dy7 = float(dy_fn(np.array([p["plazo_referencia_anios"]]))[0])
    baja_pp = max(0.0, -dy7 * 100.0)
    cpr = p["cpr_base"] + p["sensibilidad_por_pp_de_baja"] * baja_pp / 100.0
    return float(np.clip(cpr, 0.0, p["cpr_maximo"]))


def valor_presente(pos, curva, d0_pct, sup, dy_fn=None, cpr_fijo=None, devolver_flujos=False):
    """VP de activos y pasivos sensibles bajo un choque dy_fn (decimal) con piso de 0 %."""
    sens = pos[pos["sensible"] == 1]
    cpr = cpr_fijo if cpr_fijo is not None else (
        cpr_para(dy_fn, sup) if dy_fn is not None else sup["prepago_hipotecario"]["cpr_base"])
    vp = {"Activo": 0.0, "Pasivo": 0.0}
    por_producto = {}
    flujos = []
    for _, f in sens.iterrows():
        c = cpr if f["grupo_nii"] == "hipotecaria" else 0.0
        t, inter, prin = flujos_posicion(f, d0_pct, c)
        ta = t / 12.0
        y = curva.y(ta)
        if dy_fn is not None:
            y = np.maximum(y + dy_fn(ta), 0.0)
        df = np.exp(-y * ta)
        v = float(((inter + prin) * df).sum())
        vp[f["lado"]] += v
        por_producto[f["id"]] = v
        flujos.append((f, t, inter, prin))
    eve = vp["Activo"] - vp["Pasivo"]
    out = {"VP_activos": vp["Activo"], "VP_pasivos": vp["Pasivo"], "EVE": eve, "por_producto": por_producto}
    if devolver_flujos:
        out["flujos"] = flujos
    return out


# --------------------------------------------------------------------------
# Margen financiero a 12 meses
# --------------------------------------------------------------------------
def grupos_nii(pos, sup, beta, alfa_pp, lam):
    g = {}
    for nombre, par in sup["modelo_nii"].items():
        sub = pos[pos["grupo_nii"] == nombre]
        monto = float(sub["monto_mdp"].sum())
        tasa0 = float((sub["monto_mdp"] * sub["tasa_pct"]).sum() / monto / 100.0)
        lado = sub["lado"].iloc[0]
        g[nombre] = dict(par, monto=monto, tasa0=tasa0, signo=1.0 if lado == "Activo" else -1.0)
    g["nmd"].update(beta=beta, alfa=alfa_pp / 100.0, lam=lam)
    return g


def nii_12m(r_fut, hist, grupos, meses=HORIZONTE_NII):
    """
    NII de los proximos `meses` (millones de MXN) para cada trayectoria de la tasa
    de mercado r_fut (n x meses, decimal). `hist` son los ultimos 3 valores de la tasa
    (el ultimo es la tasa actual).
    """
    n = r_fut.shape[0]
    H = len(hist)
    full = np.hstack([np.tile(hist, (n, 1)), r_fut])
    total = np.zeros(n)
    for g in grupos.values():
        monto, signo = g["monto"], g["signo"]
        if g["tipo"] == "variable":
            f, sp = g["f"], g["spread_pp"] / 100.0
            tasa0_unif = None
            for t in range(1, meses + 1):
                ventana = full[:, H + t - f: H + t].mean(axis=1)
                total += signo * monto * (ventana + sp) / 12.0
        elif g["tipo"] == "fijo":
            q, sp = g["q"], g["spread_nuevo_pp"] / 100.0
            tasa = np.full(n, g["tasa0"])
            for t in range(1, meses + 1):
                tasa = (1 - q) * tasa + q * (r_fut[:, t - 1] + sp)
                total += signo * monto * tasa / 12.0
        else:  # nmd, ajuste parcial
            d = np.full(n, g["tasa0"])
            for t in range(1, meses + 1):
                d = d + g["lam"] * (g["alfa"] + g["beta"] * r_fut[:, t - 1] - d)
                total += signo * monto * d / 12.0
    return total


# --------------------------------------------------------------------------
# Estimacion
# --------------------------------------------------------------------------
def estimar_beta(tasas):
    """d_t - d_{t-1} = c0 + c1 d_{t-1} + c2 r_t + e  ->  lambda = -c1, beta = c2/lambda, alfa = c0/lambda."""
    d = tasas["tasa_depositos_vista"].to_numpy()
    r = tasas["tasa_mercado"].to_numpy()
    y = d[1:] - d[:-1]
    X = np.column_stack([np.ones(len(y)), d[:-1], r[1:]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    s2 = res @ res / (len(y) - 3)
    cov = s2 * np.linalg.inv(X.T @ X)

    def transf(c):
        lam = -c[1]
        return np.array([c[2] / lam, c[0] / lam, lam])
    est = transf(coef)
    J = np.zeros((3, 3)); h = 1e-6
    for j in range(3):
        e = np.zeros(3); e[j] = h
        J[:, j] = (transf(coef + e) - transf(coef - e)) / (2 * h)
    se = np.sqrt(np.diag(J @ cov @ J.T))
    r2 = 1 - (res @ res) / (((y - y.mean()) ** 2).sum())
    return est, se, float(np.sqrt(s2)), float(r2)


def calibrar_vasicek(tasas):
    """Delta r_t = a0 + phi r_{t-1} + e; a = -phi (mensual), theta = -a0/phi, sigma = sd(e). Tasas en decimal."""
    r = tasas["tasa_mercado"].to_numpy() / 100.0
    y = r[1:] - r[:-1]
    X = np.column_stack([np.ones(len(y)), r[:-1]])
    (a0, phi), *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ np.array([a0, phi])
    a = -phi
    theta = a0 / a
    return float(a), float(theta), float(res.std(ddof=2))


def main() -> None:
    tasas, pos, sup = cargar()
    rng = np.random.default_rng(SEMILLA)
    resumen = {}
    r0 = float(tasas["tasa_mercado"].iloc[-1])
    d0 = float(tasas["tasa_depositos_vista"].iloc[-1])
    curva = Curva(r0)
    T1 = sup["capital_nivel_1_mdp"]
    sens = pos[pos["sensible"] == 1]

    # ---- 1. beta de depositos ----
    est, se, sig, r2 = estimar_beta(tasas)
    beta, alfa, lam = est
    ver = sup["parametros_verdaderos_depositos"]
    tabla_beta = pd.DataFrame({
        "parametro": ["beta (traspaso a la tasa de mercado)", "alfa (pp)", "lambda (ajuste mensual)"],
        "estimado": [beta, alfa, lam], "error_estandar": se,
        "verdadero": [ver["beta"], ver["alfa_pp"], ver["lambda_mensual"]]})
    tabla_beta["verdadero_en_IC95"] = (np.abs(tabla_beta.estimado - tabla_beta.verdadero) <= 1.96 * tabla_beta.error_estandar)
    tabla_beta.round(4).to_csv(DIR_RES / "beta_depositos.csv", index=False)
    resumen["beta"] = {"estimado": float(beta), "ee": float(se[0]), "alfa_pp": float(alfa), "lambda": float(lam),
                       "sigma_residual_pp": sig, "r2": r2,
                       "beta_largo_plazo_vs_corto": float(beta)}

    # ---- 2. brecha de repreciacion ----
    base = valor_presente(pos, curva, d0, sup, devolver_flujos=True)
    filas_g = []
    gap = np.zeros(len(BANDAS) - 1); act = np.zeros_like(gap); pas = np.zeros_like(gap)
    for f, t, inter, prin in base["flujos"]:
        idx = np.digitize(t, BANDAS[1:], right=True)
        for k, p_ in zip(idx, prin):
            (act if f["lado"] == "Activo" else pas)[k] += p_
    gap = act - pas
    tg = pd.DataFrame({"banda": ETIQ_BANDAS, "activos": act, "pasivos": pas, "brecha": gap,
                       "brecha_acumulada": np.cumsum(gap)})
    tg.round(1).to_csv(DIR_RES / "brecha_repreciacion.csv", index=False)
    resumen["brecha"] = tg.round(1).to_dict(orient="records")
    medios = np.array([0.5, 2, 4.5, 9])
    resumen["brecha_12m"] = float(gap[:4].sum())

    # ---- 3. EVE y choques estandar ----
    eve0 = base["EVE"]
    resumen["eve_base"] = {"EVE": eve0, "VP_activos": base["VP_activos"], "VP_pasivos": base["VP_pasivos"],
                           "capital_nivel_1": T1, "umbral": UMBRAL_ATIPICO * T1,
                           "activos_sensibles": float(sens[sens.lado == "Activo"].monto_mdp.sum()),
                           "pasivos_sensibles": float(sens[sens.lado == "Pasivo"].monto_mdp.sum())}
    filas_e = []
    for nom in ESCENARIOS:
        fn = choque_escenario(nom)
        v = valor_presente(pos, curva, d0, sup, dy_fn=fn)
        filas_e.append({"escenario": nom, "EVE": v["EVE"], "dEVE": v["EVE"] - eve0,
                        "dEVE_pct_nivel1": (v["EVE"] - eve0) / T1,
                        "cpr_hipotecario": cpr_para(fn, sup)})
    te = pd.DataFrame(filas_e)
    te["atipico"] = (-te["dEVE"] > UMBRAL_ATIPICO * T1)
    te.round(4).to_csv(DIR_RES / "eve_escenarios.csv", index=False)
    resumen["eve_escenarios"] = te.round(4).to_dict(orient="records")
    resumen["eve_maximo_perdida"] = float(te["dEVE"].min())

    # ---- 4. duracion y convexidad ----
    h = 1e-4
    vp_m = valor_presente(pos, curva, d0, sup, dy_fn=lambda t: -h * np.ones_like(np.asarray(t, dtype=float)), cpr_fijo=0.05)
    vp_p = valor_presente(pos, curva, d0, sup, dy_fn=lambda t: h * np.ones_like(np.asarray(t, dtype=float)), cpr_fijo=0.05)
    vp_0 = valor_presente(pos, curva, d0, sup, cpr_fijo=0.05)
    def dur_conv(lado):
        P0, Pm, Pp = vp_0[lado], vp_m[lado], vp_p[lado]
        return -(Pp - Pm) / (2 * h * P0), (Pp + Pm - 2 * P0) / (h ** 2 * P0)
    DA, CA = dur_conv("VP_activos"); DL, CL = dur_conv("VP_pasivos")
    PA, PL = vp_0["VP_activos"], vp_0["VP_pasivos"]
    filas_d = []
    for dy in (-0.03, -0.02, -0.01, 0.01, 0.02, 0.03):
        fn = lambda t, dy=dy: dy * np.ones_like(np.asarray(t, dtype=float))
        full = valor_presente(pos, curva, d0, sup, dy_fn=fn)["EVE"] - eve0
        dur = -(DA * PA - DL * PL) * dy
        dur_cv = dur + 0.5 * (CA * PA - CL * PL) * dy ** 2
        filas_d.append({"choque_pb": dy * 1e4, "revaluacion_completa": full, "solo_duracion": dur,
                        "duracion_y_convexidad": dur_cv, "error_duracion_y_convexidad": dur_cv - full})
    td = pd.DataFrame(filas_d)
    td.round(1).to_csv(DIR_RES / "duracion_vs_revaluacion.csv", index=False)
    resumen["duracion"] = {"D_activos": DA, "D_pasivos": DL, "C_activos": CA, "C_pasivos": CL,
                           "brecha_duracion": DA - DL * PL / PA, "VP_activos": PA, "VP_pasivos": PL,
                           "tabla": td.round(1).to_dict(orient="records")}

    # ---- 5. NII a 12 meses ----
    grupos = grupos_nii(pos, sup, beta, alfa, lam)
    hist = tasas["tasa_mercado"].to_numpy()[-3:] / 100.0
    r_flat = np.full((1, HORIZONTE_NII), r0 / 100.0)
    nii0 = float(nii_12m(r_flat, hist, grupos)[0])
    resumen["nii_base"] = nii0
    filas_n = []
    for dpb in (-300, -200, -100, 100, 200, 300):
        dr = dpb / 1e4
        v = float(nii_12m(r_flat + dr, hist, grupos)[0]) - nii0
        aprox = float(sum(gap[j] * dr * (12 - medios[j]) / 12 for j in range(4)))
        filas_n.append({"choque_pb": dpb, "dNII_simulacion": v, "dNII_brecha": aprox,
                        "dNII_pct_nii": v / nii0, "dNII_pct_nivel1": v / T1})
    tn = pd.DataFrame(filas_n)
    tn.round(4).to_csv(DIR_RES / "nii_choques.csv", index=False)
    resumen["nii_choques"] = tn.round(4).to_dict(orient="records")
    # efecto del beta
    filas_b = []
    for b_ in (0.0, 0.15, float(beta), 0.60, 1.0):
        gb = grupos_nii(pos, sup, b_, alfa, lam)
        n0_ = float(nii_12m(r_flat, hist, gb)[0])
        up = float(nii_12m(r_flat + 0.02, hist, gb)[0]) - n0_
        dn = float(nii_12m(r_flat - 0.02, hist, gb)[0]) - n0_
        filas_b.append({"beta": b_, "dNII_mas200": up, "dNII_menos200": dn})
    tb = pd.DataFrame(filas_b)
    tb.round(4).to_csv(DIR_RES / "nii_sensibilidad_beta.csv", index=False)
    resumen["nii_beta"] = tb.round(4).to_dict(orient="records")

    # ---- 6. Monte Carlo (Vasicek) ----
    a, theta, sigma = calibrar_vasicek(tasas)
    z = rng.standard_normal((N_SIM, HORIZONTE_NII))
    rs = np.empty((N_SIM, HORIZONTE_NII)); prev = np.full(N_SIM, r0 / 100.0)
    for t in range(HORIZONTE_NII):
        prev = prev + a * (theta - prev) + sigma * z[:, t]
        rs[:, t] = np.maximum(prev, 0.0)
        prev = rs[:, t]
    dn_sim = nii_12m(rs, hist, grupos) - nii0
    # EVE: cambio de la curva Delta y(tau) = B(tau)/tau * (r_12 - r_0), con B = (1 - e^{-a_anual tau}) / a_anual
    a_anual = a * 12.0
    dr12 = rs[:, -1] - r0 / 100.0
    malla = np.linspace(min(dr12.min(), -0.05) - 0.005, max(dr12.max(), 0.05) + 0.005, 25)
    def dy_vasicek(dr):
        return lambda t: ((1 - np.exp(-a_anual * np.asarray(t))) / a_anual / np.asarray(t)) * dr
    eve_malla = np.array([valor_presente(pos, curva, d0, sup, dy_fn=dy_vasicek(dr))["EVE"] - eve0 for dr in malla])
    deve_sim = np.interp(dr12, malla, eve_malla)
    def es(x, q):  # perdida esperada en la cola inferior (media del q peor)
        c = np.quantile(x, q); return float(x[x <= c].mean())
    mc = {"a_mensual": a, "a_anual": a_anual, "theta_pct": theta * 100, "sigma_mensual_pp": sigma * 100,
          "n_sim": N_SIM,
          "dNII_media": float(dn_sim.mean()), "dNII_desv": float(dn_sim.std()),
          "dNII_p5": float(np.quantile(dn_sim, 0.05)), "dNII_p1": float(np.quantile(dn_sim, 0.01)),
          "dNII_es5": es(dn_sim, 0.05), "prob_dNII_negativo": float((dn_sim < 0).mean()),
          "dEVE_media": float(deve_sim.mean()), "dEVE_desv": float(deve_sim.std()),
          "dEVE_p5": float(np.quantile(deve_sim, 0.05)), "dEVE_p1": float(np.quantile(deve_sim, 0.01)),
          "dEVE_es5": es(deve_sim, 0.05),
          "prob_dEVE_supera_umbral": float((-deve_sim > UMBRAL_ATIPICO * T1).mean()),
          "dr12_media_pp": float(dr12.mean() * 100), "dr12_desv_pp": float(dr12.std() * 100),
          "tasa_12m_p5_pct": float(np.quantile(rs[:, -1], 0.05) * 100), "tasa_12m_p95_pct": float(np.quantile(rs[:, -1], 0.95) * 100)}
    # simulacion historica: ventanas de 12 meses de la tasa de mercado aplicadas a la tasa actual
    r_hist = tasas["tasa_mercado"].to_numpy() / 100.0
    ventanas = np.array([r_hist[t + 1:t + 1 + HORIZONTE_NII] - r_hist[t]
                         for t in range(len(r_hist) - HORIZONTE_NII)])
    rs_h = np.maximum(r0 / 100.0 + ventanas, 0.0)
    dn_h = nii_12m(rs_h, hist, grupos) - nii0
    dr12_h = rs_h[:, -1] - r0 / 100.0
    deve_h = np.interp(dr12_h, malla, eve_malla)
    hs = {"n_ventanas": int(len(ventanas)), "dr12_desv_pp": float(dr12_h.std() * 100),
          "dr12_min_pp": float(dr12_h.min() * 100), "dr12_max_pp": float(dr12_h.max() * 100),
          "dNII_p5": float(np.quantile(dn_h, 0.05)), "dNII_peor": float(dn_h.min()),
          "dNII_media": float(dn_h.mean()),
          "dEVE_p5": float(np.quantile(deve_h, 0.05)), "dEVE_peor": float(deve_h.min()),
          "dEVE_media": float(deve_h.mean()),
          "prob_dEVE_supera_umbral": float((-deve_h > UMBRAL_ATIPICO * T1).mean())}
    resumen["historica"] = hs
    comp = pd.DataFrame([
        {"metodo": f"Vasicek ({N_SIM} trayectorias)", "desv_dr12_pp": mc["dr12_desv_pp"], "dNII_p5": mc["dNII_p5"],
         "dNII_peor": float(dn_sim.min()), "dEVE_p5": mc["dEVE_p5"], "dEVE_peor": float(deve_sim.min())},
        {"metodo": f"Historica ({hs['n_ventanas']} ventanas)", "desv_dr12_pp": hs["dr12_desv_pp"],
         "dNII_p5": hs["dNII_p5"], "dNII_peor": hs["dNII_peor"], "dEVE_p5": hs["dEVE_p5"],
         "dEVE_peor": hs["dEVE_peor"]}])
    comp.round(3).to_csv(DIR_RES / "montecarlo_vs_historica.csv", index=False)
    resumen["montecarlo_vs_historica"] = comp.round(3).to_dict(orient="records")
    resumen["montecarlo"] = mc
    pd.DataFrame([mc]).round(4).to_csv(DIR_RES / "montecarlo_resumen.csv", index=False)
    resumen["supuestos"] = {"choque_paralelo": CHOQUE_PARALELO, "choque_corto": CHOQUE_CORTO,
                            "choque_largo": CHOQUE_LARGO, "umbral": UMBRAL_ATIPICO,
                            "horizonte_meses": HORIZONTE_NII, "r0_pct": r0, "d0_pct": d0}

    # ---- figuras ----
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(tasas.fecha, tasas.tasa_mercado, color="#1f3a5f", lw=1.8, label="Tasa de mercado")
    ax.plot(tasas.fecha, tasas.tasa_depositos_plazo, color="#2e7d32", lw=1.2, label="Depósitos a plazo")
    ax.plot(tasas.fecha, tasas.tasa_depositos_vista, color="#c62828", lw=1.5, label="Depósitos a la vista")
    ax.set_ylabel("Tasa anual (%)"); ax.legend(frameon=False)
    ax.set_title("Tasa de mercado y tasas de depósitos (historia simulada)")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig1_tasas.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(ETIQ_BANDAS))
    ax.bar(x, gap, color=["#2e7d32" if v >= 0 else "#c62828" for v in gap], width=0.65, label="Brecha por banda")
    ax.plot(x, np.cumsum(gap), color="#1f3a5f", marker="o", lw=1.6, label="Brecha acumulada")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(ETIQ_BANDAS, fontsize=8)
    ax.set_ylabel("Millones de MXN"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Brecha de repreciación por banda de tiempo")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig2_brecha.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    vals = te["dEVE_pct_nivel1"].to_numpy() * 100
    ax.barh(te["escenario"], vals, color=["#c62828" if v < 0 else "#2e7d32" for v in vals])
    ax.axvline(-UMBRAL_ATIPICO * 100, color="#c62828", ls="--", lw=1.2)
    ax.text(-UMBRAL_ATIPICO * 100 + 0.2, 5.35, "umbral −15 %", color="#c62828", fontsize=8, ha="left")
    ax.axvline(0, color="gray", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Cambio del EVE (% del capital de nivel 1)")
    ax.set_title("Cambio del valor económico del capital por escenario")
    fig.tight_layout(); fig.savefig(DIR_RES / "fig3_eve_escenarios.png", dpi=160); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.9))
    for ax_, x_v, x_h, tit in ((axs[0], dn_sim, dn_h, "Cambio del NII a 12 meses"),
                               (axs[1], deve_sim, deve_h, "Cambio del EVE a 12 meses")):
        ax_.hist(x_v, bins=60, density=True, color="#1f3a5f", alpha=0.75, label="Vasicek")
        ax_.hist(x_h, bins=14, density=True, histtype="step", color="#c62828", lw=1.6, label="Historia")
        ax_.set_title(tit); ax_.set_xlabel("Millones de MXN"); ax_.set_ylabel("Densidad")
    axs[1].axvline(-UMBRAL_ATIPICO * T1, color="gray", ls=":", lw=1.2)
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(DIR_RES / "fig4_montecarlo.png", dpi=160); plt.close(fig)

    with open(DIR_RES / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False, default=float)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("beta:", tabla_beta.round(4).to_string(index=False)); print()
    print(tg.round(0).to_string(index=False)); print()
    print("EVE base", round(eve0), "VP A", round(base["VP_activos"]), "VP P", round(base["VP_pasivos"]))
    print(te.round(3).to_string(index=False)); print()
    print("Dur A", round(DA, 2), "Dur L", round(DL, 2), "Conv A", round(CA, 1), "Conv L", round(CL, 1))
    print(td.round(0).to_string(index=False)); print()
    print("NII base", round(nii0)); print(tn.round(3).to_string(index=False)); print(tb.round(1).to_string(index=False)); print()
    print({k: round(v, 3) for k, v in mc.items()}); print(comp.round(1).to_string(index=False)); print(hs)


if __name__ == "__main__":
    main()
