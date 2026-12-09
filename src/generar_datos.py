"""
Generador de datos del proyecto: riesgo de tasa de interes del balance bancario.

Produce:
    data/tasas_mensuales.csv        historia mensual simulada (2016 a 2025) de la
                                    tasa de mercado y de tasas de depositos y credito
    data/posiciones_balance.csv     balance de un banco ficticio al 31-dic-2025,
                                    por tramo de producto (millones de MXN)
    data/curva_inicial.csv          curva cero Nelson-Siegel al 31-dic-2025
    data/supuestos_simulacion.json  parametros verdaderos del simulador y
                                    supuestos de comportamiento del balance

Los datos son sinteticos y no corresponden a la historia real de ninguna tasa ni
de ningun banco. Con la misma semilla el resultado es siempre identico.

Uso (desde la raiz del repositorio):
    python src/generar_datos.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR_DATOS = RAIZ / "data"
SEMILLA = 20260115

# ---------------- historia de tasas (porcentaje anual) ----------------
# Puntos de la trayectoria objetivo de la tasa de mercado (mes, tasa)
PUNTOS_OBJETIVO = [("2016-01", 3.4), ("2017-01", 5.8), ("2018-12", 8.3), ("2019-12", 7.3),
                   ("2020-12", 4.3), ("2021-06", 4.3), ("2023-06", 11.5), ("2024-06", 11.0),
                   ("2025-12", 7.0)]
VELOCIDAD_MERCADO = 0.35      # ajuste mensual hacia la trayectoria objetivo
SIGMA_MERCADO = 0.05          # desviacion mensual de la tasa de mercado (pp)
# Tasa de depositos a la vista: ajuste parcial hacia alfa + beta * mercado
BETA_VERDADERA, ALFA_VERDADERA, LAMBDA_VERDADERA, SIGMA_DEP = 0.30, 0.10, 0.25, 0.025

# ---------------- curva inicial Nelson-Siegel ----------------
NS_TAU = 2.5                  # anios
NS_BETA0_SOBRE_R0 = 1.8       # nivel de largo plazo: r0 + 1.8 pp
NS_BETA2 = 0.8

# ---------------- balance (millones de MXN) ----------------
CAPITAL_CONTABLE = 20_000
CAPITAL_NIVEL_1 = 18_000


def ns_rendimiento(t_anios, r0_pct):
    """Curva cero (porcentaje, capitalizacion continua) de Nelson-Siegel con y(0) = r0."""
    t = np.maximum(np.asarray(t_anios, dtype=float), 1e-6)
    b0 = r0_pct + NS_BETA0_SOBRE_R0
    b1 = -NS_BETA0_SOBRE_R0
    x = t / NS_TAU
    f1 = (1 - np.exp(-x)) / x
    return b0 + b1 * f1 + NS_BETA2 * (f1 - np.exp(-x))


def historia() -> pd.DataFrame:
    rng = np.random.default_rng(SEMILLA)
    meses = pd.period_range("2016-01", "2025-12", freq="M")
    fechas = meses.to_timestamp(how="end").normalize()
    n = len(meses)
    idx_pts = [meses.get_loc(pd.Period(m, "M")) for m, _ in PUNTOS_OBJETIVO]
    objetivo = np.interp(np.arange(n), idx_pts, [v for _, v in PUNTOS_OBJETIVO])
    r = np.empty(n); r[0] = objetivo[0]
    for t in range(1, n):
        r[t] = r[t - 1] + VELOCIDAD_MERCADO * (objetivo[t] - r[t - 1]) + SIGMA_MERCADO * rng.standard_normal()
    r = np.maximum(r, 0.5)
    d = np.empty(n); d[0] = ALFA_VERDADERA + BETA_VERDADERA * r[0]
    for t in range(1, n):
        d[t] = d[t - 1] + LAMBDA_VERDADERA * (ALFA_VERDADERA + BETA_VERDADERA * r[t] - d[t - 1]) \
            + SIGMA_DEP * rng.standard_normal()
    plazo = r - 0.40 + 0.03 * rng.standard_normal(n)
    comercial = r + 2.50 + 0.05 * rng.standard_normal(n)
    df = pd.DataFrame({"fecha": fechas, "tasa_mercado": r, "tasa_depositos_vista": d,
                       "tasa_depositos_plazo": plazo, "tasa_credito_comercial": comercial})
    cols = [c for c in df.columns if c != "fecha"]
    df[cols] = df[cols].round(4)
    return df


def posiciones(r0: float, d0: float) -> pd.DataFrame:
    """Balance por tramos. Tasas en porcentaje anual; plazo en meses."""
    y = lambda m: float(ns_rendimiento(m / 12, r0))
    F = []   # (lado, producto, grupo, tipo_tasa, monto, tasa, plazo_meses, amortizacion, sensible)
    A, P = "Activo", "Pasivo"
    F.append((A, "Caja y reservas", "no_sensible", "no_sensible", 13_000, 0.0, 0, "n.a.", 0))
    for m, monto in zip([6, 12, 24, 36, 60, 120], [4_000, 5_000, 5_000, 5_000, 4_000, 3_000]):
        F.append((A, "Valores gubernamentales tasa fija", "valores_fijos", "fija", monto, y(m) + 0.10, m, "bullet", 1))
    F.append((A, "Valores gubernamentales tasa variable", "valores_variables", "variable", 7_000, r0 + 0.2, 1, "reprecio", 1))
    F.append((A, "Cartera comercial", "comercial_1m", "variable", 30_000, r0 + 2.5, 1, "reprecio", 1))
    F.append((A, "Cartera comercial", "comercial_3m", "variable", 20_000, r0 + 2.5, 3, "reprecio", 1))
    for m, monto in zip([12, 24, 36], [8_000, 10_000, 10_000]):
        F.append((A, "Cartera de consumo", "consumo", "fija", monto, r0 + 20.0, m, "francesa", 1))
    for m, monto in zip([60, 120, 180], [8_000, 15_000, 22_000]):
        F.append((A, "Cartera hipotecaria", "hipotecaria", "fija", monto, r0 + 3.5, m, "francesa", 1))
    F.append((A, "Tarjeta de credito", "tarjeta", "variable", 16_000, r0 + 29.0, 3, "reprecio", 1))
    F.append((A, "Otros activos", "no_sensible", "no_sensible", 12_000, 0.0, 0, "n.a.", 0))
    F.append((P, "Depositos a la vista y ahorro (nucleo)", "nmd", "nmd_nucleo", 60_000, d0, 96, "lineal", 1))
    F.append((P, "Depositos a la vista y ahorro (no nucleo)", "nmd", "nmd_no_nucleo", 40_000, d0, 1, "reprecio", 1))
    for m, monto in zip([1, 3, 6, 12], [10_000, 12_000, 12_000, 11_000]):
        F.append((P, "Depositos a plazo", "plazo", "fija", monto, r0 - 0.40, m, "bullet", 1))
    F.append((P, "Fondeo de mercado de dinero", "mercado_dinero", "variable", 17_000, r0 + 0.1, 1, "reprecio", 1))
    for m, monto in zip([36, 60], [5_000, 5_000]):
        F.append((P, "Bonos emitidos", "bonos", "fija", monto, y(m) + 0.60, m, "bullet", 1))
    F.append((P, "Otros pasivos", "no_sensible", "no_sensible", 5_000, 0.0, 0, "n.a.", 0))
    df = pd.DataFrame(F, columns=["lado", "producto", "grupo_nii", "tipo_tasa", "monto_mdp",
                                  "tasa_pct", "plazo_meses", "amortizacion", "sensible"])
    df.insert(0, "id", np.arange(1, len(df) + 1))
    df["tasa_pct"] = df["tasa_pct"].round(4)
    return df


def main() -> None:
    DIR_DATOS.mkdir(exist_ok=True)
    h = historia()
    h.to_csv(DIR_DATOS / "tasas_mensuales.csv", index=False, date_format="%Y-%m-%d")
    r0, d0 = float(h["tasa_mercado"].iloc[-1]), float(h["tasa_depositos_vista"].iloc[-1])
    pos = posiciones(r0, d0)
    pos.to_csv(DIR_DATOS / "posiciones_balance.csv", index=False)
    tenores = [1 / 12, 3 / 12, 6 / 12, 1, 2, 3, 5, 7, 10, 15, 20, 30]
    pd.DataFrame({"plazo_anios": tenores, "rendimiento_pct": ns_rendimiento(tenores, r0).round(4)}).to_csv(
        DIR_DATOS / "curva_inicial.csv", index=False)

    activos = pos.loc[pos.lado == "Activo", "monto_mdp"].sum()
    pasivos = pos.loc[pos.lado == "Pasivo", "monto_mdp"].sum()
    assert abs(activos - (pasivos + CAPITAL_CONTABLE)) < 1e-6, "el balance no cuadra"

    supuestos = {
        "semilla": SEMILLA,
        "tasa_mercado_final_pct": r0,
        "parametros_verdaderos_depositos": {"beta": BETA_VERDADERA, "alfa_pp": ALFA_VERDADERA,
                                            "lambda_mensual": LAMBDA_VERDADERA},
        "curva_nelson_siegel": {"tau_anios": NS_TAU, "beta0_sobre_r0_pp": NS_BETA0_SOBRE_R0,
                                "beta2_pp": NS_BETA2},
        "capital_contable_mdp": CAPITAL_CONTABLE, "capital_nivel_1_mdp": CAPITAL_NIVEL_1,
        # comportamiento: prepago hipotecario y dinamica de renovacion para el margen financiero
        "prepago_hipotecario": {"cpr_base": 0.05, "sensibilidad_por_pp_de_baja": 2.0, "cpr_maximo": 0.40,
                                "plazo_referencia_anios": 7},
        "modelo_nii": {
            "valores_fijos": {"tipo": "fijo", "q": 1 / 30, "spread_nuevo_pp": 0.6},
            "valores_variables": {"tipo": "variable", "f": 1, "spread_pp": 0.2},
            "comercial_1m": {"tipo": "variable", "f": 1, "spread_pp": 2.5},
            "comercial_3m": {"tipo": "variable", "f": 3, "spread_pp": 2.5},
            "consumo": {"tipo": "fijo", "q": 1 / 18, "spread_nuevo_pp": 20.0},
            "hipotecaria": {"tipo": "fijo", "q": 1 / 84, "spread_nuevo_pp": 3.5},
            "tarjeta": {"tipo": "variable", "f": 3, "spread_pp": 29.0},
            "plazo": {"tipo": "fijo", "q": 1 / 6, "spread_nuevo_pp": -0.4},
            "mercado_dinero": {"tipo": "variable", "f": 1, "spread_pp": 0.1},
            "bonos": {"tipo": "fijo", "q": 1 / 48, "spread_nuevo_pp": 1.2},
            "nmd": {"tipo": "nmd"},
        },
    }
    with open(DIR_DATOS / "supuestos_simulacion.json", "w", encoding="utf-8") as f:
        json.dump(supuestos, f, indent=2, ensure_ascii=False)
    print(f"Meses de historia: {len(h)}; tasa de mercado final: {r0:.2f} %; tasa depositos vista: {d0:.2f} %")
    print(f"Activos {activos:,.0f}  Pasivos {pasivos:,.0f}  Capital {CAPITAL_CONTABLE:,.0f}")


if __name__ == "__main__":
    main()
