# Riesgo de tasa de interés del balance bancario: brecha de repreciación, valor económico del capital y margen financiero bajo choques de tasa

Proyecto 3 del portafolio profesional de **Aly Dalai Guerrero Padilla** (Actuaría y Ciencia de Datos, orientación a finanzas y banca).
Materia: Cálculo Actuarial 1.

## Resumen ejecutivo

Un banco capta dinero a plazos cortos y presta a plazos más largos, de modo que un cambio en las tasas de interés altera dos cosas: lo que gana en los siguientes 12 meses (**margen financiero, NII**) y lo que valen hoy sus posiciones (**valor económico del capital, EVE**). El Comité de Basilea llama a esto riesgo de tasa de interés en el libro bancario (IRRBB) y pide medirlo con seis choques de tasa estándar y comparar la pérdida de valor con 15 % del capital de nivel 1.

El proyecto mide esa exposición en un banco ficticio (activos por 197,000 millones de MXN) en seis pasos:

1. Estima el **beta de los depósitos a la vista** (qué parte del cambio de la tasa de mercado se traslada a su tasa) con un modelo de ajuste parcial.
2. Calcula la **brecha de repreciación** por bandas de tiempo.
3. Calcula el **EVE y su cambio bajo seis choques estándar**, con prepago hipotecario que depende de la tasa.
4. Compara la aproximación de **duración y convexidad** con la revaluación completa.
5. Simula el **margen financiero a 12 meses** bajo choques paralelos y con distintos valores de beta.
6. Simula 20,000 trayectorias con un **modelo de Vasicek** calibrado y las compara con las **ventanas históricas** de la tasa.

Resultados principales (semilla fija, reproducibles; cifras en millones de pesos):

| Concepto | Resultado |
|---|---|
| Beta estimado de los depósitos a la vista | 0.309 (verdadero: 0.30) |
| Brecha de repreciación acumulada a 12 meses | −7,809 |
| Cambio del NII con +200 pb: simulación con beta / aproximación por brecha | +327 / −189 |
| Beta con el que el efecto de +200 pb sobre el NII se anula | cerca de 0.52 |
| Cambio del EVE con +200 pb paralelos | −1,571 (8.7 % del capital de nivel 1) |
| Escenarios que superan el umbral de 15 % | ninguno de los seis |
| Error de duración y convexidad con −200 pb (por el prepago hipotecario) | 989 |
| ΔEVE en el percentil 5: modelo de Vasicek / ventanas históricas | −611 / −1,600 |

La brecha de repreciación y la simulación con beta dan signos contrarios para el margen, y esa diferencia depende por completo del supuesto sobre los depósitos a la vista. El modelo de Vasicek, con cambios mensuales independientes, subestima la volatilidad a 12 meses que muestra la historia.

## Documentación teórica

El fundamento (por qué, para qué y cómo, con fórmulas y notación) está en [`docs/Trabajo_del_Proyecto_3_Riesgo_de_tasa_de_balance.pdf`](docs/Trabajo_del_Proyecto_3_Riesgo_de_tasa_de_balance.pdf). La misma versión en Word está en `docs/Trabajo_del_Proyecto_3_Riesgo_de_tasa_de_balance.docx`.

## Estructura del repositorio

```
riesgo-tasa-balance/
├── README.md
├── requirements.txt
├── data/
│   ├── tasas_mensuales.csv            historia simulada de tasas (2016 a 2025)
│   ├── posiciones_balance.csv         balance del banco ficticio por tramo de producto
│   ├── curva_inicial.csv              curva cero Nelson-Siegel al 31-dic-2025
│   └── supuestos_simulacion.json      parámetros verdaderos y supuestos de comportamiento
├── docs/
│   ├── Trabajo_del_Proyecto_3_Riesgo_de_tasa_de_balance.pdf
│   └── Trabajo_del_Proyecto_3_Riesgo_de_tasa_de_balance.docx
├── src/
│   ├── generar_datos.py               genera los datos (semilla fija)
│   └── analisis.py                    beta, brecha, EVE, duración, NII, Vasicek
└── resultados/                        tablas .csv, figuras .png y resumen.json
```

## Requisitos

- Python 3.10 o superior.
- Librerías: ver `requirements.txt` (numpy, pandas, scipy y matplotlib).
- Probado con Python 3.12, numpy 2.5, pandas 3.0, scipy 1.18 y matplotlib 3.11.
- No se necesita conexión a internet ni cuentas externas.

## Cómo ejecutarlo

Desde la carpeta raíz del repositorio:

```bash
# 1. (opcional) crear un entorno virtual
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate

# 2. instalar dependencias
pip install -r requirements.txt

# 3. regenerar los datos simulados (los archivos ya vienen incluidos en data/)
python src/generar_datos.py

# 4. correr el análisis completo (tarda cerca de 10 segundos)
python src/analisis.py
```

El paso 3 es opcional: los archivos de `data/` ya están en el repositorio y el generador produce siempre los mismos. Los scripts usan rutas relativas a su propia ubicación, así que funcionan desde cualquier carpeta.

Al terminar, `resultados/` contiene:

| Archivo | Contenido |
|---|---|
| `beta_depositos.csv` | estimación del ajuste parcial de la tasa de depósitos a la vista |
| `brecha_repreciacion.csv` | activos, pasivos y brecha por banda de tiempo |
| `eve_escenarios.csv` | EVE y su cambio bajo los seis choques estándar |
| `duracion_vs_revaluacion.csv` | aproximación con duración y convexidad frente a revaluación completa |
| `nii_choques.csv` | cambio del margen a 12 meses ante choques paralelos, con simulación y con brecha |
| `nii_sensibilidad_beta.csv` | cambio del margen según el beta de los depósitos |
| `montecarlo_resumen.csv` | resultados del modelo de Vasicek |
| `montecarlo_vs_historica.csv` | comparación con las ventanas históricas |
| `fig1` a `fig4` (.png) | tasas, brecha, EVE por escenario y distribuciones simuladas |
| `resumen.json` | cifras clave del análisis |

## Sobre los datos

Los datos son **simulados** y no corresponden a la historia real de ninguna tasa ni de ningún banco. `generar_datos.py` crea 120 meses de tasas (una tasa de mercado con dos ciclos y tasas de depósitos y crédito), un balance de 28 tramos de producto y una curva cero de Nelson y Siegel. Al conocer los parámetros verdaderos, el proyecto puede comprobar que el código los recupera (por ejemplo, el beta de los depósitos).

Los tamaños de los choques (±200, ±300 y ±150 pb), el prepago hipotecario, la renovación mensual de los saldos y la vida media de los depósitos núcleo son supuestos declarados en `src/analisis.py` y `data/supuestos_simulacion.json`. Los choques usan la forma funcional del estándar de Basilea (BCBS 368), con tamaños propios.

## Limitaciones

- Con datos simulados, los resultados muestran que el método funciona, no cómo se comporta un banco concreto.
- El modelo del margen es lineal: no hay pisos en tasas ni cambios de volumen cuando cambian las tasas.
- El balance se maneja por tramos de producto, no por contrato.
- El modelo de Vasicek es de un solo factor y subestima la volatilidad frente a las ventanas históricas; estas últimas se traslapan y equivalen a pocas observaciones independientes.

## Autor

Aly Dalai Guerrero Padilla · Actuaría y Ciencia de Datos, Universidad Michoacana de San Nicolás de Hidalgo · [github.com/alyguerrero998-boop](https://github.com/alyguerrero998-boop)
