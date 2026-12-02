"""
Prototipo de la tesis: riesgo de abandono estudiantil (UPV 2022).

Servicio FastAPI que carga EXACTAMENTE el artefacto validado en el notebook v7
(modelo_tesis_v7.joblib) y expone:
  - lista de estudiantes de prueba (anonimizados),
  - riesgo calibrado + explicación SHAP de cada estudiante,
  - escenarios predefinidos (mismas reglas que el notebook) y su priorización,
  - simulación libre de las variables LMS intervenibles.

Los escenarios muestran cómo responde el MODELO, no el efecto real de una intervención.

Ejecutar:  uvicorn app:app --reload --port 8000
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
ARTEFACTO = BASE / "modelo" / "modelo_tesis_v7.joblib"
CASOS = BASE / "modelo" / "casos_prueba_v7.csv"
SHA_ESPERADO = "83fec15aa19c677b3c7c1d834100ac3926e7b5b0acc37dcf81d3c196fc64aff4"

# ----------------------------------------------------------------------------
# 1. Carga y verificación del artefacto
# ----------------------------------------------------------------------------
SHA_ACTUAL = hashlib.sha256(ARTEFACTO.read_bytes()).hexdigest()
if SHA_ACTUAL != SHA_ESPERADO:
    raise RuntimeError(f"El modelo no es el validado. SHA-256 = {SHA_ACTUAL}")

A = joblib.load(ARTEFACTO)
PIPE = A["pipeline"]
PRE = PIPE.named_steps["preprocessor"]
BOOSTER = PIPE.named_steps["model"].get_booster()
FEATURES: list[str] = A["features"]
PLATT_A, PLATT_B = A["platt_coef"], A["platt_intercept"]
UMBRAL = A["umbral_calibrado"]
INTERVENIBLES: list[str] = A["variables_intervenibles"]
OBJETIVOS_P75: dict = A["scenario_targets"]
IQR: dict = A["feature_iqr"]
RANGO: dict = A["rango_p1_p99"]
REF = A["referencia_no_abandono"]
MIN_SOPORTE = A["min_support"]
ESQUEMAS: dict = A["weight_schemes"]
ESCENARIOS = A["scenario_specs"]

# Columnas categóricas: en el entrenamiento los faltantes llegaron como None (no NaN).
CATEGORICAS = list(PRE.named_transformers_["cat"].feature_names_in_)

CASOS_DF = pd.read_csv(CASOS, dtype={c: str for c in CATEGORICAS})

# Nombres legibles para la interfaz
ETIQUETAS = {
    "lms_events_nov_dec": "Eventos en el aula virtual (nov-dic)",
    "lms_assignments_nov_dec": "Tareas entregadas (nov-dic)",
    "lms_resource_events_nov_dec": "Uso de recursos del aula virtual (nov-dic)",
    "lms_tests_nov_dec": "Pruebas en línea (nov-dic)",
    "lms_events_sep_oct": "Eventos en el aula virtual (sep-oct)",
    "lms_assignments_sep_oct": "Tareas entregadas (sep-oct)",
    "lms_tests_sep_oct": "Pruebas en línea (sep-oct)",
    "lms_days_logged_sep_oct": "Días conectado al aula virtual (sep-oct)",
    "lms_days_logged_nov_dec": "Días conectado al aula virtual (nov-dic)",
    "lms_minutes_sep_oct": "Minutos en el aula virtual (sep-oct)",
    "lms_minutes_nov_dec": "Minutos en el aula virtual (nov-dic)",
    "lms_visits_sep_oct": "Visitas al aula virtual (sep-oct)",
    "lms_visits_nov_dec": "Visitas al aula virtual (nov-dic)",
    "lms_resource_events_sep_oct": "Uso de recursos (sep-oct)",
    "lms_resource_days_sep_oct": "Días usando recursos (sep-oct)",
    "lms_resource_days_nov_dec": "Días usando recursos (nov-dic)",
    "wifi_days_sep_oct": "Días en el campus, Wi-Fi (sep-oct)",
    "wifi_days_nov_dec": "Días en el campus, Wi-Fi (nov-dic)",
    "tit_hash": "Carrera (titulación)",
    "campus_hash": "Campus",
    "cred_mat_normal": "Créditos matriculados (ordinarios)",
    "cred_mat_total": "Créditos matriculados (total)",
    "nota10_hash": "Nota de acceso (sobre 10)",
    "nota14_hash": "Nota de acceso (sobre 14)",
    "tipo_ingreso": "Tipo de ingreso",
    "anyo_ingreso": "Año de ingreso",
    "anyo_inicio_estudios": "Año de inicio de estudios",
    "sup_tit_ini": "Créditos aprobados al inicio del año",
    "pend_tit_ini": "Créditos pendientes al inicio del año",
    "pct_pend_ini": "% de la carrera pendiente al inicio",
    "rend_total_ultimo": "Rendimiento del año anterior",
    "rend_total_penultimo": "Rendimiento de hace dos años",
    "rend_total_antepenultimo": "Rendimiento de hace tres años",
    "dedicacion": "Dedicación (tiempo completo/parcial)",
    "desplazado_hash": "Estudiante desplazado",
    "estudios_p_hash": "Estudios del padre",
    "estudios_m_hash": "Estudios de la madre",
    "preferencia_seleccion": "Preferencia con la que eligió la carrera",
    "curso_mas_bajo": "Curso más bajo matriculado",
    "curso_mas_alto": "Curso más alto matriculado",
}
NOMBRE_ESCENARIO_CORTO = {
    "Refuerzo de eventos LMS": "Más actividad general",
    "Mayor entrega de actividades": "Más tareas entregadas",
    "Mayor uso de recursos LMS": "Más uso de recursos",
    "Mayor participación en pruebas LMS": "Más pruebas en línea",
    "Eventos LMS + entregas": "Actividad general + tareas",
}


def etiqueta(v: str) -> str:
    if v in ETIQUETAS:
        return ETIQUETAS[v]
    if v.startswith("cred_mat"):
        sufijo = v.replace("cred_mat", "").strip("_")
        if sufijo.isdigit():
            return f"Créditos matriculados en {sufijo}.er curso" if sufijo in "13" else f"Créditos matriculados en {sufijo}.º curso"
        return f"Créditos matriculados ({sufijo})"
    return v


# Mapeo columna transformada -> variable original (igual que el notebook)
_NOMBRES_TRANSF = list(PRE.get_feature_names_out())


def _original(nombre: str) -> str:
    limpio = nombre.split("__", 1)[-1]
    if limpio.startswith("missingindicator_"):
        limpio = limpio.replace("missingindicator_", "", 1)
    coincide = [c for c in FEATURES if limpio == c or limpio.startswith(c + "_")]
    return max(coincide, key=len) if coincide else limpio


MAPA_ORIGINAL = np.array([_original(n) for n in _NOMBRES_TRANSF])


# ----------------------------------------------------------------------------
# 2. Funciones del modelo (idénticas al notebook)
# ----------------------------------------------------------------------------
def preparar(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X[CATEGORICAS] = X[CATEGORICAS].astype(object).where(X[CATEGORICAS].notna(), None)
    return X


def riesgo(X: pd.DataFrame) -> np.ndarray:
    """Probabilidad calibrada (Platt sobre el logit de la probabilidad cruda)."""
    p = np.clip(PIPE.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-(PLATT_A * z + PLATT_B)))


def _valor_legible(v, x):
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return None
    if isinstance(x, str):
        return "código anonimizado" if v.endswith("_hash") and len(x) > 3 else x
    return float(x)


def explicar(X: pd.DataFrame, top: int = 8) -> list[dict]:
    """SHAP nativo de XGBoost, en log-odds calibrados (a·φ), agregado por variable original."""
    Xt = PRE.transform(X)
    contrib = BOOSTER.predict(xgb.DMatrix(Xt), pred_contribs=True)[0][:-1] * PLATT_A
    agg = pd.Series(contrib).groupby(MAPA_ORIGINAL).sum()
    agg = agg.reindex(agg.abs().sort_values(ascending=False).index)[:top]
    fila = X.iloc[0]
    return [
        {
            "variable": v,
            "nombre": etiqueta(v),
            "valor": _valor_legible(v, fila.get(v)),
            "aporte": round(float(c), 4),
            "efecto": "sube el riesgo" if c > 0 else "baja el riesgo",
            "intervenible": v in INTERVENIBLES,
        }
        for v, c in agg.items()
    ]


def soporte(cambios: dict) -> int:
    """Nº de estudiantes SIN abandono con valores cercanos (±0.5·IQR) a los propuestos."""
    cols = list(cambios)
    ref = REF[cols].dropna()
    mask = pd.Series(True, index=ref.index)
    for c, v in cambios.items():
        mask &= (ref[c] - v).abs() <= max(0.5 * IQR[c], 1e-6)
    return int(mask.sum())


def obtener(registro: int) -> pd.DataFrame:
    fila = CASOS_DF[CASOS_DF["registro"] == registro]
    if fila.empty:
        raise HTTPException(404, f"No existe el registro {registro}")
    return preparar(fila)


# ----------------------------------------------------------------------------
# 3. API
# ----------------------------------------------------------------------------
app = FastAPI(title="Prototipo · Riesgo de abandono (tesis UPV)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

AVISO = ("Los escenarios muestran cómo responde el modelo, no el efecto real de una intervención. "
         "El sistema apoya al tutor y no toma decisiones automáticas.")


@app.get("/api/info")
def info():
    m = A["metricas_prueba"][1]
    return {
        "modelo": A["modelo"],
        "sha256": SHA_ACTUAL,
        "umbral": UMBRAL,
        "metricas": {k: m[k] for k in ("ROC-AUC", "PR-AUC (AP)", "Recall", "Precision", "Brier")},
        "estudiantes": int(len(CASOS_DF)),
        "en_riesgo": int((CASOS_DF["riesgo_calibrado"] >= UMBRAL).sum()),
        "intervenibles": [{"variable": v, "nombre": etiqueta(v), "p75": OBJETIVOS_P75[v],
                           "min": RANGO[v][0], "max": RANGO[v][1]} for v in INTERVENIBLES],
        "aviso": AVISO,
    }


@app.get("/api/estudiantes")
def estudiantes(solo_riesgo: bool = True, limite: int = 1000):
    df = CASOS_DF[["registro", "riesgo_calibrado", "y_real"]].copy()
    if solo_riesgo:
        df = df[df["riesgo_calibrado"] >= UMBRAL]
    df = df.sort_values("riesgo_calibrado", ascending=False).head(limite)
    return [{"registro": int(r.registro), "riesgo": round(float(r.riesgo_calibrado), 4),
             "abandono_real": int(r.y_real)} for r in df.itertuples()]


@app.get("/api/estudiantes/{registro}")
def estudiante(registro: int):
    X = obtener(registro)
    r = float(riesgo(X)[0])
    fila = X.iloc[0]
    return {
        "registro": registro,
        "riesgo": round(r, 4),
        "alerta": r >= UMBRAL,
        "umbral": UMBRAL,
        "explicacion": explicar(X),
        "intervenibles": [{"variable": v, "nombre": etiqueta(v),
                           "actual": None if pd.isna(fila[v]) else float(fila[v]),
                           "p75": OBJETIVOS_P75[v], "min": RANGO[v][0], "max": RANGO[v][1]}
                          for v in INTERVENIBLES],
        "abandono_real": int(CASOS_DF.loc[CASOS_DF["registro"] == registro, "y_real"].iloc[0]),
    }


@app.get("/api/estudiantes/{registro}/escenarios")
def escenarios(registro: int):
    """Mismas reglas que el notebook: subir a máx(actual, P75), rango P1-P99, soporte ≥ 20."""
    X = obtener(registro)
    base = float(riesgo(X)[0])
    filas = []
    for nombre, cambios in ESCENARIOS:
        motivo, nuevos, viejos = None, {}, {}
        for v, objetivo in cambios.items():
            actual = X.iloc[0][v]
            if pd.isna(actual):
                motivo = "sin datos de esa actividad"; break
            nuevo = max(float(actual), float(objetivo))
            if nuevo < RANGO[v][0] or nuevo > RANGO[v][1]:
                motivo = "fuera del rango observado"; break
            if np.isclose(float(actual), nuevo):
                motivo = "ya está en el P75 o más"; break
            viejos[v], nuevos[v] = float(actual), nuevo
        if motivo is None and soporte(nuevos) < MIN_SOPORTE:
            motivo = "poco realista (pocos estudiantes similares)"
        fila = {"escenario": NOMBRE_ESCENARIO_CORTO.get(nombre, nombre), "valido": motivo is None, "motivo": motivo}
        if motivo is None:
            Xn = X.copy()
            for v, val in nuevos.items():
                Xn[v] = val
            r = float(riesgo(Xn)[0])
            k = len(nuevos)
            d = float(np.mean([abs(nuevos[v] - viejos[v]) / IQR[v] for v in nuevos]))
            fila.update({
                "cambios": [{"nombre": etiqueta(v), "de": viejos[v], "a": nuevos[v]} for v in nuevos],
                "riesgo_nuevo": round(r, 4), "delta_pp": round((base - r) * 100, 2), "k": k, "d": round(d, 3),
                "puntaje": {e: round((base - r) - lk * k - ld * d, 4) for e, (lk, ld) in ESQUEMAS.items()},
            })
        filas.append(fila)

    validos = [f for f in filas if f["valido"]]
    mejor = {e: max(validos, key=lambda f: f["puntaje"][e])["escenario"] for e in ESQUEMAS} if validos else {}
    estable = len(set(mejor.values())) == 1 if mejor else None
    return {"riesgo_base": round(base, 4), "escenarios": filas, "mejor_por_esquema": mejor,
            "prioridad_estable": estable, "aviso": AVISO}


class Simulacion(BaseModel):
    registro: int
    valores: dict[str, float]


@app.post("/api/simular")
def simular(s: Simulacion):
    X = obtener(s.registro)
    base = float(riesgo(X)[0])
    Xn, avisos, cambios = X.copy(), [], {}
    for v, val in s.valores.items():
        if v not in INTERVENIBLES:
            raise HTTPException(400, f"{v} no es una variable intervenible")
        lo, hi = RANGO[v]
        if val < lo or val > hi:
            avisos.append(f"{etiqueta(v)}: {val:g} está fuera del rango observado ({lo:g}–{hi:g}).")
        actual = X.iloc[0][v]
        if not pd.isna(actual) and val < float(actual):
            avisos.append(f"{etiqueta(v)}: el valor es menor que el actual ({float(actual):g}).")
        Xn[v] = val
        cambios[v] = val
    if cambios and soporte(cambios) < MIN_SOPORTE:
        avisos.append("Combinación poco frecuente entre estudiantes que no abandonan: tómala con cautela.")
    r = float(riesgo(Xn)[0])
    return {"riesgo_base": round(base, 4), "riesgo_nuevo": round(r, 4), "delta_pp": round((base - r) * 100, 2),
            "alerta": r >= UMBRAL, "explicacion": explicar(Xn), "avisos": avisos, "aviso": AVISO}


# Si existe la interfaz compilada (frontend/dist), se sirve desde aquí mismo.
DIST = BASE.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/")
    def inicio():
        return FileResponse(DIST / "index.html")
