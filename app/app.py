#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dashboard Analítico Interactivo — EcoPredict (Fase 3 + Groq AI)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(APP_DIR))

from predictor import load_model, normalize_features, predict_one  # noqa: E402

# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN Y ESTILOS DARK UI AVANZADOS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EcoPredict | Inteligencia Económica",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0B0E17;
        color: #E2E8F0;
    }

    /* Ocultar barra superior por defecto de Streamlit (Deploy / menú) y subir el contenido */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0px !important;
        visibility: hidden !important;
    }
    div[data-testid="stToolbar"] {
        visibility: hidden !important;
        height: 0px !important;
    }
    div[data-testid="stDecoration"] {
        display: none !important;
    }
    .block-container {
        padding-top: 1.2rem !important;
    }

    /* Barra lateral estilizada y pegada arriba */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101423 0%, #0C0F1C 100%);
        border-right: 1px solid #1E253B;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 0.4rem !important;
    }
    div[data-testid="stSidebarHeader"] {
        height: 1.5rem !important;
        padding-top: 0.2rem !important;
        padding-bottom: 0 !important;
    }
    div[data-testid="stSidebarUserContent"] {
        padding-top: 0rem !important;
        margin-top: -0.5rem !important;
    }

    .sidebar-section-label {
        font-size: 0.70rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #64748B;
        margin: 12px 0 6px 2px;
    }

    div[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background-color: #14192B;
        border: 1px solid #1F2740;
        border-radius: 12px;
        padding: 9px 14px;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        border-color: #06B6D4;
        background-color: #182038;
        transform: translateX(3px);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
        background: linear-gradient(90deg, rgba(6,182,212,0.18) 0%, rgba(124,58,237,0.18) 100%);
        border: 1px solid #06B6D4;
        box-shadow: 0 4px 14px rgba(6, 182, 212, 0.15);
    }

    .stButton > button {
        border-radius: 10px;
        border: 1px solid #26304D;
        background-color: #151B2E;
        color: #CBD5E1;
        font-size: 0.80rem;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        border-color: #06B6D4;
        color: #FFFFFF;
        background-color: #1B243E;
        transform: translateY(-1px);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #06B6D4 0%, #4F46E5 100%);
        border: none;
        color: #FFFFFF;
        font-weight: 600;
        box-shadow: 0 6px 20px rgba(6, 182, 212, 0.28);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.45);
    }

    /* Tarjetas KPI */
    .kpi-card {
        background: linear-gradient(145deg, #14192B 0%, #101423 100%);
        border: 1px solid #222B45;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        margin-bottom: 12px;
    }
    .kpi-card-accent-purple {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        border-radius: 16px;
        padding: 20px;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(124, 58, 237, 0.3);
        margin-bottom: 12px;
    }
    .kpi-card-accent-cyan {
        background: linear-gradient(135deg, #0284C7 0%, #06B6D4 100%);
        border-radius: 16px;
        padding: 20px;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(6, 182, 212, 0.3);
        margin-bottom: 12px;
    }
    .kpi-title {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.85;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        opacity: 0.85;
        margin-top: 6px;
    }

    /* Pills compactas de Taxonomía */
    .tax-pill-row {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 8px;
        margin-bottom: 10px;
    }
    .tax-pill {
        background: #13182B;
        border: 1px solid #222C4A;
        border-left: 3px solid #06B6D4;
        border-radius: 10px;
        padding: 10px 12px;
    }
    .tax-pill-purple {
        border-left-color: #8B5CF6;
    }
    .tax-pill-pink {
        border-left-color: #EC4899;
    }
    .tax-pill-emerald {
        border-left-color: #10B981;
    }
    .tax-pill-k {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 700;
    }
    .tax-pill-v {
        font-size: 0.86rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 2px;
    }

    /* Panel de IA Groq */
    .ia-panel {
        background: linear-gradient(160deg, #13182B 0%, #0E1322 100%);
        border: 1px solid #242F4D;
        border-radius: 14px;
        padding: 12px 16px;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    .ia-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .ia-badge {
        background: rgba(6, 182, 212, 0.15);
        border: 1px solid rgba(6, 182, 212, 0.4);
        color: #38BDF8;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 20px;
    }

    /* Tarjetas de Variables Evaluadas */
    .var-card {
        background: #13182B;
        border: 1px solid #202945;
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 10px;
    }
    .var-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 7px 10px;
        margin-bottom: 5px;
        background: #181F36;
        border-radius: 8px;
        border: 1px solid #232D4B;
    }
    .var-key {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        font-weight: 600;
    }
    .var-val {
        font-size: 0.80rem;
        color: #F8FAFC;
        font-weight: 600;
        text-align: right;
        max-width: 65%;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .status-widget {
        background: #131829;
        border: 1px solid #202942;
        border-radius: 12px;
        padding: 10px 14px;
        margin-top: 10px;
        font-size: 0.76rem;
    }
    .pulse-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10B981;
        box-shadow: 0 0 8px #10B981;
        margin-right: 6px;
    }

    .stTextInput input, .stSelectbox div[data-baseweb="select"] {
        background-color: #151B2E !important;
        color: #F8FAFC !important;
        border-radius: 10px !important;
        border: 1px solid #26304D !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. CATÁLOGOS SCIAN, MODELO Y MÉTRICAS PARA GRÁFICAS DE PERFILAMIENTO
# ---------------------------------------------------------------------------
ESTADOS_MEXICO = [
    "AGUASCALIENTES", "BAJA CALIFORNIA", "BAJA CALIFORNIA SUR", "CAMPECHE",
    "CHIAPAS", "CHIHUAHUA", "CIUDAD DE MEXICO", "COAHUILA DE ZARAGOZA",
    "COLIMA", "DURANGO", "GUANAJUATO", "GUERRERO", "HIDALGO", "JALISCO",
    "MEXICO", "MICHOACAN DE OCAMPO", "MORELOS", "NAYARIT", "NUEVO LEON",
    "OAXACA", "PUEBLA", "QUERETARO", "QUINTANA ROO", "SAN LUIS POTOSI",
    "SINALOA", "SONORA", "TABASCO", "TAMAULIPAS", "TLAXCALA",
    "VERACRUZ DE IGNACIO DE LA LLAVE", "YUCATAN", "ZACATECAS",
]

GEOJSON_NAME_MAP = {
    "CIUDAD DE MEXICO": "Distrito Federal",
    "COAHUILA DE ZARAGOZA": "Coahuila",
    "MEXICO": "México",
    "MICHOACAN DE OCAMPO": "Michoacán",
    "NUEVO LEON": "Nuevo León",
    "QUERETARO": "Querétaro",
    "SAN LUIS POTOSI": "San Luis Potosí",
    "VERACRUZ DE IGNACIO DE LA LLAVE": "Veracruz",
    "YUCATAN": "Yucatán",
}

SECTORES_SCIAN = {
    "11": ("Sector Primario", "Agropecuario y Pesca", "B2B Abasto Primario", 55),
    "21": ("Sector Secundario", "Minería y Extracción", "B2B Extractivo", 85),
    "22": ("Sector Secundario", "Energía y Agua", "B2B / B2G Infraestructura", 90),
    "23": ("Sector Secundario", "Construcción", "B2B / B2G Proyectos", 70),
    "31": ("Sector Secundario", "Manufactura Alimentaria", "B2B / B2C Producción", 75),
    "32": ("Sector Secundario", "Manufactura Química/Plástico", "B2B Transformación", 80),
    "33": ("Sector Secundario", "Manufactura Metalmecánica", "B2B Cadena Industrial", 85),
    "43": ("Sector Terciario", "Comercio al por Mayor", "B2B Distribución", 65),
    "46": ("Sector Terciario", "Comercio al por Menor", "B2C Retail Directo", 40),
    "48": ("Sector Terciario", "Transporte y Logística", "B2B / B2C Logística", 65),
    "49": ("Sector Terciario", "Almacenamiento y Mensajería", "B2B Última Milla", 70),
    "51": ("Sector Terciario", "Tecnología y Medios", "B2B / B2C Digital", 85),
    "52": ("Sector Terciario", "Servicios Financieros", "B2B / B2C Banca", 95),
    "53": ("Sector Terciario", "Servicios Inmobiliarios", "B2B / B2C Arrendamiento", 60),
    "54": ("Sector Terciario", "Servicios Profesionales", "B2B Consultoría", 75),
    "56": ("Sector Terciario", "Apoyo a Negocios", "B2B Outsourcing", 65),
    "61": ("Sector Terciario", "Servicios Educativos", "B2C / B2G Formación", 60),
    "62": ("Sector Terciario", "Salud y Asistencia", "B2C Atención Clínica", 65),
    "71": ("Sector Terciario", "Entretenimiento y Cultura", "B2C Recreativo", 50),
    "72": ("Sector Terciario", "Alojamiento y Alimentos", "B2C Hospitalidad", 45),
    "81": ("Sector Terciario", "Otros Servicios", "B2C / B2B Mantenimiento", 40),
}


def analizar_taxonomia_negocio(scian: str, pred: dict, giro: str, municipio: str, estado: str) -> dict:
    """Calcula categorías y puntajes numéricos (0-100) para graficar el perfil del negocio."""
    prefix = str(scian).strip()[:2]
    pred_class = pred["prediction"]
    macro_sector, subsector, modelo_base, comp_sectorial = SECTORES_SCIAN.get(
        prefix,
        ("Sector General", f"Actividad SCIAN {scian}", "Mixto B2C / B2B", 55),
    )

    p_micro = pred["probabilities"]["0 a 10"]
    p_peq = pred["probabilities"]["11 a 50"]
    p_med = pred["probabilities"]["51 o más"]

    score_escala = round((p_micro * 25 + p_peq * 65 + p_med * 98), 1)
    score_legal = round((p_micro * 35 + p_peq * 75 + p_med * 96), 1)
    score_alcance = round((p_micro * 30 + p_peq * 68 + p_med * 95), 1)
    is_b2b = 85 if "B2B" in modelo_base and "B2C" not in modelo_base else (62 if "B2B" in modelo_base else 35)
    score_b2b = round(min(100, is_b2b * 0.7 + p_med * 30), 1)

    if pred_class == "0 a 10":
        legal_tit = "Persona Física / Familiar"
        tamano_tit = "Microempresa · Local"
    elif pred_class == "11 a 50":
        legal_tit = "Sociedad Mercantil (S.A./S.R.L.)"
        tamano_tit = "Pequeña Empresa · Regional"
    else:
        legal_tit = "Corporativo / S.A. Consolidada"
        tamano_tit = "Mediana/Gran · Nacional"

    giro_low = str(giro).lower()
    if any(w in giro_low for w in ["linea", "online", "digital", "software", "ecommerce"]):
        modelo_tit = "Digital / Omnicanal"
    else:
        modelo_tit = modelo_base

    return {
        "macro_sector": macro_sector,
        "actividad": f"{macro_sector} · {subsector}",
        "legal": legal_tit,
        "tamano": tamano_tit,
        "modelo": modelo_tit,
        "radar_labels": [
            "Escala Personal",
            "Formalización Legal",
            "Alcance Geográfico",
            "Orientación B2B",
            "Complejidad SCIAN",
        ],
        "radar_values": [
            score_escala,
            score_legal,
            score_alcance,
            score_b2b,
            comp_sectorial,
        ],
    }


@st.cache_resource(show_spinner="Cargando modelo CatBoost...")
def get_bundle():
    return load_model(ROOT / "models" / "phase3" / "ecopredict_catboost_siem_2025.joblib")


@st.cache_data(show_spinner=False)
def load_siem_sample() -> pd.DataFrame | None:
    candidates = [
        ROOT / "data" / "phase3" / "processed" / "siem_2025_clean.csv",
        ROOT / "data" / "phase3" / "splits" / "phase3_dev.csv",
        ROOT / "data" / "raw" / "datosgob_SIEM_202510.csv",
    ]
    for path in candidates:
        if path.is_file():
            try:
                df = pd.read_csv(path, nrows=60000, low_memory=False)
                df.columns = [c.strip().lower() for c in df.columns]
                if "estado" in df.columns:
                    df["estado"] = df["estado"].astype(str).str.upper().str.strip()
                    return df
            except Exception:
                continue
    return None


@st.cache_data(show_spinner=False)
def get_mexico_geojson():
    url = "https://raw.githubusercontent.com/angelnmara/geojson/master/mexicoHigh.json"
    try:
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def generar_analisis_groq(api_key: str, data: dict, pred: dict, enfoque: str) -> str:
    if not api_key:
        return (
            "Ingresa tu **Groq API Key** en la barra lateral para activar el diagnóstico "
            "ejecutivo con **Llama-3.3-70B** sobre este establecimiento."
        )
    enfoques_prompt = {
        "Taxonomía 4 Ejes": (
            "Analiza detalladamente este negocio en 4 puntos exactos con viñetas en negritas: "
            "1) **Actividad Económica**, 2) **Estructura Legal y Propiedad**, "
            "3) **Tamaño y Alcance Geográfico**, y 4) **Modelo de Negocio e Ingresos**."
        ),
        "Riesgos y Mercado": (
            "Enfócate en la saturación de mercado en ese municipio, barreras de entrada, sensibilidad "
            "a costos operativos y principales riesgos económicos del sector en esa entidad."
        ),
        "Estrategia y Crédito": (
            "Propón 3 acciones concretas de escalamiento, digitalización y fuentes de financiamiento "
            "o programas públicos/privados ideales para pasar al siguiente rango de tamaño."
        ),
    }
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        prompt = (
            f"Actúa como un economista senior especialista en desarrollo regional y datos SIEM/INEGI de México.\n"
            f"Datos del establecimiento evaluado:\n"
            f"- Ubicación: {data['municipio']}, {data['estado']} (CP: {data['cp'] or 'No especificado'})\n"
            f"- Sector SCIAN: {data['scian']} | Giro: {data['giro'] or 'No especificado'}\n"
            f"- Clasificación CatBoost: {pred['prediction']} ({pred['prediction_description']})\n"
            f"- Distribución de scores: 0 a 10 ({pred['probabilities']['0 a 10']:.1%}), "
            f"11 a 50 ({pred['probabilities']['11 a 50']:.1%}), "
            f"51 o más ({pred['probabilities']['51 o más']:.1%}).\n\n"
            f"Instrucción específica ({enfoque}): {enfoques_prompt[enfoque]}\n"
            "Responde en español con formato ejecutivo limpio usando viñetas y negritas clave (máximo 180 palabras)."
        )
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.45,
            max_tokens=430,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error al conectar con Groq API: {e}"


try:
    bundle = get_bundle()
except Exception as exc:
    st.error("No fue posible cargar el modelo de EcoPredict.")
    st.code(str(exc))
    st.stop()

df_siem = load_siem_sample()

if "form_estado" not in st.session_state:
    st.session_state.update(
        {
            "form_estado": "SINALOA",
            "form_municipio": "AHOME",
            "form_scian": "461110",
            "form_cp": "81200",
            "form_giro": "Comercio al por menor de abarrotes",
        }
    )

# ---------------------------------------------------------------------------
# 3. BARRA LATERAL INTERACTIVA
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:2px;">
            <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="ecoGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#06B6D4"/>
                        <stop offset="100%" stop-color="#7C3AED"/>
                    </linearGradient>
                </defs>
                <rect width="36" height="36" rx="10" fill="url(#ecoGrad)" fill-opacity="0.18" stroke="url(#ecoGrad)" stroke-width="1.5"/>
                <path d="M10 23L15.5 17.5L19.5 21.5L26 13" stroke="#06B6D4" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                <circle cx="26" cy="13" r="2.2" fill="#A855F7"/>
            </svg>
            <div>
                <div style="font-size:1.35rem; font-weight:700; color:#F8FAFC; line-height:1.1; letter-spacing:-0.02em;">EcoPredict</div>
                <div style="font-size:0.72rem; color:#64748B; font-weight:500;">SIEM Analytics · México</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Módulos</div>', unsafe_allow_html=True)
    vista = st.radio(
        "Módulos",
        ["Predictor & Diagnóstico IA", "Mapa Nacional & Explorador"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown('<div class="sidebar-section-label">Parámetros del Establecimiento</div>', unsafe_allow_html=True)

    estado_sel = st.selectbox("Estado", options=ESTADOS_MEXICO, key="form_estado")

    if df_siem is not None and "municipio" in df_siem.columns:
        mun_opts = sorted(
            df_siem[df_siem["estado"] == estado_sel]["municipio"]
            .dropna()
            .astype(str)
            .str.upper()
            .unique()
            .tolist()
        )
        if mun_opts:
            if st.session_state["form_municipio"] not in mun_opts:
                st.session_state["form_municipio"] = mun_opts[0]
            municipio_sel = st.selectbox("Municipio", options=mun_opts, key="form_municipio")
        else:
            municipio_sel = st.text_input("Municipio", key="form_municipio")
    else:
        municipio_sel = st.text_input("Municipio", key="form_municipio")

    c_scian, c_cp = st.columns([1.2, 1])
    with c_scian:
        scian_sel = st.text_input("SCIAN (6 díg.)", max_chars=6, key="form_scian")
    with c_cp:
        cp_sel = st.text_input("C.P. (opc.)", max_chars=5, key="form_cp")

    giro_sel = st.text_input("Giro económico (opcional)", key="form_giro")

    ejecutar = st.button("Actualizar Simulación", type="primary", use_container_width=True)

    st.markdown('<div class="sidebar-section-label">Conexión IA (Groq)</div>', unsafe_allow_html=True)
    groq_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        placeholder="gsk_...",
        label_visibility="collapsed",
    )

    n_registros = f"{len(df_siem):,}" if df_siem is not None else "Artefacto local"
    ia_status = "API Key lista" if groq_key else "Sin API Key"
    st.markdown(
        f"""
        <div class="status-widget">
            <div style="color:#E2E8F0; font-weight:600; margin-bottom:4px;">
                <span class="pulse-dot"></span>CatBoost Engine Activo
            </div>
            <div style="color:#94A3B8;">Muestra SIEM: <b>{n_registros}</b> reg.</div>
            <div style="color:#94A3B8;">Groq LLM: <b>{ia_status}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 4. EVALUACIÓN REACTIVA EN TIEMPO REAL
# ---------------------------------------------------------------------------
try:
    features = normalize_features(estado_sel, municipio_sel, scian_sel, cp_sel, giro_sel)
    result = predict_one(bundle, features)
    inputs = {
        "estado": estado_sel,
        "municipio": municipio_sel,
        "scian": scian_sel,
        "cp": cp_sel,
        "giro": giro_sel,
    }
    taxonomia = analizar_taxonomia_negocio(
        scian_sel, result, giro_sel, municipio_sel, estado_sel
    )
    error_msg = None
except Exception as exc:
    error_msg = str(exc)

col_head1, col_head2 = st.columns([3, 1.2])
with col_head1:
    st.markdown(f"### DASHBOARD / **{vista.upper()}**")
    st.caption("Estimación de personal ocupado por establecimiento · Modelo CatBoost (SIEM Oct 2025)")
with col_head2:
    st.markdown(
        f"<div style='text-align:right; padding-top:10px;'>"
        f"<span style='background:#161C30; border:1px solid #283354; padding:6px 14px; "
        f"border-radius:20px; font-size:0.8rem; color:#38BDF8;'>● {estado_sel} · SCIAN {scian_sel}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

if error_msg:
    st.error(f"Error en los datos ingresados: {error_msg}")
    st.stop()

# ---------------------------------------------------------------------------
# VISTA 1: PREDICTOR INTERACTIVO, GRÁFICAS Y GROQ API
# ---------------------------------------------------------------------------
if vista == "Predictor & Diagnóstico IA":
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f"""
            <div class="kpi-card-accent-purple">
                <div class="kpi-title">Rango Estimado</div>
                <div class="kpi-value">{result['prediction']}</div>
                <div class="kpi-sub">{result['prediction_description']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f"""
            <div class="kpi-card-accent-cyan">
                <div class="kpi-title">Score Clase Principal</div>
                <div class="kpi-value">{result['top_probability']:.1%}</div>
                <div class="kpi-sub">2da opción: {result['top_alternative']} ({result['second_probability']:.1%})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k3:
        estado_sep = "Baja separación" if result["is_uncertain"] else "Separación clara"
        color_sep = "#F59E0B" if result["is_uncertain"] else "#10B981"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Margen vs 2da Clase</div>
                <div class="kpi-value" style="color:{color_sep};">{result['margin_percentage_points']:.1f} pts</div>
                <div class="kpi-sub">{estado_sep} (umbral 10 pts)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Ubicación & Sector</div>
                <div class="kpi-value" style="font-size:1.35rem;">{inputs['municipio']}</div>
                <div class="kpi-sub">{inputs['estado']} · CP {inputs['cp'] or 'N/A'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Fila 2: Gráficas principales + Mapa focalizado
    g1, g2, g3 = st.columns([1.1, 1.2, 1.3])

    labels = list(result["probabilities"].keys())
    values = [result["probabilities"][k] * 100 for k in labels]
    colors = ["#06B6D4", "#8B5CF6", "#EC4899"]

    with g1:
        st.markdown("**Distribución por Tamaño (Dona)**")
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.65,
                    marker=dict(colors=colors, line=dict(color="#0B0E17", width=3)),
                    textinfo="percent",
                    textfont=dict(color="#FFFFFF", size=13),
                    hovertemplate="<b>%{label} empleados</b><br>Score: %{value:.1f}%<extra></extra>",
                )
            ]
        )
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10),
            height=260,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.18,
                xanchor="center",
                x=0.5,
                font=dict(color="#CBD5E1"),
            ),
            annotations=[
                dict(
                    text=f"<b>{result['prediction']}</b>",
                    x=0.5,
                    y=0.5,
                    font_size=16,
                    font_color="#FFFFFF",
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with g2:
        st.markdown("**Comparativa de Scores (%)**")
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=values,
                    y=labels,
                    orientation="h",
                    marker=dict(color=colors, cornerradius=8),
                    text=[f"{v:.1f}%" for v in values],
                    textposition="outside",
                    textfont=dict(color="#F8FAFC"),
                    hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
                )
            ]
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=40),
            height=260,
            xaxis=dict(
                range=[0, 110],
                showgrid=True,
                gridcolor="#1E253B",
                tickfont=dict(color="#94A3B8"),
            ),
            yaxis=dict(tickfont=dict(color="#F8FAFC", size=12)),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with g3:
        st.markdown(f"**Focalización Geográfica ({inputs['estado']})**")
        geojson = get_mexico_geojson()
        if geojson:
            df_map_focus = pd.DataFrame({"estado": ESTADOS_MEXICO})
            df_map_focus["geo_name"] = df_map_focus["estado"].map(
                lambda x: GEOJSON_NAME_MAP.get(x, x.title())
            )
            df_map_focus["Destacado"] = df_map_focus["estado"].apply(
                lambda x: 100 if x == inputs["estado"] else 15
            )
            fig_mini_map = px.choropleth(
                df_map_focus,
                geojson=geojson,
                locations="geo_name",
                featureidkey="properties.name",
                color="Destacado",
                color_continuous_scale=["#1A2138", "#06B6D4"],
                hover_name="estado",
                hover_data={"Destacado": False, "geo_name": False},
            )
            fig_mini_map.update_geos(
                fitbounds="locations",
                visible=False,
                bgcolor="rgba(0,0,0,0)",
            )
            fig_mini_map.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=0, b=0, l=0, r=0),
                height=260,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_mini_map, use_container_width=True)
        else:
            st.info("Conecta a internet para visualizar el mapa interactivo de México.")

    # Fila 3: Gráficas Interactivas de Perfilamiento + Velocímetro de Confianza
    c_left, c_right = st.columns([1.65, 1])

    with c_left:
        st.markdown("#### Perfilamiento Gráfico del Negocio (4 Dimensiones)")

        st.markdown(
            f"""
            <div class="tax-pill-row">
                <div class="tax-pill">
                    <div class="tax-pill-k">1 · Actividad Económica</div>
                    <div class="tax-pill-v">{taxonomia['actividad']}</div>
                </div>
                <div class="tax-pill tax-pill-purple">
                    <div class="tax-pill-k">2 · Estructura Legal / Propiedad</div>
                    <div class="tax-pill-v">{taxonomia['legal']}</div>
                </div>
                <div class="tax-pill tax-pill-emerald">
                    <div class="tax-pill-k">3 · Tamaño y Alcance</div>
                    <div class="tax-pill-v">{taxonomia['tamano']}</div>
                </div>
                <div class="tax-pill tax-pill-pink">
                    <div class="tax-pill-k">4 · Modelo de Negocio</div>
                    <div class="tax-pill-v">{taxonomia['modelo']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            r_vals = taxonomia["radar_values"] + [taxonomia["radar_values"][0]]
            r_labs = taxonomia["radar_labels"] + [taxonomia["radar_labels"][0]]
            fig_radar = go.Figure(
                data=[
                    go.Scatterpolar(
                        r=r_vals,
                        theta=r_labs,
                        fill="toself",
                        fillcolor="rgba(6, 182, 212, 0.22)",
                        line=dict(color="#06B6D4", width=2.5),
                        marker=dict(color="#A855F7", size=7),
                        hovertemplate="<b>%{theta}</b><br>Índice: %{r}/100<extra></extra>",
                    )
                ]
            )
            fig_radar.update_layout(
                title=dict(text="Índice de Madurez (Radar)", font=dict(size=13, color="#CBD5E1"), x=0.5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=290,
                margin=dict(t=40, b=25, l=35, r=35),
                polar=dict(
                    bgcolor="rgba(20, 25, 43, 0.6)",
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100],
                        showticklabels=False,
                        gridcolor="#232D4B",
                        linecolor="#232D4B",
                    ),
                    angularaxis=dict(
                        tickfont=dict(size=10, color="#CBD5E1"),
                        gridcolor="#232D4B",
                        linecolor="#232D4B",
                    ),
                ),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with chart_col2:
            niveles_y = [
                "4 · Tamaño y Alcance",
                "3 · Estructura Legal",
                "2 · Modelo de Negocio",
                "1 · Actividad Económica",
            ]
            niveles_texto = [
                taxonomia["tamano"],
                taxonomia["legal"],
                taxonomia["modelo"],
                taxonomia["macro_sector"],
            ]
            niveles_val = [100, 82, 65, 48]
            niveles_col = ["#EC4899", "#8B5CF6", "#06B6D4", "#4F46E5"]

            fig_levels = go.Figure()

            fig_levels.add_trace(
                go.Bar(
                    x=[100, 100, 100, 100],
                    y=niveles_y,
                    orientation="h",
                    marker=dict(color="rgba(30, 39, 66, 0.45)", cornerradius=8),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

            fig_levels.add_trace(
                go.Bar(
                    x=niveles_val,
                    y=niveles_y,
                    orientation="h",
                    marker=dict(color=niveles_col, cornerradius=8),
                    text=niveles_texto,
                    textposition="inside",
                    insidetextanchor="start",
                    textfont=dict(color="#FFFFFF", size=11, family="Inter"),
                    hovertemplate="<b>%{y}</b><br>%{text}<extra></extra>",
                    showlegend=False,
                )
            )

            fig_levels.update_layout(
                title=dict(
                    text="Taxonomía Jerárquica",
                    font=dict(size=13, color="#CBD5E1"),
                    x=0.5,
                ),
                barmode="overlay",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=290,
                margin=dict(t=40, b=15, l=10, r=15),
                xaxis=dict(visible=False, range=[0, 105]),
                yaxis=dict(
                    tickfont=dict(color="#94A3B8", size=11),
                    gridcolor="rgba(0,0,0,0)",
                ),
            )
            st.plotly_chart(fig_levels, use_container_width=True)

        # Panel interactivo Groq AI debajo de las gráficas
        b1, b2, b3 = st.columns(3)
        enfoque_elegido = None
        with b1:
            if st.button("Profundizar 4 Ejes (IA)", use_container_width=True):
                enfoque_elegido = "Taxonomía 4 Ejes"
        with b2:
            if st.button("Riesgos y Mercado", use_container_width=True):
                enfoque_elegido = "Riesgos y Competencia"
        with b3:
            if st.button("Estrategia y Crédito", type="primary", use_container_width=True):
                enfoque_elegido = "Estrategia y Crecimiento"

        if enfoque_elegido:
            st.session_state["groq_enfoque"] = enfoque_elegido
            with st.spinner(f"Generando análisis ({enfoque_elegido}) con Llama-3.3-70B..."):
                st.session_state["groq_response"] = generar_analisis_groq(
                    groq_key, inputs, result, enfoque_elegido
                )

        enfoque_actual = st.session_state.get("groq_enfoque", "Asistente Groq Listo")
        respuesta_ia = st.session_state.get(
            "groq_response",
            "Selecciona uno de los botones superiores para que **Llama-3.3-70B (Groq API)** redacte "
            "el análisis económico estratégico correspondiente a este perfil.",
        )

        st.markdown(
            f"""
            <div class="ia-panel">
                <div class="ia-header">
                    <span style="font-weight:600; color:#F8FAFC; font-size:0.88rem;">Diagnóstico Inteligente (Groq LLM)</span>
                    <span class="ia-badge">● {enfoque_actual}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(respuesta_ia)

    with c_right:
        st.markdown("#### Vector de Entrada & Confianza")
        row_clean = features.replace("__MISSING__", "No proporcionado").iloc[0]

        badges_html = '<div class="var-card">'
        etiquetas = {
            "estado": "Estado",
            "municipio": "Municipio",
            "scian": "Código SCIAN",
            "cp": "Código Postal",
            "giro": "Giro Económico",
        }
        for k, label in etiquetas.items():
            badges_html += (
                f'<div class="var-row">'
                f'<span class="var-key">{label}</span>'
                f'<span class="var-val" title="{row_clean[k]}">{row_clean[k]}</span>'
                f'</div>'
            )
        badges_html += "</div>"
        st.markdown(badges_html, unsafe_allow_html=True)

        margen = result["margin_percentage_points"]
        color_gauge = "#F59E0B" if result["is_uncertain"] else "#10B981"

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=margen,
                number={"suffix": " pts", "font": {"size": 24, "color": "#F8FAFC"}},
                delta={
                    "reference": 10.0,
                    "increasing": {"color": "#10B981"},
                    "decreasing": {"color": "#F59E0B"},
                    "font": {"size": 12},
                },
                title={
                    "text": "Margen vs Umbral (10 pts)",
                    "font": {"size": 13, "color": "#CBD5E1"},
                },
                gauge={
                    "axis": {"range": [0, 40], "tickcolor": "#64748B", "tickfont": {"size": 10}},
                    "bar": {"color": color_gauge, "thickness": 0.32},
                    "bgcolor": "#13182B",
                    "borderwidth": 1,
                    "bordercolor": "#232D4B",
                    "steps": [
                        {"range": [0, 10], "color": "rgba(245, 158, 11, 0.16)"},
                        {"range": [10, 40], "color": "rgba(16, 185, 129, 0.14)"},
                    ],
                    "threshold": {
                        "line": {"color": "#EF4444", "width": 3},
                        "thickness": 0.8,
                        "value": 10.0,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            height=225,
            margin=dict(t=40, b=10, l=25, r=25),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        if result["is_uncertain"]:
            st.caption(
                f"⚠️ Diferencia de **{margen:.1f} pts** (< 10 pts) entre **{result['prediction']}** "
                f"y **{result['top_alternative']}**."
            )
        else:
            st.caption(
                f"✅ Separación clara de **{margen:.1f} pts** frente a **{result['top_alternative']}**."
            )

    # Fila 4: Contexto estadístico del estado seleccionado
    if df_siem is not None and "municipio" in df_siem.columns:
        df_est = df_siem[df_siem["estado"] == inputs["estado"]]
        if not df_est.empty:
            st.markdown(f"#### Actividad Empresarial en **{inputs['estado']}** (Muestra SIEM 2025)")
            top_muns = df_est["municipio"].value_counts().head(10).reset_index()
            top_muns.columns = ["Municipio", "Establecimientos"]
            top_muns["Color"] = top_muns["Municipio"].apply(
                lambda m: "#06B6D4" if str(m).upper() == inputs["municipio"] else "#4F46E5"
            )
            fig_state_trend = go.Figure(
                data=[
                    go.Bar(
                        x=top_muns["Municipio"],
                        y=top_muns["Establecimientos"],
                        marker=dict(color=top_muns["Color"], cornerradius=6),
                        text=top_muns["Establecimientos"],
                        textposition="outside",
                        textfont=dict(color="#CBD5E1", size=11),
                    )
                ]
            )
            fig_state_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=230,
                margin=dict(t=15, b=10, l=10, r=10),
                xaxis=dict(tickfont=dict(color="#CBD5E1", size=11)),
                yaxis=dict(showgrid=True, gridcolor="#1E253B", tickfont=dict(color="#94A3B8")),
            )
            st.plotly_chart(fig_state_trend, use_container_width=True)

# ---------------------------------------------------------------------------
# VISTA 2: MAPA NACIONAL INTERACTIVO
# ---------------------------------------------------------------------------
else:
    st.markdown("#### Distribución Nacional de Establecimientos (SIEM 2025)")

    geojson = get_mexico_geojson()
    if df_siem is not None and geojson is not None:
        f1, f2 = st.columns([1, 2])
        with f1:
            filtro_estado = st.selectbox(
                "Filtrar detalle por Estado:",
                ["TODOS"] + ESTADOS_MEXICO,
                index=0,
            )
        with f2:
            st.caption(
                "Explora la concentración de establecimientos registrados en datos.gob.mx (SIEM). "
                "Pasa el cursor sobre cada estado para ver el conteo exacto."
            )

        conteo_estados = (
            df_siem["estado"]
            .value_counts()
            .reindex(ESTADOS_MEXICO, fill_value=0)
            .reset_index()
        )
        conteo_estados.columns = ["estado", "Establecimientos"]
        conteo_estados["geo_name"] = conteo_estados["estado"].map(
            lambda x: GEOJSON_NAME_MAP.get(x, x.title())
        )

        m_col1, m_col2 = st.columns([1.8, 1])

        with m_col1:
            fig_mapa = px.choropleth(
                conteo_estados,
                geojson=geojson,
                locations="geo_name",
                featureidkey="properties.name",
                color="Establecimientos",
                color_continuous_scale=["#14192B", "#4F46E5", "#06B6D4", "#34D399"],
                hover_name="estado",
                hover_data={"Establecimientos": ":,", "geo_name": False},
            )
            fig_mapa.update_geos(
                fitbounds="locations",
                visible=False,
                bgcolor="rgba(0,0,0,0)",
            )
            fig_mapa.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10, l=0, r=0),
                height=480,
                coloraxis_colorbar=dict(
                    title=dict(text="Empresas", font=dict(color="#CBD5E1")),
                    tickfont=dict(color="#CBD5E1"),
                ),
            )
            st.plotly_chart(fig_mapa, use_container_width=True)

        with m_col2:
            st.markdown("**Top 10 Estados con Mayor Actividad**")
            top10 = conteo_estados.sort_values("Establecimientos", ascending=True).tail(10)
            fig_top = px.bar(
                top10,
                x="Establecimientos",
                y="estado",
                orientation="h",
                color="Establecimientos",
                color_continuous_scale=["#4F46E5", "#06B6D4"],
            )
            fig_top.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10, l=10, r=10),
                height=480,
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#1E253B", tickfont=dict(color="#94A3B8")),
                yaxis=dict(title="", tickfont=dict(color="#F8FAFC", size=11)),
            )
            st.plotly_chart(fig_top, use_container_width=True)

        if filtro_estado != "TODOS" and "municipio" in df_siem.columns:
            st.markdown(f"#### Municipios líderes en **{filtro_estado}**")
            df_mun = (
                df_siem[df_siem["estado"] == filtro_estado]["municipio"]
                .value_counts()
                .head(12)
                .reset_index()
            )
            df_mun.columns = ["Municipio", "Establecimientos"]
            fig_mun = px.area(
                df_mun,
                x="Municipio",
                y="Establecimientos",
                markers=True,
                color_discrete_sequence=["#8B5CF6"],
            )
            fig_mun.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
                xaxis=dict(gridcolor="#1E253B", tickfont=dict(color="#CBD5E1")),
                yaxis=dict(gridcolor="#1E253B", tickfont=dict(color="#CBD5E1")),
            )
            st.plotly_chart(fig_mun, use_container_width=True)
    else:
        st.warning(
            "No se encontraron los archivos CSV procesados en `data/phase3/` o no hay conexión "
            "para descargar el mapa GeoJSON de México."
        )