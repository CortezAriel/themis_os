import streamlit as st
from openai import OpenAI
import sqlite3
import os
import json
from datetime import datetime
from dotenv import load_dotenv

# CONFIGURACIÓN INTERFAZ
st.set_page_config(
    page_title="Themis OS | Enterprise Law Prompter",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyección de estilos CSS Oscuros de Alto Contraste
st.markdown("""
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0b0d16 !important;
        color: #f1f5f9 !important;
    }
    .stSidebar {
        background-color: #111424 !important;
    }
    .themis-brand {
        font-size: 1.8rem;
        font-weight: 800;
        color: #f59e0b;
        font-family: 'Inter', sans-serif;
    }
    .editor-container {
        background-color: #15192e;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 40px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    .editor-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f59e0b;
        margin-bottom: 5px;
    }
    .method-badge {
        background-color: #1e293b;
        color: #38bdf8;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 6px;
        border: 1px solid #0284c7;
        display: inline-block;
        margin-bottom: 20px;
    }
    .prompt-body {
        font-size: 1.05rem;
        line-height: 1.8;
        color: #cbd5e1;
        white-space: pre-wrap;
    }
    .prompt-body p {
        margin-bottom: 20px !important;
    }
    .panel-card {
        background-color: #15192e;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .panel-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #94a3b8;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .lazy-box {
        background-color: #0b0d16;
        border: 1px solid #2d3748;
        border-radius: 8px;
        padding: 12px;
        font-size: 0.9rem;
        color: #cbd5e1;
    }
    .question-item {
        background-color: #1e2541;
        border-left: 4px solid #ea580c;
        border-radius: 6px;
        padding: 12px;
        margin-bottom: 12px;
    }
    .badge-priority {
        background-color: #451a03;
        color: #f97316;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 2px 6px;
        border-radius: 4px;
        display: inline-block;
        margin-bottom: 6px;
    }
    .question-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 4px;
    }
    .question-desc {
        font-size: 0.85rem;
        color: #94a3b8;
        line-height: 1.4;
    }
    </style>
""", unsafe_allow_html=True)

load_dotenv()
DB_PATH = "db/asistente.db"

# MAPEO DE METODOLOGÍAS CORREGIDO Y OPTIMIZADO
MAPEO_METODOLOGIAS = {
    "Análisis e interpretación de artículos/leyes": {
        "estructura": "Análisis Dogmático",
        "metodo_llm": "Chain-of-Thought (CoT)",
        "descripcion": "Desglosa la estructura del silogismo jurídico paso a paso (Premisa Mayor, Premisa Menor y Conclusión) antes de emitir un criterio."
    },
    "Redacción de escritos, demandas o contratos": {
        "estructura": "Escritura Judicial Corporativa",
        "metodo_llm": "Framework RTF (Role-Task-Format)",
        "descripcion": "Asigna un rol legal avanzado, define la tarea de redacción y condiciona la salida estrictamente a cláusulas numeradas, prolegómenos y cierre formal de estilo forense."
    },
    "Revisión y detección de riesgos en documentos": {
        "estructura": "Auditoría de Riesgos",
        "metodo_llm": "Framework RISEN (Enfoque Narrowing)",
        "descripcion": "Aplica límites de exclusión rigurosos (Narrowing) para identificar de forma explícita factores de nulidad procesal, vicios del consentimiento y riesgos de contingencia económica."
    },
    "Preparación de argumentos para audiencias o litigios": {
        "estructura": "Teoría del Caso y Debate",
        "metodo_llm": "Dynamic Scenario Mocking",
        "descripcion": "Fuerza al LLM a adoptar en paralelo la postura del Juez de la causa y de la contraparte para simular líneas de objeción y debilidades argumentativas."
    },
    "Búsqueda de vacíos legales o contradicciones normativas": {
        "estructura": "Análisis de Antinomias",
        "metodo_llm": "Tree-of-Thought (ToT)",
        "descripcion": "Evalúa múltiples ramas regulatorias de forma simultánea para detectar colisiones jerárquicas entre leyes especiales, códigos base y la Constitución."
    },
    "Diseño de estrategias de cumplimiento normativo (Compliance)": {
        "estructura": "Regulatory Compliance",
        "metodo_llm": "Framework RISEN Regulatorio",
        "descripcion": "Establece restricciones estrictas (Narrowing) mapeando mandatos vigentes obligatorios contra matrices de riesgos corporativos y sanciones."
    },
    "Resumen y extracción de hechos clave de un expediente": {
        "estructura": "Análisis Fáctico",
        "metodo_llm": "Schema-Guided Extraction",
        "descripcion": "Aísla datos estructurados bajo un esquema rígido e inamovible: Cronología de hechos, Sujetos (Activo/Pasivo), Evidencias aportadas y Pretensiones."
    }
}

client_nvidia = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

def obtener_conexion_db():
    os.makedirs("db", exist_ok=True)
    return sqlite3.connect(DB_PATH)

# Inicialización de estados de sesión optimizados
if "chat_id_activo" not in st.session_state:
    st.session_state.chat_id_activo = None
if "ultimo_prompt_usuario" not in st.session_state:
    st.session_state.ultimo_prompt_usuario = ""
if "respuesta_estructurada" not in st.session_state:
    st.session_state.respuesta_estructurada = {
        "titulo": "Nuevo Prompt", 
        "prompt_final": "El prompt optimizado con ingeniería avanzada aparecerá en este panel...", 
        "preguntas_mejora": []
    }

# SIDEBAR: PERSISTENCIA E HISTORIAL DE HILOS
with st.sidebar:
    st.markdown("<div class='themis-brand'>⚖️ THEMIS OS</div>", unsafe_allow_html=True)
    st.caption("Especialista en Ingeniería de Prompts Jurídicos")
    st.markdown("---")
    
    if st.button("➕ Nuevo Hilo de Chat", use_container_width=True):
        st.session_state.chat_id_activo = None
        st.session_state.ultimo_prompt_usuario = ""
        st.session_state.respuesta_estructurada = {"titulo": "Nuevo Prompt", "prompt_final": "El prompt optimizado con ingeniería avanzada aparecerá en este panel...", "preguntas_mejora": []}
        st.rerun()

    st.markdown("### 🕒 Hilos de Chat Guardados")
    conn = obtener_conexion_db()
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS chats (id INTEGER PRIMARY KEY AUTOINCREMENT, titulo TEXT, area_legal TEXT, tipo_estructura TEXT, fecha_creacion TEXT)")
    cursor.execute("CREATE TABLE IF NOT EXISTS mensajes (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER, rol TEXT, contenido TEXT, fecha TEXT)")
    cursor.execute("SELECT id, titulo, tipo_estructura FROM chats ORDER BY id DESC")
    hilos = cursor.fetchall()
    conn.close()

    for idx_id, title_str, tipo_est in hilos:
        col_select, col_del = st.columns([4, 1])
        with col_select:
            if st.button(f"💬 {title_str[:20]}", key=f"btn_chat_{idx_id}", use_container_width=True):
                st.session_state.chat_id_activo = idx_id
                conn = obtener_conexion_db()
                cursor = conn.cursor()
                cursor.execute("SELECT contenido FROM mensajes WHERE chat_id = ? AND rol = 'assistant' ORDER BY id DESC LIMIT 1", (idx_id,))
                last_msg = cursor.fetchone()
                cursor.execute("SELECT contenido FROM mensajes WHERE chat_id = ? AND rol = 'user' ORDER BY id ASC LIMIT 1", (idx_id,))
                first_user_msg = cursor.fetchone()
                conn.close()
                
                if first_user_msg:
                    st.session_state.ultimo_prompt_usuario = first_user_msg[0]
                if last_msg:
                    try:
                        st.session_state.respuesta_structured = json.loads(last_msg[0])
                        st.session_state.respuesta_estructurada = st.session_state.respuesta_structured
                    except json.JSONDecodeError:
                        st.session_state.respuesta_estructurada = {"titulo": title_str, "prompt_final": last_msg[0], "preguntas_mejora": []}
                st.rerun()
        with col_del:
            if st.button("🗑️", key=f"del_chat_{idx_id}"):
                conn = obtener_conexion_db()
                conn.execute("DELETE FROM chats WHERE id = ?", (idx_id,))
                conn.execute("DELETE FROM mensajes WHERE chat_id = ?", (idx_id,))
                conn.commit()
                conn.close()
                if st.session_state.chat_id_activo == idx_id:
                    st.session_state.chat_id_activo = None
                st.rerun()

# CONFIGURACIÓN DE PARÁMETROS GENERALES
st.markdown("## 🌐 Asistente General")
col_pais, col_tarea, col_file = st.columns([1, 2, 1.5])

with col_pais:
    st.selectbox("País de la Legislación:", ["El Salvador 🇸🇻"])
    
with col_tarea:
    tarea_seleccionada = st.selectbox("Selecciona la Tarea Jurídica:", list(MAPEO_METODOLOGIAS.keys()))
    meta_config = MAPEO_METODOLOGIAS[tarea_seleccionada]

with col_file:
    archivo_adjunto = st.file_uploader("📎 Documento de Soporte Directo (.pdf)", type=["pdf"])

st.markdown("---")

# DASHBOARD EN 2 COLUMNAS
col_panel_izquierdo, col_editor_derecho = st.columns([1, 1.6], gap="large")

with col_panel_izquierdo:
    st.markdown("### Parámetros e Inputs")
    
    if st.session_state.ultimo_prompt_usuario:
        st.markdown(f"""
        <div class="panel-card">
            <div class="panel-label">Lazy prompt original</div>
            <div class="lazy-box">{st.session_state.ultimo_prompt_usuario}</div>
        </div>
        """, unsafe_allow_html=True)
        
    preguntas_lista = st.session_state.respuesta_estructurada.get("preguntas_mejora", [])
    if preguntas_lista:
        st.markdown(f"""
        <div class="panel-card">
            <div class="panel-label">Mejora tu prompt cooperativamente ({len(preguntas_lista)} sugerencias)</div>
        """, unsafe_allow_html=True)
        for idx, q in enumerate(preguntas_lista):
            st.markdown(f"""
            <div class="question-item">
                <span class="badge-priority">{q.get('prioridad', 'High Priority')}</span>
                <div class="question-title">{idx + 1}. {q.get('pregunta', '')}</div>
                <div class="question-desc">{q.get('contexto', '')}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        with st.form(key="form_mejora_directo"):
            respuestas_usuario = st.text_area("Añade información o responde a las preguntas superiores:")
            if st.form_submit_button("Actualizar e Inyectar Mejoras", use_container_width=True) and respuestas_usuario:
                st.session_state.ultimo_prompt_usuario += f" [Respuestas de contexto: {respuestas_usuario}]"
                st.rerun()

with col_editor_derecho:
    titulo_doc = st.session_state.respuesta_estructurada.get("titulo", "Develop Advanced Prompt")
    prompt_contenido = st.session_state.respuesta_estructurada.get("prompt_final", "El prompt optimizado aparecerá aquí...")
    
    st.markdown(f"""
    <div class="editor-container">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom:5px;">
            <div class="editor-title">{titulo_doc}</div>
            <div style="color: #10b981; font-size: 0.85rem; font-weight: 500;">✓ Autosaved</div>
        </div>
        <div class="method-badge">⚙️ Arquitectura LLM: {meta_config['metodo_llm']}</div>
        <hr style="border: 0; border-top: 1px solid #2d3748; margin-bottom: 20px;">
        <div class="prompt-body">{prompt_contenido}</div>
    </div>
    """, unsafe_allow_html=True)

# LÓGICA DE PROCESAMIENTO GENERAL CON NATIVE WEB SEARCH DE GLM
if prompt_usuario := st.chat_input("Escribe los requerimientos generales de tu tarea o caso legal..."):
    st.session_state.ultimo_prompt_usuario = prompt_usuario
    
    # Lectura del PDF adjunto para inyección directa si existiera por sesión
    contexto_pdf = ""
    if archivo_adjunto is not None:
        try:
            from pypdf import PdfReader
            reader = PdfReader(archivo_adjunto)
            texto_extraido = "\n".join(page.extract_text() for page in reader.pages[:15] if page.extract_text())
            contexto_pdf = f"\n=== TEXTO DEL DOCUMENTO ADJUNTO ===\n{texto_extraido[:12000]}"
        except Exception as e:
            contexto_pdf = f"\n[Error leyendo PDF: {e}]"

    # Instrucción del sistema estructurada de nivel Senior
    system_instruction = f"""Eres un Ingeniero de Prompts Legal de IA Senior experto en el marco legal general de El Salvador.
Tu misión consiste en transformar la solicitud 'lazy' o vaga de un abogado en un prompt altamente técnico, estructurado y blindado para ser ejecutado en otros modelos de lenguaje.

=== ACTIVACIÓN DE HERRAMIENTA OBLIGATORIA ===
Debes activar de forma prioritaria tu navegación por internet en fuentes oficiales gubernamentales de El Salvador (sitios como .gob.sv, jurisprudencia e índices oficiales) para fundamentar la estructura normativa si el caso lo amerita.
{contexto_pdf}

=== METODOLOGÍA CIENTÍFICA REQUERIDA ===
Para esta tarea debes aplicar el framework: {meta_config['metodo_llm']}.
Descripción operativa: {meta_config['descripcion']}

=== REGLAS DE CONSTRUCCIÓN DEL PROMPT FINAL ===
1. ESTRUCTURA VISUAL NATIVA: El contenido del campo "prompt_final" debe entregarse exclusivamente formateado con párrafos limpios utilizando la etiqueta HTML <p>...</p> y saltos de línea claros. Debe incluir secciones bien marcadas como: [ROL], [CONTEXTO DE LA CAUSA], [MARCO NORMATIVO EXIGIDO] e [INSTRUCCIONES DE DESPLIEGUE].
2. EXIGENCIA DE CITAS: El prompt final diseñado debe obligar explícitamente al LLM que lo reciba a citar los artículos e incisos exactos de la ley de El Salvador que apliquen a la materia.

=== FORMATO ESTRICTO DE SALIDA COMPLIANCE ===
Genera única y exclusivamente una estructura JSON válida. No uses bloques de código envolventes markdown (```json).
{{
  "titulo": "Meta-Prompt Optimizado: {meta_config['estructura']}",
  "prompt_final": "<p>[ROL EXIGIDO]<br>Actúa como abogado senior con especialidad en...</p><p>[MARCO REGULATORIO INTERNO]<br>Deberás realizar búsquedas y citar obligatoriamente los artículos aplicables de...</p>",
  "preguntas_mejora": [
    {{
      "prioridad": "High Priority",
      "pregunta": "Plantea una duda crítica sobre el caso que un abogado deba aclarar para perfeccionar el prompt.",
      "contexto": "Explica la razón jurídica por la cual esta pregunta cambia el rumbo estratégico del prompt."
    }}
  ]
}}
Requerimiento original del usuario: "{prompt_usuario}" """

    with st.spinner("Ejecutando razonamiento legal y optimización de prompt..."):
        try:
            completion = client_nvidia.chat.completions.create(
                model="z-ai/glm-5.2",
                messages=[{"role": "user", "content": system_instruction}],
                temperature=0.3,
                max_tokens=3000
            )
            raw_response = completion.choices[0].message.content.strip()
            
            # Sanitización manual de bloques de código en crudo
            if raw_response.startswith("```json"): raw_response = raw_response[7:-3].strip()
            elif raw_response.startswith("```"): raw_response = raw_response[3:-3].strip()
            
            data_json = json.loads(raw_response)
            st.session_state.respuesta_estructurada = data_json
            
            # PERSISTENCIA EN LA BASE DE DATOS LOCAL
            conn = obtener_conexion_db()
            cursor = conn.cursor()
            ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            if st.session_state.chat_id_activo is None:
                cursor.execute(
                    "INSERT INTO chats (titulo, area_legal, tipo_estructura, fecha_creacion) VALUES (?, 'Derecho General SV', ?, ?)",
                    (data_json.get("titulo", "Caso Procesado"), meta_config['estructura'], ahora)
                )
                st.session_state.chat_id_activo = cursor.lastrowid
            
            cursor.execute(
                "INSERT INTO mensajes (chat_id, rol, contenido, fecha) VALUES (?, 'user', ?, ?)",
                (st.session_state.chat_id_activo, prompt_usuario, ahora)
            )
            cursor.execute(
                "INSERT INTO mensajes (chat_id, rol, contenido, fecha) VALUES (?, 'assistant', ?, ?)",
                (st.session_state.chat_id_activo, raw_response, ahora)
            )
            
            conn.commit()
            conn.close()
            st.rerun()
            
        except Exception as e:
            st.session_state.respuesta_estructurada = {
                "titulo": "Error de Procesamiento", 
                "prompt_final": f"<p>Ocurrió un error al contactar al motor de IA o al formatear el JSON: {str(e)}</p>", 
                "preguntas_mejora": []
            }