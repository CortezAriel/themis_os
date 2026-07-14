from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI, RateLimitError, APIError
import os, re, time, sqlite3
from dotenv import load_dotenv

load_dotenv()   

DB_PATH = "db/asistente.db"

client_nvidia = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

def resumir_articulo(texto_articulo, numero_articulo, intentos_restantes=3):
    prompt = f"""Resume en una línea corta de qué trata exactamente este artículo legal salvadoreño.
No expliques, no des introducciones, solo di el tema central específico.

{texto_articulo[:800]}

Responde únicamente con el resumen."""

    try:
        completion = client_nvidia.chat.completions.create(
            model="z-ai/glm-5.2",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=50
        )
        return completion.choices[0].message.content.strip()
    except RateLimitError:
        if intentos_restantes > 0:
            print(f"Límite de tasa en {numero_articulo}, esperando 15s...")
            time.sleep(15)
            return resumir_articulo(texto_articulo, numero_articulo, intentos_restantes - 1)
        return None
    except Exception as e:
        print(f"Error para {numero_articulo}: {e}")
        return None

def main():
    os.makedirs("db", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    
    # Crear tablas necesarias de tu esquema si no existieran
    conn.execute("""
        CREATE TABLE IF NOT EXISTS leyes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            articulo TEXT NOT NULL,
            ley TEXT NOT NULL,
            resumen TEXT NOT NULL,
            vigente INTEGER,
            fecha_ultima_reforma TEXT
        )
    """)
    conn.commit()

    # Comprobar si existe el PDF fuente
    pdf_path = "data/codigo_comercio.pdf"
    if not os.path.exists(pdf_path):
        print(f"⚠️ Por favor coloca el archivo PDF oficial en la ruta: {pdf_path}")
        return

    print("Leyendo Código de Comercio oficial...")
    reader = PdfReader(pdf_path)
    texto_completo = "\n".join(page.extract_text() for page in reader.pages)
    articulos = re.split(r'(Art\.\s*\d+\.-)', texto_completo)

    textos_para_chroma = []
    metadatas_para_chroma = []
    ids_para_chroma = []

    for i in range(1, len(articulos), 2):
        numero = articulos[i].strip()
        contenido = articulos[i+1] if i+1 < len(articulos) else ""
        ley = "Código de Comercio de El Salvador"

        # Verificar si ya lo procesamos antes
        fila = conn.execute("SELECT resumen FROM leyes WHERE articulo = ? AND ley = ?", (numero, ley)).fetchone()
        
        if fila:
            resumen = fila[0]
        else:
            print(f"Procesando y resumiendo: {numero}...")
            resumen = resumir_articulo(contenido, numero)
            if not resumen:
                continue
            conn.execute(
                "INSERT INTO leyes (articulo, ley, resumen, vigente, fecha_ultima_reforma) VALUES (?, ?, ?, 1, ?)",
                (numero, ley, resumen, "2026-Actualizado")
            )
            conn.commit()
            time.sleep(0.5)

        textos_para_chroma.append(f"{numero}: {resumen}")
        metadatas_para_chroma.append({"ley": ley, "articulo": numero, "vigente": 1})
        ids_para_chroma.append(f"SV_{numero}".replace(" ", "_").replace(".", ""))

    conn.close()

    if textos_para_chroma:
        print("Sincronizando índices vectoriales locales en ChromaDB...")
        modelo = SentenceTransformer('intfloat/multilingual-e5-large')
        embeddings = modelo.encode(textos_para_chroma, show_progress_bar=True)
        
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        coleccion = chroma_client.get_or_create_collection("legislacion_sv")
        coleccion.upsert(
            documents=textos_para_chroma,
            embeddings=embeddings.tolist(),
            metadatas=metadatas_para_chroma,
            ids=ids_para_chroma
        )
        print("🎉 Sincronización e ingesta completada de forma exitosa.")

if __name__ == "__main__":
    main()