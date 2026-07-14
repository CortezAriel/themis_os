import sqlite3
import os

DB_PATH = "db/asistente.db"

def ejecutar_migracion_avanzada():
    os.makedirs("db", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Tabla de Sesiones de Chat (Cabecera)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titulo TEXT NOT NULL,
            area_legal TEXT NOT NULL,
            tipo_estructura TEXT NOT NULL,
            fecha_creacion TEXT NOT NULL
        )
    """)
    
    # 2. Tabla de Mensajes del Chat (Detalle/Historial conversacional)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS mensajes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            rol TEXT NOT NULL, -- 'user' o 'assistant'
            contenido TEXT NOT NULL,
            fecha TEXT NOT NULL,
            FOREIGN KEY (chat_id) REFERENCES chats(id) ON DELETE CASCADE
        )
    """)
    
    conn.commit()
    conn.close()
    print("🚀 Base de datos migrada al esquema avanzado de Hilos de Chat.")

if __name__ == "__main__":
    ejecutar_migracion_avanzada()