# RAG Local — Llama 3.1 + ChromaDB + Streamlit

Aplicación de chat con documentos 100 % local. Sube archivos PDF, TXT o PL y hazles preguntas en lenguaje natural. Sin internet, sin APIs externas, sin claves de pago.

**Autores:** Fredy Reyes 090-22-9800

---

## Requisitos del sistema

| Requisito | Mínimo |
|---|---|
| Python | 3.10+ |
| RAM | 8 GB libres |
| Espacio en disco | ~6 GB (modelos de Ollama) |
| OS | macOS, Linux o Windows |

---

## Paso 1 — Instalar Ollama

Ollama es el servidor que corre los modelos de IA localmente.

**macOS**
```bash
brew install ollama
```

**Linux**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**Windows**
Descarga el instalador desde https://ollama.com/download y ejecútalo.

---

## Paso 2 — Descargar los modelos

Abre una terminal y ejecuta estos dos comandos (la primera descarga tarda varios minutos):

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

Verifica que ambos modelos quedaron instalados:

```bash
ollama list
```

Debes ver `llama3.1` y `nomic-embed-text` en la lista.

---

## Paso 3 — Iniciar Ollama

```bash
ollama serve
```

Deja esta terminal abierta. Ollama escucha en `http://localhost:11434`.

> **macOS:** si tienes la app Ollama en la barra de menú y aparece en ejecución, este paso no es necesario.

---

## Paso 4 — Clonar o descargar el proyecto

```bash
git clone <url-del-repositorio>
cd examen-parcial-2
```

O descarga el ZIP y extráelo.

---

## Paso 5 — Instalar dependencias de Python

Se recomienda usar un entorno virtual:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Luego instala los paquetes:

```bash
pip install -r requirements.txt
```

---

## Paso 6 — Ejecutar la aplicación

```bash
streamlit run app.py
```

El navegador abrirá automáticamente `http://localhost:8501`.

---

## Cómo usar la app

1. En el **panel izquierdo**, haz clic en el área de carga y selecciona uno o más archivos.
2. Haz clic en **⚡ Indexar documentos** y espera la barra de progreso.
3. Cuando aparezca el mensaje de confirmación, escribe tu pregunta en el chat.
4. La respuesta se genera en tiempo real (streaming).

**Formatos soportados:** `.pdf` · `.txt` · `.pl`

---

## Arquitectura del pipeline RAG

```
Archivo subido
      │
      ▼
 PyMuPDFLoader (PDF)
 TextLoader (TXT / PL)
      │
      ▼
 RecursiveCharacterTextSplitter
 chunk_size=500, overlap=50
      │
      ▼
 nomic-embed-text (Ollama)
      │
      ▼
 ChromaDB  ←──── persiste en ./chroma_db/
      │
      │   Pregunta del usuario
      │         │
      │    embedding query
      │         │
      └──► Top-5 fragmentos (distancia coseno ≤ 0.70)
                │
           si no hay resultados → "No encontré información..."
                │
                ▼
         Prompt aumentado → llama3.1 (streaming)
                │
                ▼
          Respuesta en el chat
```

---

## Estructura del proyecto

```
.
├── app.py            # Aplicación principal
├── requirements.txt  # Dependencias Python
├── README.md
├── fuentes/          # Archivos subidos (se crea automáticamente)
└── chroma_db/        # Base de datos vectorial (se crea automáticamente)
```

---

## Solución de problemas

| Error | Solución |
|---|---|
| "Ollama no está corriendo" | Ejecuta `ollama serve` en una terminal |
| "model not found" al indexar | Ejecuta `ollama pull nomic-embed-text` |
| "model not found" al chatear | Ejecuta `ollama pull llama3.1` |
| `ModuleNotFoundError` | Activa el entorno virtual y corre `pip install -r requirements.txt` |
| Respuestas muy lentas | Normal en CPU; llama3.1 necesita ~8 GB de RAM |
| Respuestas incorrectas o fuera de contexto | Borra la carpeta `chroma_db/`, re-indexa los documentos e intenta de nuevo |
