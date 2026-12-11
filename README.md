# Baches Perú AI — Sistema Multimodal Completo (YOLO26s-seg + RAG CE.010/MCV + DeepSeek/Gemini)

> **Proyecto Aplicado de Inteligencia Artificial — Especialización en Ciencia de Datos, Escuela de Posgrado UPeU (2026–2027).**  
> **Integrantes:** Benavidez Yzquierdo Sanchez (`@BenavidezYzquierdoSanchez`) · Jeson Daniel Chambi Aguilar  
> **Docente:** Dr. Marcondes Ricarte

## 1. Descripción General
**Baches Perú AI** integra los **3 checkpoints reales entrenados de `YOLO26s-seg`** (`exp-v3.pt`, `exp-s43.pt`, `exp-s44.pt`) y los **PDFs normativos oficiales del Perú** (`CE.010 Pavimentos Urbanos` y `Manual de Carreteras MCV MTC`) con **Baches Perú Copilot**, una capa funcional de **IA Generativa (Agente Pydantic + RAG Híbrido BM25 + TF-IDF)** compatible con **DeepSeek API** (`deepseek-chat` / `deepseek-reasoner`), **Google Gemini**, **OpenAI/Groq**, **Ollama local** y **Modo Offline Certificado**.

## 2. Modelos Entrenados Integrados (`models/`)
| Archivo | Semilla | imgsz | Épocas | Val Box mAP@0.5 | Val Mask mAP@0.5 | Fitness | Rol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `models/exp-v3.pt` | 42 | 960 | 150 | 0.8056 | 0.7737 | 0.98524 | Modelo principal por defecto |
| `models/exp-s43.pt` | 43 | 960 | 150 | 0.7948 | 0.7701 | 0.98226 | Réplica multi-semilla / Ensamble |
| `models/exp-s44.pt` | 44 | 960 | 150 | 0.8028 | 0.7722 | 0.97982 | Réplica multi-semilla / Ensamble |

La aplicación permite ejecutar cada checkpoint individualmente o en **Modo Ensamble Multi-Semilla (consenso por IoU)**.

## 3. Documentos PDF Oficiales Incluidos
- `data/normativa/pdfs/CE.010 Pavimentos Urbanos DS N° 010-2010.pdf` (71 páginas) — indexable con un clic desde la barra lateral.
- `data/normativa/pdfs/MAN_9 MCV-2014_2016.pdf` (636 páginas) — Manual de Carreteras: Mantenimiento o Conservación Vial (MTC).
- `docs/references/Baches_for_IEEEAccess.pdf` — Artículo científico base del proyecto.
- `docs/references/9520093_8204_Rubrica_Proyecto_IA_UPeU.pdf` — Guía oficial y rúbrica del proyecto aplicado UPeU.

## 4. Configuración de DeepSeek API (y otros proveedores)
1. Copie `.env.example` a `.env` (nunca suba `.env` a GitHub) o ingrese la clave en la barra lateral de Streamlit.
2. Para usar **DeepSeek API**:
   ```env
   LLM_PROVIDER=deepseek
   DEEPSEEK_API_KEY=sk-tu-clave-deepseek
   DEEPSEEK_MODEL=deepseek-chat
   DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
   ```
   También soporta `deepseek-reasoner` (maneja automáticamente la omisión de `temperature` y el puente de telemetría visual YOLO26s-seg → razonamiento normativo).
3. En la barra lateral cuenta con el botón **🔌 Probar conexión API** para verificar conectividad inmediata.

## 5. Ejecución Local (Windows / Linux / macOS)
- **Windows:** doble clic en `run_app.bat`
- **Linux / macOS:** `./run_app.sh`
- **Manual:**
  ```bash
  python -m venv .venv
  source .venv/bin/activate   # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  python -m unittest discover -s tests -v
  python -m eval.rag_eval
  python -m eval.security_tests
  streamlit run app/app.py
  ```
