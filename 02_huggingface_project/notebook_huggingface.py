
"(ajusta versiones según tu entorno; si vas a usar GPU, instala `torch` con la build CUDA adecuada)"


# 3) `notebook_huggingface.py`  
#(archivo en formato script con marcadores) `# %%` para celdas — listo para `jupytext` o abrir en VSCode/Jupyter)

# notebook_huggingface.py
# Notebook: Exploración práctica Hugging Face
# Requisitos: ver README.md

# %% [markdown]
# # Proyecto 2 — Hugging Face: Notebook práctico
# Autor: Julio Hernán Zuluaga Zuluaga
# Referencia del laboratorio: /mnt/data/2025_1_IA_1_Lab_08_Repositorios_IA.pdf

# %% [markdown]
# ## 1. Setup e importación de librerías

# %%
import os
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, AutoModel, AutoModelForImageClassification
import torch
from datasets import load_dataset
from PIL import Image
import requests
from io import BytesIO
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import soundfile as sf
import librosa

# %% [markdown]
# ### Configuración opcional: token de Hugging Face (si necesitas descargar repos privados o usar endpoints)
# %%
HF_TOKEN = os.environ.get("HF_TOKEN", None)
if HF_TOKEN:
    from huggingface_hub import login
    login(token=HF_TOKEN)

# %% [markdown]
# ## 2. NLP — Clasificación rápida y embeddings
# Objetivos:
# - Cargar un modelo de clasificación (pequeño) y evaluar ejemplos.
# - Extraer embeddings con sentence-transformers y medir similitud.

# %%
# 2.1 Pipeline de clasificación (ejemplo con distilbert para velocidad)
classifier = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english", device=0 if torch.cuda.is_available() else -1)

examples = [
    "I loved the course, it was extremely useful and clear.",
    "The system crashed many times and the experience was poor.",
    "Average performance, some parts are useful but others need improvement."
]

for ex in examples:
    out = classifier(ex)
    print(ex, "->", out)

# %%
# 2.2 Embeddings con SentenceTransformers (paraphrase-MiniLM para velocidad)
embedder = SentenceTransformer('all-MiniLM-L6-v2')  # ligero y rápido
sentences = [
    "I enjoy learning AI and practical projects.",
    "The lab exercises are challenging but rewarding.",
    "The course materials were incomplete and hard to follow."
]
embs = embedder.encode(sentences)
print("Embeddings shape:", embs.shape)

# Similaridad coseno entre oraciones
sim = cosine_similarity([embs[0]], embs[1:])[0]
print("Similitudes respecto a la primera oración:", sim)

# %% [markdown]
# ## 3. Visión — Clasificación rápida (ejemplo: MobileNet / timm / hf model)
# Objetivos:
# - Cargar un modelo de clasificación de imagen y ejecutar inferencia.
# - Mostrar cómo cambiar a un modelo más grande.

# %%
from transformers import AutoFeatureExtractor, AutoModelForImageClassification

image_model_name = "google/vit-base-patch16-224"  # ejemplo: ajuste según recursos
feature_extractor = AutoFeatureExtractor.from_pretrained(image_model_name)
image_model = AutoModelForImageClassification.from_pretrained(image_model_name)

# Cargar imagen de ejemplo (internet)
img_url = "https://upload.wikimedia.org/wikipedia/commons/9/9a/Pug_600.jpg"  # perro
response = requests.get(img_url)
img = Image.open(BytesIO(response.content)).convert("RGB")
inputs = feature_extractor(images=img, return_tensors="pt")
with torch.no_grad():
    outputs = image_model(**inputs)
logits = outputs.logits
probs = torch.softmax(logits, dim=-1)
topk = torch.topk(probs, k=5)
print("Top logits indices:", topk.indices[0].tolist())
print("Top probabilities:", topk.values[0].tolist())

# Nota: para un mapeo label -> nombre, revisar image_model.config.id2label

# %% [markdown]
# ## 4. Audio — Extracción de embeddings o inferencia ASR (simple)
# Objetivos:
# - Cargar un audio de ejemplo
# - Extraer features (mfcc) o embeddings para clasificación/agrupación

# %%
# Ejemplo: cargar audio y extraer MFCCs con librosa
audio_url = "https://www2.cs.uic.edu/~i101/SoundFiles/StarWars60.wav"  # ejemplo público
# descargar
r = requests.get(audio_url)
open("sample_audio.wav", "wb").write(r.content)
y, sr = librosa.load("sample_audio.wav", sr=16000, mono=True)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
print("MFCC shape:", mfcc.shape)

# %%
# Alternativa: usar un modelo de embeddings de audio (si se desea)
# Ejemplo con sentence-transformers para audio no disponible en todos los hubs;
# se documenta en analysis.md cómo usar modelos de audio específicos.

# %% [markdown]
# ## 5. Hugging Face Space: preparar la app (ver hf_space/app.py)
# Se incluye un ejemplo de Gradio que combina:
# - Un chatbot usando un modelo LLM (local o remoto) para respuestas simples.
# - Demo de clasificación de imagen.

# %% [markdown]
# ## 6. Conclusiones rápidas y próximos pasos
# - Para producción, usar modelos optimizados o quantizados (bitsandbytes, optimum).
# - Evaluar latencia y costo en HF Inference API o endpoints propios.
# - Realizar tests A/B entre modelos y métricas objetivas (accuracy, F1, latency, cost).
# - Explorar fine-tuning ligero (LoRA, PEFT) para adaptar modelos a dominios específicos