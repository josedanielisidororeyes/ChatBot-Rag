import streamlit as st
import torch
import numpy as np
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from groq import Groq

logging.set_verbosity_error()

st.set_page_config(page_title="Chatbot IBERO Puebla - RAG + LoRA", page_icon="🎓")
st.title("🎓 Chatbot Becas IBERO Puebla (RAG + Fine-Tuning)")


hf_token = st.secrets.get("HugginFace") or st.secrets.get("HF_TOKEN")
groq_key = st.secrets.get("GROQ_API_KEY")

if hf_token:
    login(token=hf_token)

client = Groq(api_key=groq_key)


@st.cache_resource
def cargar_modelo_lora():
    modelo_base = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    adaptador_lora = "DanielIsildor/tinyllama-chatbot-IBEROPuebla-prospectos-lora"

    tokenizer = AutoTokenizer.from_pretrained(modelo_base)
    modelo = AutoModelForCausalLM.from_pretrained(
        modelo_base,
        torch_dtype=torch.float32,
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    modelo_lora = PeftModel.from_pretrained(modelo, adaptador_lora)
    return tokenizer, modelo_lora


@st.cache_resource
def cargar_rag():
    modelo_embeddings = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    documentos = [
        "Objeto y principios rectores: La política CO259 regula la asignación de apoyos educativos y becas de la IBERO Puebla bajo principios de equidad, talento, mérito, rendimiento académico y vulnerabilidad socioeconómica.",
        "Apoyo IBERO Puebla: Es un apoyo educativo otorgado considerando la situación socioeconómica del núcleo familiar del solicitante y principios de excelencia académica, autorizado por el Comité del Programa.",
        "Becas IBERO (Ley General de Educación): Consisten en la exención total o parcial del pago de cuotas de inscripción o colegiaturas. Su asignación o renovación no puede condicionarse a créditos, gravámenes ni servicios adicionales.",
        "Beneficio Familia IBERO: Es un apoyo educativo del 20% al 30% dirigido a aspirantes y estudiantes que tengan hermanos, hermanas, padres, madres o tutores legales que sean estudiantes inscritos o egresados de la IBERO Puebla.",
        "Beneficio por Egresada(o) IBERO/SUJ: Es un apoyo educativo del 10% al 20% dirigido a personas egresadas o a sus hijas e hijos, provenientes de la IBERO Puebla o de cualquier plantel del Sistema Universitario Jesuita (SUJ).",
        "Conserva tu apoyo IBERO Puebla: Apoyo educativo dirigido a personas egresadas de algún programa superior de la institución que ya contaban con apoyo al graduarse, aplicable para continuar estudios sin exceder el 50% del costo total.",
        "Certificados de Estudio (Pago Anticipado): Cubren la totalidad de colegiaturas e inscripciones en preparatoria o créditos en licenciatura al momento de hacerse efectivos, conforme a las condiciones fijadas al momento de su adquisición.",
        "Presupuesto y sostenibilidad: Para salvaguardar la estabilidad financiera de la universidad, el Comité del Programa Impulso y Becas determina la asignación de apoyos conforme al presupuesto fijado para cada periodo académico."
    ]
    embeddings_documentos = modelo_embeddings.encode(documentos, normalize_embeddings=True)
    return modelo_embeddings, documentos, embeddings_documentos

with st.spinner("Cargando base de conocimiento RAG..."):
    modelo_embeddings, documentos, embeddings_documentos = cargar_rag()

def buscar_fragmento(pregunta):
    embedding_pregunta = modelo_embeddings.encode([pregunta], normalize_embeddings=True)
    similitudes = np.dot(embeddings_documentos, embedding_pregunta.T).flatten()
    indice_mas_similar = np.argmax(similitudes)
    return documentos[indice_mas_similar]

def generar_respuesta_lora(tokenizer, modelo_a_usar, pregunta, max_new_tokens=60):
    mensajes = [{"role": "user", "content": pregunta}]
    prompt_formateado = tokenizer.apply_chat_template(
        mensajes, tokenize=False, add_generation_prompt=True
    )
    entrada = tokenizer(prompt_formateado, return_tensors="pt").to(modelo_a_usar.device)
    salida = modelo_a_usar.generate(
        **entrada,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=3,
    )
    tokens_nuevos = salida[0][entrada["input_ids"].shape[1]:]
    return tokenizer.decode(tokens_nuevos, skip_special_tokens=True).strip()

def asistente(pregunta):
    fragmento = buscar_fragmento(pregunta)
    prompt = f"""Responde la pregunta del prospecto usando SOLO el siguiente lineamiento de becas. Si el lineamiento no cubre la pregunta, dilo claramente.

Política: {fragmento}

Pregunta: {pregunta}

Respuesta muy breve y corta."""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content, fragmento


modo = st.sidebar.radio(
    "Selecciona el motor de respuesta:",
    ["RAG + Groq (Rápido / Recomendado)", "Modelo Local TinyLlama + LoRA (Lento en CPU)"]
)

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for msg in st.session_state.mensajes:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if pregunta := st.chat_input("¿En qué te puedo ayudar sobre las becas de IBERO Puebla?"):
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        if modo == "RAG + Groq (Rápido / Recomendado)":
            with st.spinner("Consultando lineamientos con RAG + Groq..."):
                respuesta, fragmento = asistente(pregunta)
                st.markdown(respuesta)
                with st.expander("Ver fragmento recuperado por RAG"):
                    st.write(fragmento)
        else:
            with st.spinner("Cargando TinyLlama + LoRA y generando respuesta en CPU..."):
                tokenizer, modelo_lora = cargar_modelo_lora()
                respuesta = generar_respuesta_lora(tokenizer, modelo_lora, pregunta)
                st.markdown(respuesta)

    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})
