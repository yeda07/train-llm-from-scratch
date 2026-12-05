---
language:
- es
license: cc-by-sa-4.0
library_name: pytorch
pipeline_tag: text-generation
tags:
- marketing
- spanish
- from-scratch
- sentencepiece
- rag
---

# Marketing LLM 13M en espanol

Modelo Transformer decoder educativo, entrenado desde cero y especializado en
marketing digital. Tiene **12,989,760 parametros**, vocabulario SentencePiece BPE de
16,000 tokens y contexto maximo de 1,024 tokens.

Este repositorio de Hugging Face contiene el checkpoint de inferencia SFT, el
tokenizador y su configuracion. La arquitectura, el entrenamiento, la evaluacion y la
interfaz RAG estan en el [repositorio de codigo](https://github.com/yeda07/train-llm-from-scratch).

## Estado del modelo

- Arquitectura: RoPE, RMSNorm, GQA/SDPA y SwiGLU.
- Capas: 8 bloques, dimension 320, 5 cabezas de consulta y 1 cabeza KV.
- Etapa publicada: SFT de marketing, paso 123.
- Perdida de validacion SFT guardada: 3.1828.
- Formato: checkpoint personalizado de PyTorch, no es un paquete Transformers.
- Uso recomendado: con el recuperador RAG incluido en el proyecto para respuestas
  fundamentadas y citas de fuentes.

## Uso local

Desde la raiz del repositorio de codigo:

```powershell
pip install -e .
hf download yeider07/train-llm-from-scratch --local-dir artifacts/hf_model
python huggingface/run_local.py --model-dir artifacts/hf_model --prompt "Que es el ROAS?"
```

Para iniciar la interfaz completa con recuperacion de evidencia:

```powershell
pip install -e ".[ui]"
python scripts/build_marketing_knowledge.py
streamlit run ui/chat_13m.py --server.port 8502
```

## Alcance y limitaciones

Este es un modelo pequeno de investigacion y aprendizaje. Puede producir texto
incorrecto, repetitivo o inventado, especialmente si se usa sin RAG. No debe emplearse
como unica fuente para decisiones financieras, legales, medicas ni para publicar
campanas sin revision humana. La restriccion tematica de marketing se aplica en la
interfaz, no es una garantia matematica del checkpoint.

## Datos y licencia

El entrenamiento usa contenido en espanol y documentos de marketing obtenidos de
Wikipedia. El tokenizador registra las fuentes exactas y el proyecto conserva los
manifiestos de preparacion. El checkpoint se distribuye bajo CC BY-SA 4.0 por la
procedencia del corpus; el codigo fuente conserva su licencia MIT original.

## Reproducibilidad

La configuracion completa esta en `configs/13m/`. El manifiesto
`sft_inference.json` incluye las dimensiones, el paso, las metricas y el numero exacto
de parametros. Los corpus y checkpoints con estado del optimizador no se publican en
GitHub.
