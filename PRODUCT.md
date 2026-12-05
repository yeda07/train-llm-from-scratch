# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Inferido del encargo:** el usuario principal es el estudiante que entrena el modelo y necesita demostrarlo, probarlo y explicar su estado.
- **Inferido del contexto:** profesores o evaluadores pueden observar la interfaz durante una presentación, sin operar la configuración avanzada.

## Product Purpose

Permitir cargar y utilizar localmente el checkpoint del LLM en español de 13 millones de parámetros, conversar mediante una interfaz familiar y comprobar de forma visible que la tokenización, la arquitectura y la generación son reales.

## Positioning

La interfaz opera el modelo construido y entrenado en este mismo repositorio. No simula respuestas mediante una API externa y distingue con claridad el preentrenamiento base de las futuras fases de especialización e instrucciones.

## Operating Context

- Aplicación local ejecutada en Windows mediante Streamlit.
- Inferencia en CPU con el checkpoint `artifacts/checkpoints/13m/base.pt`.
- Uso principal durante pruebas y presentaciones, con mensajes cortos y parámetros de generación controlados.

## Capabilities and Constraints

- Modelo Transformer decoder de 12.989.760 parámetros, vocabulario SentencePiece de 16.000 tokens y contexto máximo de 1.024 tokens.
- El checkpoint actual es un modelo base parcialmente preentrenado; genera continuaciones, pero todavía no sigue instrucciones de forma confiable.
- El modo chat instruccional se habilitará cuando exista un checkpoint SFT.
- La interfaz restringe las consultas a temas de marketing mediante un filtro temático y añade contexto de marketing al prompt de inferencia.
- La aplicación debe evitar cargar el modelo repetidamente y debe funcionar sin GPU.
- **Decisión abierta:** identidad y nombre definitivo del producto después de la presentación.

## Evidence on Hand

- Checkpoint real en `artifacts/checkpoints/13m/base.pt`.
- Tokenizador en `artifacts/tokenizer/tokenizer.model`.
- Métricas reales en `artifacts/logs/13m/pretrain_*.jsonl`.
- Pipeline y arquitectura documentados en `docs/MODEL_13M.md`.
- No existen todavía evaluaciones que permitan afirmar especialización en marketing digital.

## Product Principles

1. Mostrar siempre el estado real del modelo y del checkpoint.
2. Mantener la conversación como tarea principal y los controles avanzados en segundo plano.
3. Explicar las limitaciones del modelo base sin impedir su demostración.
4. Favorecer respuestas rápidas y configuraciones seguras en CPU.

## Accessibility & Inclusion

La interfaz debe conservar contraste alto, foco visible, etiquetas textuales y adaptación a pantallas de portátil y móvil.
