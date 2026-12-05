# Presentación rápida: LLM en español de 13M

## Demostración

Desde la raíz del proyecto, con el entorno virtual activado:

```powershell
python scripts/demo_13m.py
```

También puedes cambiar el texto inicial:

```powershell
python scripts/demo_13m.py --prompt "El comercio electrónico permite"
```

## Guion breve

1. **Objetivo:** construir desde cero un modelo de lenguaje pequeño en español y,
   después del preentrenamiento, especializarlo en marketing digital.
2. **Datos:** se prepararon aproximadamente 260 millones de tokens en español, con
   separación entre entrenamiento y validación.
3. **Tokenización:** SentencePiece propio de 16.000 tokens, entrenado con el mismo
   dominio lingüístico del modelo.
4. **Arquitectura:** Transformer decoder moderno de 12.989.760 parámetros, 8 bloques,
   dimensión 320, 5 cabezas de atención y contexto de 1.024 tokens.
5. **Estado actual:** checkpoint en el paso 6.750 de 15.083 (44,8 %), con pérdida de
   entrenamiento 3,2395 y pérdida de validación 3,1307.
6. **Demostración:** el script carga el checkpoint, enseña la tokenización y produce
   una continuación de texto usando únicamente CPU.
7. **Limitación honesta:** todavía es un modelo base parcialmente entrenado. Para que
   responda instrucciones y sea especialista en marketing faltan adaptación de dominio,
   SFT con conversaciones de marketing y evaluación final.

## Después de presentar

Para continuar desde el checkpoint sin perder el avance:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_cpu_automatic_background.ps1
```
