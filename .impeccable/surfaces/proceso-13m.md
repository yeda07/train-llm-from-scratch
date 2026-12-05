# Expediente 13M

## Mode

Read

## Purpose

Explicar, para una presentación y para consulta posterior, cómo se construyó el LLM de 13M: corpus, tokenizador, arquitectura, preentrenamiento, estado real y formas de uso. La página debe sentirse como el expediente técnico del proyecto, no como una landing genérica.

## Audience and job

- Estudiante o expositor que necesita contar el proceso completo sin perderse en comandos.
- Evaluador que quiere verificar decisiones, datos y artefactos reales.
- Desarrollador que quiere repetir el pipeline o entender dónde está el checkpoint.

El lector debe salir sabiendo qué se hizo, con qué, por qué, cuánto falta y cómo se usa.

## Direction

Extensión de la biblioteca técnica contemporánea ya definida en DESIGN.md: papel frío, tinta verde profunda, serif editorial para la voz, sans humanista para la lectura, cifras tabulares y líneas finas. La página hereda el mundo; no inventa una identidad nueva. La composición propia es un expediente con margen de capítulo, columna de lectura calmada y láminas de datos.

## Constraints

- HTML autónomo, sin servidor, con fuentes locales y sin APIs externas.
- Todo dato debe salir de los artefactos del repositorio.
- No afirmar que el modelo sigue instrucciones ni que está especializado en marketing.
- El corte de estado debe indicar fecha y paso.
- Debe funcionar en escritorio y móvil, con foco visible y movimiento reducido.

## Direction contract

THESIS: El proceso se lee como un expediente técnico anotado, no como una sucesión de tarjetas; la evidencia (tokens, curvas, dimensiones) ocupa el primer plano y la narrativa la ordena.

OWN-WORLD: Papel frío y tinta verde profunda; Newsreader para títulos y citas, Manrope para lectura, mono solo para datos y comandos. Reglas de 1 px, cifras tabulares, sellos de estado y una lámina oscura para la arquitectura. Coral únicamente para la lectura honesta y el estado en curso.

STORY: El lector entiende que hay un corpus verificable, un vocabulario fijo, un Transformer pequeño con decisiones modernas, un bucle de entrenamiento reanudable y un checkpoint que todavía está a mitad de camino. También entiende cómo usarlo y qué no esperar de él.

FIRST VIEWPORT: A la izquierda, título editorial a gran escala, entrada breve y ruta Corpus → Tokenizador → Transformer → Checkpoint → Texto. A la derecha, ficha catalográfica del espécimen con parámetros, contexto, corpus, paso y pérdida, más una barra de avance. Debajo, una cinta de tokens reales de una frase de marketing. La acción principal es recorrer el expediente, no un botón comercial.

FORM: Companion surface inside the established world; document shell with chapter margin and reading column. Seed reference: seed:f5614e1e5fa27c2e.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.

## Finish review

Verdict: ship-ready. The page holds together as a technical dossier rather than a landing page: the specimen sheet, real token tape, loss curve and dark architecture plate carry the evidence; the chapter margin keeps the narrative ordered.

Verified at 390px and 1440px with CDP device metrics: `docScroll` equals the viewport at both widths, no element overflows, tables stack on mobile, code wraps, and the architecture diagram scrolls inside its own shell. Fonts load locally. Token clicks, the mobile menu, FAQ disclosure and hash scrollspy work.

Detector notes accepted as intentional: the italic Newsreader hero is the established editorial register from DESIGN.md, not a generic startup hero; the `chapter`, `tape-wrap` and `faq` rules flagged as cramped despite their visible insets (the chapter alone has a 3.4–6.5rem top inset) are section separators, not text containers. `DESIGN.md` now documents the plate, chart and print tonal extensions used by this surface.
