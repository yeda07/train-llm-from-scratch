---
name: LLM 13M
description: Interfaz local precisa y honesta para operar un modelo pequeño en español.
colors:
  paper-cool: "#f7f8f4"
  surface: "#ffffff"
  sidebar-sage: "#e9efeb"
  ink-deep: "#14231e"
  ink-secondary: "#2b3b34"
  ink-muted: "#53665e"
  line-soft: "#ced9d2"
  line-strong: "#a9b8af"
  action-green: "#0d664d"
  action-green-dark: "#084c3a"
  response-mint: "#dcefe6"
  warning-coral: "#bd543f"
  plate-deep: "#0f1f1a"
  plate-raised: "#162a23"
  plate-cream: "#f3f4ec"
  plate-mint: "#a8c0b4"
  plate-label: "#93b1a3"
  plate-border: "#355447"
  plate-ink: "#b9d0c4"
  plate-box: "#142a22"
  plate-accent: "#1b3a2e"
  plate-stroke: "#527466"
  plate-hairline: "#2b4439"
  chart-train: "#7da696"
  print-ink: "#000000"
  print-line: "#999999"
typography:
  display:
    fontFamily: "Newsreader, Georgia, serif"
    fontWeight: 600
    lineHeight: 1.15
    letterSpacing: 0
  body:
    fontFamily: "Manrope, sans-serif"
    fontWeight: 400
    lineHeight: 1.7
    letterSpacing: 0
  label:
    fontFamily: "Manrope, sans-serif"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: 0
  mono:
    fontFamily: "Cascadia Mono, SFMono-Regular, Consolas, monospace"
    fontWeight: 400
    lineHeight: 1.5
    letterSpacing: 0
rounded:
  control: 6px
  message: 8px
spacing:
  compact: 0.62rem
  control: 0.85rem
  section: 1.5rem
---

# Design System: LLM 13M

## Overview

**Creative North Star: "La biblioteca técnica contemporánea"**

La interfaz combina la calma y legibilidad de una sala de consulta con la precisión de una ficha catalográfica. El chat es el trabajo principal; los datos técnicos se mantienen visibles pero subordinados. La identidad evita simular capacidades que el modelo todavía no tiene.

**Key Characteristics:**
- Fondo claro de temperatura fría y contraste alto.
- Serif editorial únicamente para identidad y encabezados.
- Datos del checkpoint presentados con cifras tabulares y líneas finas.
- Verde profundo para acciones; coral solo para advertencias reales.

## Colors

La paleta usa verdes minerales sobre papel frío y reserva el coral para límites o alertas.

**The Truth-in-Color Rule.** El coral nunca decora: siempre comunica una limitación o riesgo.

## Typography

**Display Font:** Newsreader (con Georgia como respaldo)

**Body Font:** Manrope (con sans-serif como respaldo)

El contraste entre serif editorial y sans humanista separa identidad de operación. El cuerpo conserva una medida contenida y un interlineado amplio.

**Mono Font:** Cascadia Mono (con SFMono-Regular y Consolas como respaldo)

La monoespaciada se reserva para comandos, rutas, hashes y cifras que deben alinearse. No se usa como voz editorial.

## Layout

El producto usa una barra lateral persistente en escritorio y colapsable en móvil. La conversación central tiene un ancho máximo de 850px y el compositor permanece al final de la ventana. Por debajo de 700px, el espaciado lateral baja a 1rem y la barra lateral deja libre el contenido principal.

## Elevation & Depth

Las superficies son planas y se separan con cambios tonales y líneas de 1px. El único sombreado amplio pertenece al compositor, para distinguir el punto de acción sin convertir cada sección en una tarjeta.

## Shapes

Los controles usan esquinas de 6px y los mensajes, 8px. Las formas son compactas y funcionales; los estados pequeños pueden ser cápsulas únicamente cuando expresan estado.

## Components

### Buttons

- Acción principal verde profundo con texto blanco y radio de 6px.
- Acciones secundarias blancas con borde gris verdoso.
- Todo control interactivo utiliza un foco visible verde de 3px.

### Inputs / Fields

- Superficie blanca, borde de 1px y radio de 8px.
- El compositor usa una sombra ambiental suave y texto descriptivo completo.

### Navigation

- Barra lateral verde salvia con separación lineal.
- En móvil se colapsa y conserva un control nativo para volver a abrirla.

### Ficha de checkpoint

- Borde verde de 1px, dos líneas compactas y cifras tabulares.
- Comunica etapa y paso; nunca se usa como decoración repetida.

### Expediente 13M (superficie companion)

- Documento autónomo de una sola página para presentar el proceso de entrenamiento con evidencia: recetas, cifras, arquitectura, tokenizador, configuración y límites del checkpoint.
- Layout editorial de dos registros: margen de capítulo para navegación y cuerpo de lectura contenido. En móvil, el margen se convierte en cabecera y las tablas pasan a filas apiladas.
- El bloque de arquitectura usa `plate-deep` como plano técnico oscuro; el contraste es funcional, no decorativo. El coral sigue reservado para límites y advertencias.
- Captions, etiquetas y cifras usan la escala micro con monoespaciada o versalitas; nunca texto funcional por debajo de 11px.

## Do's and Don'ts

### Do:
- **Do** mantener el chat como superficie dominante.
- **Do** presentar métricas reales y limitaciones junto al modelo.
- **Do** usar el verde para acciones y progreso confirmado.
- **Do** reservar el plano oscuro para diagramas técnicos y usar filas apiladas antes que scroll horizontal en móvil.

### Don't:
- **Don't** afirmar especialización o seguimiento de instrucciones antes de SFT.
- **Don't** convertir métricas y controles en una cuadrícula de tarjetas.
- **Don't** usar coral, sombras o tipografía serif como decoración abundante.
