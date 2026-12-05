"""Interfaz de conversación para el checkpoint local del LLM 13M."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.post_training.chat_template import get_tokenizer  # noqa: E402
from src.retrieval.marketing import (  # noqa: E402
    MarketingKnowledgeBase,
    build_grounded_prompt,
    extractive_answer,
    has_excessive_repetition,
    is_marketing_query,
    lexical_support,
)


BASE_CHECKPOINT = ROOT / "artifacts/checkpoints/13m/base.pt"
SFT_CHECKPOINT = ROOT / "artifacts/checkpoints/13m/sft.pt"
SFT_INFERENCE_CHECKPOINT = ROOT / "artifacts/checkpoints/13m/sft_inference.pt"
SFT_INFERENCE_MANIFEST = ROOT / "artifacts/checkpoints/13m/sft_inference.json"
KNOWLEDGE_PATH = ROOT / "data/knowledge/marketing_chunks.jsonl"
LOG_DIR = ROOT / "artifacts/logs/13m"

st.set_page_config(
    page_title="LLM 13M | Conversación local",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,600&display=swap');
:root {
  --paper: #f7f8f4;
  --surface: #ffffff;
  --sidebar: #e9efeb;
  --ink: #14231e;
  --muted: #53665e;
  --line: #ced9d2;
  --green: #0d664d;
  --green-dark: #084c3a;
  --mint: #dcefe6;
  --coral: #bd543f;
}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
  font-family: "Manrope", sans-serif;
  color: var(--ink);
}
[data-testid="stAppViewContainer"] { background: var(--paper); }
[data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent; }
[data-testid="stSidebarNav"], .stAppDeployButton, [data-testid="stAppDeployButton"],
#MainMenu, [data-testid="stMainMenu"] {
  display: none !important;
}
[data-testid="stSidebar"] {
  background: var(--sidebar);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
.block-container {
  max-width: 850px;
  padding-top: 1.6rem;
  padding-bottom: 8rem;
}
h1, h2, h3 { letter-spacing: 0; }
.brand {
  font-family: "Newsreader", Georgia, serif;
  font-size: 1.6rem;
  font-weight: 600;
  line-height: 1.1;
  color: var(--ink);
  margin-bottom: 0.2rem;
}
.brand-note { color: var(--muted); font-size: 0.77rem; line-height: 1.45; }
.chat-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 1rem;
  margin-bottom: 1.1rem;
  border-bottom: 1px solid var(--line);
}
.chat-title {
  font-family: "Newsreader", Georgia, serif;
  font-size: 1.85rem;
  line-height: 1.15;
  margin: 0;
  color: var(--ink);
}
.chat-subtitle { margin: 0.3rem 0 0; color: var(--muted); font-size: 0.86rem; }
.model-stamp {
  border: 1px solid var(--green);
  color: var(--green-dark);
  padding: 0.42rem 0.62rem;
  border-radius: 6px;
  font-size: 0.72rem;
  font-weight: 700;
  line-height: 1.25;
  text-align: right;
  white-space: nowrap;
}
.welcome { padding: 10vh 0 2rem; text-align: center; }
.welcome h2 {
  font-family: "Newsreader", Georgia, serif;
  font-size: clamp(2.1rem, 6vw, 3.5rem);
  margin: 0 0 0.7rem;
  color: var(--ink);
}
.welcome p {
  color: var(--muted);
  max-width: 580px;
  margin: 0 auto 1.4rem;
  line-height: 1.65;
}
.fact-list { margin: 1.25rem 0 1.5rem; border-top: 1px solid var(--line); }
.fact-row {
  display: flex;
  justify-content: space-between;
  gap: 0.8rem;
  padding: 0.62rem 0;
  border-bottom: 1px solid var(--line);
  font-size: 0.78rem;
}
.fact-row span { color: var(--muted); }
.fact-row strong { color: var(--ink); font-variant-numeric: tabular-nums; }
.base-note {
  color: var(--coral);
  font-size: 0.76rem;
  line-height: 1.5;
  margin-top: 1rem;
}
[data-testid="stChatMessage"] {
  background: transparent;
  border: 0;
  padding: 0.7rem 0;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
  line-height: 1.7;
  font-size: 0.96rem;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
  background: var(--mint);
  border-radius: 8px;
  padding: 0.68rem 0.85rem;
}
[data-testid="stChatInput"] {
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface);
  box-shadow: 0 8px 24px rgba(20, 35, 30, 0.09);
}
.stButton > button {
  border-radius: 6px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink);
  min-height: 2.55rem;
  font-weight: 600;
}
.stButton > button:hover { border-color: var(--green); color: var(--green-dark); }
.stButton > button:focus-visible,
button:focus-visible, input:focus-visible, textarea:focus-visible {
  outline: 3px solid rgba(13, 102, 77, 0.28) !important;
  outline-offset: 2px;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: var(--green);
  color: white;
  border-color: var(--green);
}
[data-testid="stProgress"] > div > div { background-color: var(--green); }
[data-testid="stHorizontalBlock"] .stButton > button {
  min-height: 3.25rem;
  white-space: normal;
  line-height: 1.3;
}
::selection { background: var(--mint); color: var(--ink); }
* { scrollbar-color: #a9b8af transparent; scrollbar-width: thin; }
@media (max-width: 700px) {
  .block-container { padding: 1rem 1rem 7rem; }
  .chat-head { align-items: flex-start; }
  .model-stamp { white-space: normal; max-width: 145px; }
  .welcome { padding-top: 5vh; }
}
</style>
""",
    unsafe_allow_html=True,
)


def latest_validation() -> tuple[int, float] | None:
    latest: tuple[int, float] | None = None
    for path in LOG_DIR.glob("pretrain_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "eval_dev" in row and (latest is None or int(row["step"]) > latest[0]):
                latest = int(row["step"]), float(row["eval_dev"])
    return latest


def latest_training_progress() -> tuple[int, float | None]:
    latest_step = 0
    latest_loss: float | None = None
    for path in LOG_DIR.glob("pretrain_*.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            step_value = int(row.get("step", 0))
            if step_value >= latest_step:
                latest_step = step_value
                if "train_loss" in row:
                    latest_loss = float(row["train_loss"])
    return latest_step, latest_loss


@st.cache_data(max_entries=3, show_spinner="Leyendo el checkpoint local...")
def load_checkpoint_metadata(
    path: str,
    modified: float,
    manifest_path: str = "",
    manifest_modified: float = 0.0,
) -> dict:
    del modified
    del manifest_modified
    if manifest_path:
        return json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict") or {}
    storages: set[tuple[int, int]] = set()
    parameter_count = 0
    for tensor in state.values():
        if not isinstance(tensor, torch.Tensor):
            continue
        storage_key = (tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
        if storage_key not in storages:
            storages.add(storage_key)
            parameter_count += tensor.numel()
    return {
        "cfg": dict(checkpoint.get("cfg") or {}),
        "metrics": dict(checkpoint.get("metrics") or {}),
        "stage": str(checkpoint.get("stage") or "pretrain"),
        "step": int(checkpoint.get("step") or 0),
        "parameter_count": parameter_count,
    }


@st.cache_resource(max_entries=1, show_spinner="Cargando el modelo generativo...")
def load_generation_model(path: str, modified: float):
    del modified
    import torch

    from src.post_training.inference import load_model_from_checkpoint

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return load_model_from_checkpoint(checkpoint, "cpu")


@st.cache_resource(max_entries=1, show_spinner="Preparando las fuentes de marketing...")
def load_knowledge(path: str, modified: float) -> MarketingKnowledgeBase:
    del modified
    return MarketingKnowledgeBase.from_jsonl(path)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Fuentes consultadas ({len(sources)})"):
        for source in sources:
            title = source["title"]
            url = source.get("url")
            label = f"[{title}]({url})" if url else title
            st.markdown(f"- {label}")


@st.fragment(run_every="15s")
def render_training_status(
    checkpoint_path: str,
    stage: str,
    checkpoint_step: int,
    checkpoint_mtime: float,
    parameter_count: int,
    checkpoint_loss: float,
) -> None:
    path = Path(checkpoint_path)
    current_mtime = path.stat().st_mtime if path.exists() else checkpoint_mtime
    if current_mtime != checkpoint_mtime:
        st.session_state["checkpoint_mtime"] = current_mtime
        st.rerun(scope="app")

    is_base = stage == "pretrain"
    live_step, live_loss = latest_training_progress() if is_base else (checkpoint_step, None)
    active_step = max(checkpoint_step, live_step)
    active_loss = live_loss if live_loss is not None else checkpoint_loss

    st.markdown(
        f"""
        <div class="fact-list">
          <div class="fact-row"><span>Parámetros</span><strong>{parameter_count:,}</strong></div>
          <div class="fact-row"><span>Checkpoint</span><strong>{checkpoint_step:,}</strong></div>
          <div class="fact-row"><span>Etapa</span><strong>{stage.upper()}</strong></div>
          <div class="fact-row"><span>Pérdida</span><strong>{active_loss:.4f}</strong></div>
          <div class="fact-row"><span>Dispositivo</span><strong>CPU local</strong></div>
          <div class="fact-row"><span>Ámbito</span><strong>Marketing</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if is_base:
        st.caption(f"Progreso del preentrenamiento · {active_step / target_step:.1%}")
        st.progress(min(active_step / target_step, 1.0))
    else:
        st.caption("Checkpoint ajustado para instrucciones de marketing")
    if is_base and live_step > checkpoint_step:
        st.caption(
            f"Entrenando en el paso {live_step:,}. El modelo se recarga automáticamente "
            f"cuando se guarda el siguiente checkpoint."
        )


checkpoint_path = (
    SFT_INFERENCE_CHECKPOINT
    if SFT_INFERENCE_CHECKPOINT.exists()
    else SFT_CHECKPOINT
    if SFT_CHECKPOINT.exists()
    else BASE_CHECKPOINT
)

if not checkpoint_path.exists():
    st.error("No se encontró el checkpoint del modelo. Entrena o restaura base.pt y vuelve a cargar la página.")
    st.stop()
if not KNOWLEDGE_PATH.exists():
    st.error("No se encontró la base de conocimiento. Ejecuta scripts/build_marketing_knowledge.py.")
    st.stop()

manifest_path = (
    SFT_INFERENCE_MANIFEST
    if checkpoint_path == SFT_INFERENCE_CHECKPOINT and SFT_INFERENCE_MANIFEST.exists()
    else None
)
checkpoint = load_checkpoint_metadata(
    str(checkpoint_path),
    checkpoint_path.stat().st_mtime,
    str(manifest_path) if manifest_path else "",
    manifest_path.stat().st_mtime if manifest_path else 0.0,
)
knowledge = load_knowledge(str(KNOWLEDGE_PATH), KNOWLEDGE_PATH.stat().st_mtime)
cfg = checkpoint["cfg"]
step = int(checkpoint["step"])
stage = str(checkpoint["stage"])
target_step = int(cfg.get("train_steps", step or 1))
parameter_count = int(checkpoint["parameter_count"])
validation = latest_validation()

with st.sidebar:
    st.markdown('<div class="brand">LLM 13M</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-note">Modelo local en español, construido y entrenado desde cero.</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    if st.button("Nueva conversación", type="primary", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    render_training_status(
        str(checkpoint_path),
        stage,
        step,
        checkpoint_path.stat().st_mtime,
        parameter_count,
        float(checkpoint["metrics"].get("dev_loss", checkpoint["metrics"].get("train_loss", 0.0))),
    )

    with st.expander("Ajustes de generación"):
        answer_mode = st.radio(
            "Modo de respuesta",
            ("Confiable", "Generativo"),
            horizontal=True,
            help="Confiable responde solo con extractos de las fuentes. Generativo usa el LLM y verifica su respaldo.",
        )
        deterministic = st.toggle("Respuesta determinista", value=True)
        temperature = st.slider("Creatividad", 0.1, 1.2, 0.55, 0.05, disabled=deterministic)
        top_p = st.slider("Diversidad", 0.2, 1.0, 0.90, 0.05, disabled=deterministic)
        max_new_tokens = st.slider("Longitud máxima", 16, 64, 24, 8, disabled=answer_mode == "Confiable")

    st.markdown(
        '<p class="base-note">Las respuestas confiables provienen de la biblioteca local y muestran sus fuentes. El modo generativo se descarta cuando no queda respaldado por ellas.</p>',
        unsafe_allow_html=True,
    )

previous_answer_mode = st.session_state.get("_answer_mode")
if answer_mode == "Confiable" and previous_answer_mode == "Generativo":
    load_generation_model.clear()
st.session_state["_answer_mode"] = answer_mode
model = (
    load_generation_model(str(checkpoint_path), checkpoint_path.stat().st_mtime)
    if answer_mode == "Generativo"
    else None
)

if stage == "sft" and "dev_loss" in checkpoint["metrics"]:
    validation_label = f"SFT validación {float(checkpoint['metrics']['dev_loss']):.4f}"
else:
    validation_label = f"validación {validation[1]:.4f}" if validation else "validación pendiente"
stage_label = "SFT MARKETING" if stage == "sft" else "BASE + RAG"
st.markdown(
    f"""
    <div class="chat-head">
      <div>
        <h1 class="chat-title">Conversación local</h1>
        <p class="chat-subtitle">Asistente experimental de marketing · {validation_label}</p>
      </div>
      <div class="model-stamp">{stage_label}<br>PASO {step:,}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("messages", [])

suggested_prompt: str | None = None
if not st.session_state["messages"]:
    st.markdown(
        """
        <div class="welcome">
          <h2>Pregunta sobre marketing</h2>
          <p>Consulta sobre campañas, contenido, ventas, SEO o redes sociales. Las preguntas de otros temas se rechazan automáticamente.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cols = st.columns(3)
    suggestions = [
        "¿Cómo puedo mejorar una campaña de marketing digital?",
        "¿Qué contenido funciona mejor en redes sociales?",
        "¿Cómo aumentar las ventas de una tienda online?",
    ]
    for column, suggestion in zip(cols, suggestions):
        if column.button(suggestion, use_container_width=True):
            suggested_prompt = suggestion

for message in st.session_state["messages"]:
    avatar = ":material/person:" if message["role"] == "user" else ":material/memory:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("meta"):
            st.caption(message["meta"])
        render_sources(message.get("sources") or [])

typed_prompt = st.chat_input("Haz una pregunta sobre marketing digital")
prompt = suggested_prompt or typed_prompt

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    started = time.perf_counter()
    sources: list[dict] = []
    response_meta = ""
    try:
        with st.chat_message("assistant", avatar=":material/memory:"):
            if not is_marketing_query(prompt):
                reply = (
                    "Solo puedo responder preguntas relacionadas con marketing, publicidad, "
                    "ventas, contenido, SEO, comercio electrónico o redes sociales."
                )
                elapsed = time.perf_counter() - started
                token_count = 0
                response_meta = "Consulta rechazada por el filtro temático"
                st.warning(reply)
                st.caption(response_meta)
            else:
                results = knowledge.search(prompt, top_k=3)
                seen_sources: set[tuple[str, str]] = set()
                for result in results:
                    source_key = (result.chunk.title, result.chunk.source_url)
                    if source_key in seen_sources:
                        continue
                    seen_sources.add(source_key)
                    sources.append(
                        {
                            "title": result.chunk.title,
                            "url": result.chunk.source_url,
                            "score": result.score,
                        }
                    )
                if not results:
                    reply = "No tengo información suficiente en mis fuentes para responder con confianza."
                    elapsed = time.perf_counter() - started
                    token_count = 0
                    response_meta = "Sin evidencia documental suficiente"
                    st.warning(reply)
                    st.caption(response_meta)
                elif answer_mode == "Confiable":
                    reply = extractive_answer(prompt, results)
                    elapsed = time.perf_counter() - started
                    token_count = len(get_tokenizer().encode_ordinary(reply))
                    response_meta = f"Respuesta respaldada · {elapsed:.2f} s · biblioteca local"
                    st.markdown(reply)
                    st.caption(response_meta)
                    render_sources(sources)
                else:
                    with st.spinner("Contrastando la respuesta con las fuentes..."):
                        if deterministic:
                            import torch

                            torch.manual_seed(int(cfg.get("seed", 1337)))
                        from src.post_training.inference import generate_reply

                        grounded_prompt = build_grounded_prompt(prompt, results, max_chars=2400)
                        reply = generate_reply(
                            model,
                            grounded_prompt,
                            device="cpu",
                            system=(
                                "Eres un asistente de marketing. Usa solo la evidencia proporcionada "
                                "y reconoce cuando no sea suficiente."
                                if stage == "sft"
                                else None
                            ),
                            raw=stage != "sft",
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_p=None if deterministic else top_p,
                            top_k=20,
                            greedy=deterministic,
                        )
                        reply = reply.strip()
                        support = lexical_support(reply, results)
                        if not reply or support < 0.58 or has_excessive_repetition(reply):
                            reply = extractive_answer(prompt, results)
                            grounding_note = "Generación sustituida por evidencia · respaldo insuficiente"
                        else:
                            grounding_note = f"Generación verificada · respaldo léxico {support:.0%}"
                        elapsed = time.perf_counter() - started
                        token_count = len(get_tokenizer().encode_ordinary(reply))
                        response_meta = f"{grounding_note} · {elapsed:.1f} s · CPU local"
                        st.markdown(reply)
                        st.caption(response_meta)
                        render_sources(sources)
    except Exception as exc:  # noqa: BLE001
        reply = "No fue posible generar la respuesta. Revisa el checkpoint e inténtalo de nuevo."
        st.error(reply)
        st.caption(str(exc))
        elapsed = 0.0
        token_count = 0
        response_meta = "Error de generación"

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": reply,
            "meta": response_meta,
            "sources": sources,
        }
    )
    st.rerun()
