import json

from src.retrieval.marketing import (
    MarketingKnowledgeBase,
    build_grounded_prompt,
    build_knowledge_file,
    extractive_answer,
    has_excessive_repetition,
    is_marketing_query,
    lexical_support,
)


def test_marketing_retrieval_and_grounding(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps(
            {
                "id": "seo",
                "title": "Optimización para buscadores",
                "text": (
                    "El SEO mejora la visibilidad orgánica de un sitio en los buscadores. "
                    "La investigación de palabras clave conecta el contenido con la intención "
                    "de búsqueda. La optimización técnica facilita el rastreo y la indexación. "
                    "Las métricas deben revisarse de forma periódica para medir resultados."
                ),
                "source": "Manual",
                "source_url": "https://example.test/seo",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "chunks.jsonl"
    assert build_knowledge_file([source], output, max_words=80, overlap_words=10) == 1

    knowledge = MarketingKnowledgeBase.from_jsonl(output)
    results = knowledge.search("¿Cómo mejorar la visibilidad con SEO?", min_score=0.1)
    assert results
    assert results[0].chunk.title == "Optimización para buscadores"

    prompt = build_grounded_prompt("¿Qué mejora el SEO?", results)
    assert "No inventes" in prompt
    assert "Optimización para buscadores" in prompt

    answer = extractive_answer("¿Qué mejora el SEO?", results)
    assert "visibilidad" in answer
    assert lexical_support(answer, results) > 0.9
    assert is_marketing_query("¿Cómo mejorar mi SEO?")
    assert not is_marketing_query("¿Cuál es la capital de Francia?")
    assert has_excessive_repetition("producto servicio producto servicio producto servicio producto servicio producto servicio producto servicio")
    assert not has_excessive_repetition("El SEO mejora la visibilidad orgánica mediante contenido útil y una estructura técnica rastreable.")


def test_unknown_query_returns_no_evidence(tmp_path):
    path = tmp_path / "chunks.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "email:0",
                "title": "Email marketing",
                "text": "El correo permite comunicarse con una audiencia que dio su consentimiento.",
                "source": "Manual",
                "source_url": "",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    knowledge = MarketingKnowledgeBase.from_jsonl(path)
    assert knowledge.search("¿Cómo reparar el motor de una motocicleta?") == []
