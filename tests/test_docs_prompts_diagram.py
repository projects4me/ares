import pytest

from app.services.docs_prompts import ASK_SYSTEM, PROACTIVE_SYSTEM, REWRITE_SYSTEM


@pytest.mark.parametrize("prompt", [ASK_SYSTEM, REWRITE_SYSTEM, PROACTIVE_SYSTEM])
def test_every_html_writing_prompt_gives_the_diagram_form(prompt):
    assert 'class="language-mermaid"' in prompt
    assert "&lt;" in prompt
    assert "except the diagram class above" in prompt
