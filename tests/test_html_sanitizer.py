from app.services.html_sanitizer import sanitize_html


def test_a_diagram_keeps_its_language_class():
    html = '<pre><code class="language-mermaid">graph TD</code></pre>'
    assert sanitize_html(html) == html


def test_the_diagram_language_is_normalised():
    assert sanitize_html('<pre><code class=" Language-MERMAID ">g</code></pre>') == (
        '<pre><code class="language-mermaid">g</code></pre>')


def test_other_classes_and_attributes_are_dropped():
    assert sanitize_html('<pre><code class="language-python" onclick="x()">x</code></pre>') == (
        "<pre><code>x</code></pre>")
    assert sanitize_html('<p class="language-mermaid">t</p>') == "<p>t</p>"
    assert sanitize_html('<code class="mermaid-ish">c</code>') == "<code>c</code>"


def test_a_br_in_a_diagram_is_kept_as_escaped_source():
    html = '<pre><code class="language-mermaid">B[p<br/>q] --> C[r<br>s]</code></pre>'
    assert sanitize_html(html) == (
        '<pre><code class="language-mermaid">B[p&lt;br/&gt;q] --&gt; C[r&lt;br/&gt;s]</code></pre>')


def test_a_nested_code_does_not_end_the_diagram():
    html = '<pre><code class="language-mermaid">a<code>b</code>c<br>d</code></pre>'
    assert sanitize_html(html) == '<pre><code class="language-mermaid">a<code>b</code>c&lt;br/&gt;d</code></pre>'


def test_a_br_outside_a_diagram_is_dropped():
    assert sanitize_html("<pre><code>a<br/>b</code></pre><p>c<br>d</p>") == "<pre><code>ab</code></pre><p>cd</p>"


def test_inline_code_drops_the_diagram_class():
    assert sanitize_html('<p>x <code class="language-mermaid">a</code></p>') == "<p>x <code>a</code></p>"


def test_a_diagram_class_among_other_tokens_is_kept_alone():
    assert sanitize_html('<pre><code class="hljs language-mermaid">g</code></pre>') == (
        '<pre><code class="language-mermaid">g</code></pre>')
