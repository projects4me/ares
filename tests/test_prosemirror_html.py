import json
from pathlib import Path

import pytest

from app.services.prosemirror_html import html_to_nodes, nodes_to_html, nodes_to_text

SCHEMA = json.loads((Path(__file__).parent / "fixtures" / "deltos_schema_names.json").read_text())


def t(text, *marks):
    node = {"type": "text", "text": text}
    if marks:
        node["marks"] = [{"type": m} if isinstance(m, str) else m for m in marks]
    return node


def p(*content):
    return {"type": "paragraph", "content": list(content)}


def link(href):
    return {"type": "link", "attrs": {"href": href}}


def heading(level, text):
    return {"type": "heading", "attrs": {"level": level}, "content": [t(text)]}


CASES = [
    ("<p>Hi</p>", [p(t("Hi"))]),
    ("<h1>A</h1>", [heading(1, "A")]),
    ("<h2>A</h2>", [heading(2, "A")]),
    ("<h3>A</h3>", [heading(3, "A")]),
    ("<blockquote><p>Q</p></blockquote>", [{"type": "blockquote", "content": [p(t("Q"))]}]),
    ("<pre><code>a\n b</code></pre>", [{"type": "codeBlock", "content": [t("a\n b")]}]),
    ("<p><strong>b</strong></p>", [p(t("b", "bold"))]),
    ("<p><em>i</em></p>", [p(t("i", "italic"))]),
    ("<p><u>u</u></p>", [p(t("u", "underline"))]),
    ("<p><s>s</s></p>", [p(t("s", "strike"))]),
    ("<p><code>c</code></p>", [p(t("c", "code"))]),
    ('<p><a href="https://x.io/a">l</a></p>', [p(t("l", link("https://x.io/a")))]),
    ("<ul><li><p>a</p></li><li><p>b</p></li></ul>", [{"type": "bulletList", "content": [
        {"type": "listItem", "content": [p(t("a"))]}, {"type": "listItem", "content": [p(t("b"))]}]}]),
    ("<ol><li><p>a</p></li></ol>", [{"type": "orderedList", "content": [{"type": "listItem", "content": [p(t("a"))]}]}]),
    ('<pre><code class="language-mermaid">graph TD\n  A --&gt; B</code></pre>',
     [{"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("graph TD\n  A --> B")]}]),
    ("<p>a <strong>b <em>c</em></strong></p>", [p(t("a "), t("b ", "bold"), t("c", "bold", "italic"))]),
]


@pytest.mark.parametrize("html,nodes", CASES)
def test_html_to_nodes(html, nodes):
    assert html_to_nodes(html) == nodes


@pytest.mark.parametrize("html,nodes", CASES[:-1])
def test_nodes_to_html(html, nodes):
    assert nodes_to_html(nodes) == html


def test_nodes_to_html_renders_each_text_run_with_its_own_tags():
    nodes = html_to_nodes("<p>a <strong>b <em>c</em></strong></p>")
    assert nodes_to_html(nodes) == "<p>a <strong>b </strong><strong><em>c</em></strong></p>"


def test_tight_list_items_get_a_paragraph():
    assert html_to_nodes("<ul><li>a</li></ul>") == [
        {"type": "bulletList", "content": [{"type": "listItem", "content": [p(t("a"))]}]}]


def test_nested_lists():
    nodes = html_to_nodes("<ul><li>a<ul><li>b</li></ul></li></ul>")
    inner = {"type": "bulletList", "content": [{"type": "listItem", "content": [p(t("b"))]}]}
    assert nodes == [{"type": "bulletList", "content": [{"type": "listItem", "content": [p(t("a")), inner]}]}]
    assert nodes_to_html(nodes) == "<ul><li><p>a</p><ul><li><p>b</p></li></ul></li></ul>"
    assert nodes_to_text(nodes) == "- a\n  - b"


def test_unsafe_link_keeps_text_without_mark():
    assert html_to_nodes('<p><a href="javascript:x()">l</a></p>') == [p(t("l"))]
    assert html_to_nodes("<p><a>l</a></p>") == [p(t("l"))]


def test_junk_tags_keep_text_and_scripts_are_dropped():
    assert html_to_nodes("<div><p>a <span class='x'>b</span></p><script>evil()</script></div>") == [p(t("a b"))]
    assert html_to_nodes("<table><tr><td>cell</td></tr></table>") == [p(t("cell"))]


def test_loose_text_becomes_a_paragraph_and_whitespace_collapses():
    assert html_to_nodes("hello\n   world") == [p(t("hello world"))]
    assert html_to_nodes("<p>a</p>\n  <p>b</p>") == [p(t("a")), p(t("b"))]


def test_empty_input_is_an_empty_list():
    assert html_to_nodes("") == []
    assert html_to_nodes("   ") == []


def test_entities_are_decoded_and_escaped_back():
    nodes = html_to_nodes("<p>a &lt; b &amp; c</p>")
    assert nodes == [p(t("a < b & c"))]
    assert nodes_to_html(nodes) == "<p>a &lt; b &amp; c</p>"


def test_mismatched_and_stray_end_tags():
    assert html_to_nodes("</p><p>a</strong></p>") == [p(t("a"))]
    assert html_to_nodes("<p><strong>a</p><p>b</p>") == [p(t("a", "bold")), p(t("b"))]


def test_never_emits_block_ids_suggestions_or_proposed_blocks():
    out = json.dumps(html_to_nodes('<p id="x" data-suggestion-id="1"><ins data-suggestion-id="1">a</ins></p>'))
    for banned in SCHEMA["neverEmitted"] + ["blockId"]:
        assert banned not in out


def _names(nodes, nodes_seen, marks_seen):
    for node in nodes:
        nodes_seen.add(node["type"])
        for mark in node.get("marks", []):
            marks_seen.add(mark["type"])
        _names(node.get("content", []), nodes_seen, marks_seen)


def test_every_name_is_in_the_deltos_fixture():
    seen_nodes, seen_marks = set(), set()
    for html, _ in CASES:
        _names(html_to_nodes(html), seen_nodes, seen_marks)
    assert seen_nodes == set(SCHEMA["nodes"])
    assert seen_marks == set(SCHEMA["marks"])


GROWING = ('<h2>Title</h2><p>Some <strong>bold &amp; <em>big</em></strong> and <a href="https://x.io/p?a=1&b=2">a link</a>'
           "</p><ul><li>one<ul><li>deep</li></ul></li><li>two</li></ul><blockquote><p>q</p></blockquote>"
           "<pre><code>x = 1</code></pre><pre><code class=\"language-mermaid\">graph TD\n  A --&gt; B</code></pre>")


def _valid(nodes):
    for node in nodes:
        assert node["type"] in SCHEMA["nodes"]
        kids = node.get("content")
        if node["type"] == "text":
            assert node["text"]
        elif node["type"] in ("bulletList", "orderedList"):
            assert kids and all(k["type"] == "listItem" for k in kids)
        elif node["type"] == "listItem":
            assert kids and kids[0]["type"] == "paragraph"
        elif node["type"] == "blockquote":
            assert kids
        elif node["type"] in ("paragraph", "heading", "codeBlock", "diagram"):
            if node["type"] == "diagram":
                assert node["attrs"] == {"language": "mermaid"}
            assert kids is None or all(k["type"] == "text" for k in kids)
        if kids:
            _valid(kids)


@pytest.mark.parametrize("end", range(len(GROWING) + 1))
def test_every_prefix_converts_to_valid_nodes(end):
    nodes = html_to_nodes(GROWING[:end], partial=True)
    _valid(nodes)
    nodes_to_html(nodes)
    nodes_to_text(nodes)


def test_cut_off_tag_and_entity_are_dropped():
    assert html_to_nodes("<p>Hi <stro", partial=True) == [p(t("Hi"))]
    assert html_to_nodes("<p>Hi</", partial=True) == [p(t("Hi"))]
    assert html_to_nodes("<p>a &am", partial=True) == [p(t("a"))]
    assert html_to_nodes("<p>a <strong>b", partial=True) == [p(t("a "), t("b", "bold"))]
    assert html_to_nodes("<ul><li>a", partial=True)[0]["type"] == "bulletList"


def test_a_lone_less_than_in_text_is_kept():
    assert html_to_nodes("<p>1 < 2 and more", partial=True) == [p(t("1 < 2 and more"))]


def test_nodes_to_html_flattens_unknown_nodes_and_marks():
    nodes = [{"type": "table", "content": [p(t("cell", "suggestionInsert"))]}, {"type": "horizontalRule"}]
    assert nodes_to_html(nodes) == "<p>cell</p>"


def test_nodes_to_html_nests_marks_in_a_fixed_order():
    node = p(t("x", "code", "bold", link("https://a.io")))
    assert nodes_to_html([node]) == '<p><a href="https://a.io"><strong><code>x</code></strong></a></p>'


def test_nodes_to_text():
    nodes = html_to_nodes("<h1>T</h1><p>a <strong>b</strong></p><ol><li>x</li><li>y</li></ol><pre>c\nd</pre>")
    assert nodes_to_text(nodes) == "T\na b\n1. x\n2. y\nc\nd"
    assert nodes_to_text([]) == ""


def test_a_code_block_of_another_language_stays_code():
    assert html_to_nodes('<pre><code class="language-python">x = 1</code></pre>') == [
        {"type": "codeBlock", "content": [t("x = 1")]}]


def test_a_diagram_language_is_read_ignoring_case_and_spaces():
    assert html_to_nodes('<pre><code class=" Language-Mermaid ">graph</code></pre>') == [
        {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("graph")]}]


def test_whitespace_between_pre_and_code_still_makes_a_diagram():
    assert html_to_nodes('<pre>\n  <code class="language-mermaid">graph TD</code></pre>') == [
        {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("graph TD")]}]


def test_text_before_the_code_keeps_a_code_block():
    assert html_to_nodes('<pre>x<code class="language-mermaid">graph</code></pre>') == [
        {"type": "codeBlock", "content": [t("xgraph")]}]


def test_a_diagram_class_among_other_tokens_makes_a_diagram():
    assert html_to_nodes('<pre><code class="hljs language-mermaid">graph</code></pre>') == [
        {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("graph")]}]


def test_escaped_and_unescaped_br_stay_in_the_diagram_source():
    html = '<pre><code class="language-mermaid">A[x&lt;br/&gt;y] --&gt; B[p<br/>q]</code></pre>'
    nodes = html_to_nodes(html)
    assert nodes == [{"type": "diagram", "attrs": {"language": "mermaid"},
                      "content": [t("A[x<br/>y] --> B[p<br/>q]")]}]
    assert html_to_nodes(nodes_to_html(nodes)) == nodes


def test_a_br_in_an_ordinary_code_block_is_still_dropped():
    assert html_to_nodes("<pre><code>a<br>b</code></pre>") == [{"type": "codeBlock", "content": [t("ab")]}]


def test_a_diagram_in_a_list_item_closes_before_the_next_text():
    html = '<ul><li><p>a</p><pre><code class="language-mermaid">g</code></pre>after</li></ul>'
    item = html_to_nodes(html)[0]["content"][0]
    assert item["content"] == [p(t("a")), {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("g")]},
                               p(t("after"))]


def test_a_cut_off_diagram_class_gives_no_text():
    assert html_to_nodes('<pre><code class="language-mermaid', partial=True) == [{"type": "codeBlock"}]
    assert html_to_nodes('<pre><code class="language-mermaid">gr', partial=True) == [
        {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("gr")]}]


def test_an_empty_diagram_keeps_its_language():
    assert html_to_nodes('<pre><code class="language-mermaid"></code></pre>') == [
        {"type": "diagram", "attrs": {"language": "mermaid"}}]


def test_a_diagram_without_a_language_is_mermaid():
    nodes = [{"type": "diagram", "content": [t("graph TD")]}]
    assert nodes_to_html(nodes) == '<pre><code class="language-mermaid">graph TD</code></pre>'


def test_a_diagram_keeps_its_source_in_plain_text():
    nodes = [p(t("See")), {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("graph TD\n  A --> B")]}]
    assert nodes_to_text(nodes) == "See\ngraph TD\n  A --> B"


def test_a_nested_code_stays_inside_the_diagram():
    assert html_to_nodes('<pre><code class="language-mermaid">a<code>b</code>c<br>d</code></pre>') == [
        {"type": "diagram", "attrs": {"language": "mermaid"}, "content": [t("abc<br/>d")]}]
