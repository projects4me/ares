"""
Converts between the Ask prompt's HTML and the editor's ProseMirror block nodes.

The collab intent API speaks ProseMirror JSON of the shared editor schema (the
Deltos package: StarterKit node and mark names), while the Ask prompt takes and
answers HTML limited to ALLOWED_TAGS_TEXT. Clio streams its answer, so
`html_to_nodes(html, partial=True)` accepts a prefix that is still being
written: a cut-off tag or entity at the end is dropped and unclosed elements are
closed, so every prefix gives valid nodes.

A diagram (Deltos schema v2: a `diagram` block holding its source text) is
`<pre><code class="language-mermaid">`, the code block shape Deltos migrates to
a diagram; any other `pre` is a code block.

Never emitted: blockId attributes (the collab server assigns them), suggestion
marks and proposed blocks. Tables, images and task lists are out of scope; their
tags are unknown here and keep only their text.
"""

import re
from html import escape
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from app.services.diagram_language import DEFAULT_DIAGRAM_LANGUAGE, diagram_class, diagram_language
from app.services.diagram_source import diagram_source_for_tag
from app.services.html_sanitizer import DROPPED_WITH_CONTENT, _safe_href

Node = Dict[str, Any]

BLOCK_TAGS = {"p": "paragraph", "ul": "bulletList", "ol": "orderedList", "li": "listItem",
              "blockquote": "blockquote", "pre": "codeBlock",
              "h1": "heading", "h2": "heading", "h3": "heading"}
MARK_TAGS = {"strong": "bold", "em": "italic", "u": "underline", "s": "strike", "code": "code", "a": "link"}
CODE_BLOCKS = {"codeBlock", "diagram"}  # text kept as written, no marks
TEXTBLOCKS = {"paragraph", "heading"} | CODE_BLOCKS
LISTS = {"bulletList", "orderedList"}

# Outer to inner, so the HTML of a node list is the same every time.
MARK_RENDER_ORDER = ["link", "bold", "italic", "underline", "strike", "code"]
MARK_TO_TAG = {"bold": "strong", "italic": "em", "underline": "u", "strike": "s", "code": "code"}

_CUT_OFF_TAG = re.compile(r"</?[A-Za-z!][^>]*$|</?$")
_CUT_OFF_ENTITY = re.compile(r"&#?[A-Za-z0-9]*$")
_SPACES = re.compile(r"\s+")


def _block(type_: str, attrs: Optional[Node] = None) -> Node:
    node: Node = {"type": type_, "content": []}
    if attrs:
        node["attrs"] = attrs
    return node


class _Builder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root: List[Node] = []
        self.stack: List[Node] = []
        self.implicit: List[bool] = []  # frame opened by the builder, not by a tag
        self.marks: List[Node] = []
        self.skip = 0

    # --- tree helpers -------------------------------------------------

    def _children(self) -> List[Node]:
        return self.stack[-1]["content"] if self.stack else self.root

    def _top_type(self) -> Optional[str]:
        return self.stack[-1]["type"] if self.stack else None

    def _open(self, node: Node, implicit: bool = False) -> None:
        self._children().append(node)
        self.stack.append(node)
        self.implicit.append(implicit)

    def _close_top(self) -> None:
        node = self.stack.pop()
        was_implicit = self.implicit.pop()
        kind = node["type"]
        if kind in TEXTBLOCKS:
            self.marks = []
            self._trim_end(node)
            if was_implicit and not node["content"]:
                self._children().remove(node)
                return
        elif kind == "listItem":
            self._finish_item(node)
        elif kind == "blockquote" and not node["content"]:
            node["content"].append({"type": "paragraph"})
        elif kind in LISTS and not node["content"]:
            self._children().remove(node)
            return
        if kind in TEXTBLOCKS and not node["content"]:
            del node["content"]

    @staticmethod
    def _finish_item(node: Node) -> None:
        content = node["content"]
        if not content or content[0]["type"] != "paragraph":
            content.insert(0, {"type": "paragraph"})

    @staticmethod
    def _trim_end(node: Node) -> None:
        content = node["content"]
        if node["type"] in CODE_BLOCKS or not content:
            return
        content[-1]["text"] = content[-1]["text"].rstrip()
        if not content[-1]["text"]:
            content.pop()

    def _close_textblock(self) -> None:
        while self._top_type() in TEXTBLOCKS:
            self._close_top()

    def _ensure_container(self) -> None:
        """Make the top frame able to take a block child."""
        self._close_textblock()
        if self._top_type() in LISTS:
            self._open(_block("listItem"), implicit=True)

    def _ensure_textblock(self) -> None:
        if self._top_type() in TEXTBLOCKS:
            return
        self._ensure_container()
        self._open(_block("paragraph"), implicit=True)

    # --- parser events ------------------------------------------------

    def handle_starttag(self, tag, attrs):
        if tag in DROPPED_WITH_CONTENT:
            self.skip += 1
            return
        if self._diagram_source(tag):
            return
        if tag in BLOCK_TAGS:
            self._start_block(tag)
        elif tag == "code" and self._top_type() == "codeBlock":
            self._mark_diagram(dict(attrs).get("class"))
        elif tag in MARK_TAGS:
            self._start_mark(tag, dict(attrs))

    def handle_startendtag(self, tag, attrs):
        if self._diagram_source(tag):
            return
        if tag in BLOCK_TAGS:
            self._start_block(tag)
            self._end_block(tag)

    def _diagram_source(self, tag: str) -> bool:
        """Inside a diagram, keep a tag that is part of its source as text; True when it was."""
        source = diagram_source_for_tag(tag) if self._top_type() == "diagram" else None
        if source is not None:
            self.handle_data(source)
        return source is not None

    def _start_block(self, tag: str) -> None:
        kind = BLOCK_TAGS[tag]
        if kind == "listItem":
            self._close_textblock()
            if self._top_type() != "bulletList" and self._top_type() != "orderedList":
                return  # a stray li: its text stays, in the current block
        else:
            self._ensure_container()
        attrs = {"level": int(tag[1])} if kind == "heading" else None
        self._open(_block(kind, attrs))

    def _mark_diagram(self, code_class: Optional[str]) -> None:
        """Turn the open code block into a diagram when its code names a diagram language and only whitespace
        (the layout between `<pre>` and `<code>`) came before it; that whitespace is dropped."""
        language = diagram_language(code_class)
        node = self.stack[-1]
        if language and all(not child.get("text", "").strip() for child in node["content"]):
            node["type"] = "diagram"
            node["attrs"] = {"language": language}
            node["content"] = []

    def _start_mark(self, tag: str, attrs: Dict[str, Optional[str]]) -> None:
        kind = MARK_TAGS[tag]
        if any(mark["type"] == kind for mark in self.marks):
            self.marks.append({"type": kind, "_dup": True})
            return
        mark: Node = {"type": kind}
        if kind == "link":
            href = _safe_href(attrs.get("href"))
            if not href:
                self.marks.append({"type": kind, "_skip": True})
                return
            mark["attrs"] = {"href": href}
        self.marks.append(mark)

    def handle_endtag(self, tag):
        if tag in DROPPED_WITH_CONTENT:
            self.skip = max(0, self.skip - 1)
        elif tag in BLOCK_TAGS:
            self._end_block(tag)
        elif tag in MARK_TAGS:
            kind = MARK_TAGS[tag]
            for index in range(len(self.marks) - 1, -1, -1):
                if self.marks[index]["type"] == kind:
                    del self.marks[index]
                    break

    def _end_block(self, tag: str) -> None:
        kind = BLOCK_TAGS[tag]
        if kind == "codeBlock" and self._top_type() == "diagram":
            kind = "diagram"  # a pre read as a diagram closes as one
        if not any(node["type"] == kind for node in self.stack):
            return
        while self.stack:
            top = self._top_type()
            self._close_top()
            if top == kind:
                break

    def handle_data(self, data):
        if self.skip or not data:
            return
        in_code = self._top_type() in CODE_BLOCKS
        if not in_code:
            data = _SPACES.sub(" ", data)
            if not data.strip() and self._top_type() not in TEXTBLOCKS:
                return  # whitespace between blocks
        self._ensure_textblock()
        children = self._children()
        if not in_code and not children:
            data = data.lstrip()
            if not data:
                return
        marks = [] if in_code else [m for m in self.marks if "_dup" not in m and "_skip" not in m]
        marks = [dict(m) for m in marks]
        last = children[-1] if children else None
        if last and last.get("marks", []) == marks:
            last["text"] += data
            return
        node: Node = {"type": "text", "text": data}
        if marks:
            node["marks"] = marks
        children.append(node)

    def result(self) -> List[Node]:
        while self.stack:
            self._close_top()
        return self.root


def html_to_nodes(html: str, partial: bool = False) -> List[Node]:
    """Convert HTML to ProseMirror block nodes; `partial` accepts a prefix still being written."""
    if not html:
        return []
    if partial:
        html = _CUT_OFF_TAG.sub("", html)
        html = _CUT_OFF_ENTITY.sub("", html)
    builder = _Builder()
    builder.feed(html)
    builder.close()
    return builder.result()


# --- nodes to HTML -------------------------------------------------------


def _inline_html(node: Node) -> str:
    text = escape(node.get("text", ""), quote=False)
    marks = {m.get("type"): m for m in node.get("marks", [])}
    for name in reversed(MARK_RENDER_ORDER):
        if name not in marks:
            continue
        if name == "link":
            href = _safe_href((marks[name].get("attrs") or {}).get("href"))
            if href:
                text = '<a href="%s">%s</a>' % (escape(href, quote=True), text)
        else:
            tag = MARK_TO_TAG[name]
            text = "<%s>%s</%s>" % (tag, text, tag)
    return text


def _children_html(node: Node) -> str:
    return "".join(node_to_html(child) for child in node.get("content", []))


def node_to_html(node: Node) -> str:
    """HTML of one node, limited to the allowed tags. Unknown nodes keep their content."""
    kind = node.get("type")
    if kind == "text":
        return _inline_html(node)
    if kind == "hardBreak":
        return " "
    inner = _children_html(node)
    if kind == "paragraph":
        return "<p>%s</p>" % inner
    if kind == "heading":
        level = (node.get("attrs") or {}).get("level", 1)
        level = level if level in (1, 2, 3) else 1
        return "<h%d>%s</h%d>" % (level, inner, level)
    if kind == "bulletList":
        return "<ul>%s</ul>" % inner
    if kind == "orderedList":
        return "<ol>%s</ol>" % inner
    if kind == "listItem":
        return "<li>%s</li>" % inner
    if kind == "blockquote":
        return "<blockquote>%s</blockquote>" % inner
    if kind == "codeBlock":
        return "<pre><code>%s</code></pre>" % escape(nodes_to_text([node]), quote=False)
    if kind == "diagram":
        language = (node.get("attrs") or {}).get("language", DEFAULT_DIAGRAM_LANGUAGE)
        return '<pre><code class="%s">%s</code></pre>' % (diagram_class(language),
                                                         escape(nodes_to_text([node]), quote=False))
    return inner


def nodes_to_html(nodes: List[Node]) -> str:
    return "".join(node_to_html(node) for node in nodes)


# --- nodes to plain text -------------------------------------------------


def _inline_text(node: Node) -> str:
    if node.get("type") == "text":
        return node.get("text", "")
    if node.get("type") == "hardBreak":
        return "\n"
    return "".join(_inline_text(child) for child in node.get("content", []))


def _text_lines(node: Node, indent: str = "") -> List[str]:
    kind = node.get("type")
    children = node.get("content", [])
    if kind in LISTS:
        lines: List[str] = []
        for number, item in enumerate(children, 1):
            marker = "- " if kind == "bulletList" else "%d. " % number
            item_lines = [line for child in item.get("content", []) for line in _text_lines(child, indent + "  ")]
            if item_lines:
                first = item_lines[0].lstrip() if not item_lines[0].startswith(indent + "  ") else item_lines[0][len(indent) + 2:]
                lines.append(indent + marker + first)
                lines.extend(item_lines[1:])
            else:
                lines.append(indent + marker.rstrip())
        return lines
    if kind in TEXTBLOCKS or kind == "text":
        return [indent + line for line in _inline_text(node).split("\n")]
    return [line for child in children for line in _text_lines(child, indent)]


def nodes_to_text(nodes: List[Node]) -> str:
    """Plain text of the nodes: one line per block, list items marked with - or 1."""
    lines = [line for node in nodes for line in _text_lines(node)]
    return "\n".join(lines)
