#!/usr/bin/env python3
"""Transform a Jupyter Notebook (.ipynb) into a dark, starry static HTML with section pages.

Navigation: bottom bar, arrow keys, or keep scrolling past the end / start of a page.
Optional dependency for syntax highlighting: ``pip install pygments``.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any


# Syntax highlighting uses Pygments (pip install pygments). Without it, code is shown unhighlighted.
# Any Pygments style works, e.g. "monokai", "one-dark", "dracula", "nord", "github-dark", "material".
CODE_STYLE = "monokai"

try:
    from pygments import highlight as _pyg_highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name
    from pygments.util import ClassNotFound

    HAVE_PYGMENTS = True
except ImportError:  # pragma: no cover
    HAVE_PYGMENTS = False


def highlight_code(source: str, lang: str = "python") -> str:
    """Return syntax-highlighted HTML (token spans only) for ``source``; falls back to plain escaping."""
    if not HAVE_PYGMENTS:
        return html.escape(source)
    try:
        lexer = get_lexer_by_name(lang or "text")
    except ClassNotFound:
        return html.escape(source)
    return _pyg_highlight(source, lexer, HtmlFormatter(nowrap=True)).rstrip("\n")


def pygments_css() -> str:
    """CSS for the chosen dark code theme, scoped to ``.code-block``."""
    if not HAVE_PYGMENTS:
        return ""
    try:
        return HtmlFormatter(style=CODE_STYLE).get_style_defs(".code-block")
    except ClassNotFound:
        return HtmlFormatter(style="monokai").get_style_defs(".code-block")


def render_inline_markdown(text: str) -> str:
    """Convert basic inline Markdown (code, bold, italic, links, images) to safe HTML."""
    escaped = html.escape(text)

    # Images: ![alt](src)
    escaped = re.sub(
        r"!\[([^\]]*)\]\(([^)]+)\)",
        lambda m: (
            f'<figure class="md-media"><img src="{html.escape(m.group(2))}" '
            f'alt="{html.escape(m.group(1))}" />'
            + (f"<figcaption>{html.escape(m.group(1))}</figcaption>" if m.group(1) else "")
            + "</figure>"
        ),
        escaped,
    )

    # Inline code: `code`
    escaped = re.sub(
        r"`([^`\n]+)`",
        lambda m: f'<code class="inline-code">{m.group(1)}</code>',
        escaped,
    )

    # Bold: **text** or __text__
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"__([^_]+)__", r"<strong>\1</strong>", escaped)

    # Italic: *text* or _text_ (careful not to match inside words/underscores)
    escaped = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", escaped)
    escaped = re.sub(r"\b_([^_\n]+)_\b", r"<em>\1</em>", escaped)

    # Links: [label](url)
    escaped = re.sub(
        r"\[([^\]]+)\]\(([^)]+)\)",
        lambda m: (
            f'<a href="{html.escape(m.group(2))}" target="_blank" rel="noopener noreferrer">'
            f"{m.group(1)}</a>"
        ),
        escaped,
    )
    return escaped


def render_markdown_block(md_source: str) -> str:
    """Convert a Markdown block into HTML blocks."""
    lines = md_source.splitlines()
    out: list[str] = []
    in_fenced_code = False
    code_lang = ""
    code_lines: list[str] = []
    list_type: str | None = None
    list_items: list[str] = []
    para_lines: list[str] = []

    def flush_para() -> None:
        nonlocal para_lines
        if para_lines:
            joined = " ".join(line.strip() for line in para_lines if line.strip())
            if joined:
                out.append(f"<p>{render_inline_markdown(joined)}</p>")
            para_lines = []

    def flush_list() -> None:
        nonlocal list_type, list_items
        if list_type and list_items:
            tag = "ul" if list_type == "ul" else "ol"
            items_html = "".join(f"<li>{item}</li>" for item in list_items)
            out.append(f"<{tag}>{items_html}</{tag}>")
            list_type = None
            list_items = []

    for line in lines:
        fence_match = re.match(r"^```([A-Za-z0-9_-]*)\s*$", line)
        if fence_match:
            flush_para()
            flush_list()
            if not in_fenced_code:
                in_fenced_code = True
                code_lang = fence_match.group(1)
                code_lines = []
            else:
                lang_attr = f' data-lang="{html.escape(code_lang)}"' if code_lang else ""
                out.append(
                    f'<pre class="code-block"{lang_attr}><code>'
                    + highlight_code("\n".join(code_lines), code_lang or "text")
                    + "</code></pre>"
                )
                in_fenced_code = False
                code_lang = ""
                code_lines = []
            continue

        if in_fenced_code:
            code_lines.append(line)
            continue

        stripped = line.strip()
        if not stripped:
            flush_para()
            flush_list()
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            flush_para()
            flush_list()
            level = len(heading_match.group(1))
            title_html = render_inline_markdown(heading_match.group(2).strip())
            out.append(f"<h{level}>{title_html}</h{level}>")
            continue

        if re.match(r"^(-{3,}|\*{3,}|_{3,})$", stripped):
            flush_para()
            flush_list()
            out.append('<hr class="section-rule" />')
            continue

        if stripped.startswith(">"):
            flush_para()
            flush_list()
            quote_text = re.sub(r"^>\s?", "", stripped)
            out.append(f"<blockquote>{render_inline_markdown(quote_text)}</blockquote>")
            continue

        ul_match = re.match(r"^[-*+]\s+(.*)$", stripped)
        ol_match = re.match(r"^\d+\.\s+(.*)$", stripped)
        if ul_match:
            flush_para()
            if list_type not in (None, "ul"):
                flush_list()
            list_type = "ul"
            list_items.append(render_inline_markdown(ul_match.group(1)))
            continue
        if ol_match:
            flush_para()
            if list_type not in (None, "ol"):
                flush_list()
            list_type = "ol"
            list_items.append(render_inline_markdown(ol_match.group(1)))
            continue

        para_lines.append(line)

    if in_fenced_code:
        out.append(
            '<pre class="code-block"><code>' + html.escape("\n".join(code_lines)) + "</code></pre>"
        )
    flush_para()
    flush_list()
    return "\n".join(out)


def normalize_multistring(value: Any) -> str:
    """Join notebook string-or-list-of-strings fields cleanly."""
    if isinstance(value, list):
        return "".join(str(x) for x in value)
    if isinstance(value, str):
        return value
    return ""


def render_outputs(outputs: list[dict[str, Any]]) -> str:
    """Render cell outputs (streams, images, HTML, text, errors) as HTML."""
    if not outputs:
        return ""

    parts: list[str] = []
    for out in outputs:
        otype = out.get("output_type", "")

        if otype == "stream":
            text = normalize_multistring(out.get("text", ""))
            if text:
                parts.append(f'<pre class="output-stream"><code>{html.escape(text)}</code></pre>')

        elif otype in ("display_data", "execute_result"):
            data = out.get("data", {})
            if not isinstance(data, dict):
                continue

            if "image/png" in data:
                b64 = normalize_multistring(data["image/png"]).strip()
                parts.append(
                    f'<div class="output-visual"><img src="data:image/png;base64,{b64}" '
                    f'alt="Notebook output plot" /></div>'
                )
            elif "image/jpeg" in data:
                b64 = normalize_multistring(data["image/jpeg"]).strip()
                parts.append(
                    f'<div class="output-visual"><img src="data:image/jpeg;base64,{b64}" '
                    f'alt="Notebook output image" /></div>'
                )
            elif "image/svg+xml" in data:
                svg_content = normalize_multistring(data["image/svg+xml"]).strip()
                if svg_content.lstrip().startswith("<svg"):
                    parts.append(f'<div class="output-visual">{svg_content}</div>')
                else:
                    b64 = svg_content
                    parts.append(
                        f'<div class="output-visual"><img src="data:image/svg+xml;base64,{b64}" '
                        f'alt="Notebook SVG diagram" /></div>'
                    )
            elif "text/html" in data:
                raw_html = normalize_multistring(data["text/html"])
                parts.append(f'<div class="output-html">{raw_html}</div>')
            elif "text/plain" in data:
                plain = normalize_multistring(data["text/plain"])
                if plain:
                    prefix = ""
                    if otype == "execute_result" and out.get("execution_count") is not None:
                        prefix = f"[{out['execution_count']}]: "
                    parts.append(
                        f'<pre class="output-text"><code>{html.escape(prefix + plain)}</code></pre>'
                    )

        elif otype == "error":
            tb = out.get("traceback", [])
            tb_text = "\n".join(str(line) for line in tb) if isinstance(tb, list) else str(tb)
            ansi_clean = re.sub(r"\x1b\[[0-9;]*m", "", tb_text)
            parts.append(f'<pre class="output-error"><code>{html.escape(ansi_clean)}</code></pre>')

    if not parts:
        return ""
    return '<div class="cell-outputs">' + "\n".join(parts) + "</div>"


def render_code_cell(cell: dict[str, Any]) -> str:
    """Render a Python code cell and its outputs."""
    source = normalize_multistring(cell.get("source", ""))
    exec_count = cell.get("execution_count")
    badge = f"In [{exec_count if exec_count is not None else ' '}]"
    outputs_html = render_outputs(cell.get("outputs", []))

    return (
        '<section class="code-cell">'
        f'<div class="code-meta"><span class="label-newsreader code-badge">{html.escape(badge)}</span></div>'
        f'<pre class="code-block"><code>{highlight_code(source, "python")}</code></pre>'
        f"{outputs_html}"
        "</section>"
    )


def split_markdown_by_headings(md_source: str) -> list[tuple[str | None, str]]:
    """
    Split a markdown cell into (heading_title_or_None, chunk_markdown) pairs
    when level 1 or level 2 headings appear so each markdown section gets its own page.
    """
    lines = md_source.splitlines()
    chunks: list[tuple[str | None, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []
    in_fence = False

    for line in lines:
        if re.match(r"^```", line.strip()):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            h_match = re.match(r"^(#{1,2})\s+(.+?)\s*$", line.strip())
            if h_match:
                if any(l.strip() for l in current_lines) or current_title is not None:
                    chunks.append((current_title, current_lines))
                clean_title = re.sub(r"[*_`]", "", h_match.group(2)).strip()
                current_title = clean_title or "Section"
                current_lines = [line]
                continue

        current_lines.append(line)

    if any(l.strip() for l in current_lines) or current_title is not None or not chunks:
        chunks.append((current_title, current_lines))

    return [(title, "\n".join(body)) for title, body in chunks]


def build_pages(notebook: dict[str, Any]) -> list[dict[str, str]]:
    """
    Group notebook cells into pages per markdown section.
    Each markdown section starts a new page and absorbs subsequent code/output cells
    until the next markdown section.
    """
    cells = notebook.get("cells", [])
    pages: list[dict[str, Any]] = []

    def ensure_page(title: str) -> dict[str, Any]:
        if not pages:
            page = {"title": title, "html_chunks": []}
            pages.append(page)
        return pages[-1]

    for cell in cells:
        ctype = cell.get("cell_type", "")
        if ctype == "markdown":
            md_source = normalize_multistring(cell.get("source", ""))
            sections = split_markdown_by_headings(md_source)
            for idx, (sec_title, sec_md) in enumerate(sections):
                # Start a new page on every heading section, or on a markdown cell
                # when no pages exist yet or previous content already formed a section.
                if sec_title is not None:
                    title = sec_title
                    pages.append({"title": title, "html_chunks": []})
                elif not pages:
                    pages.append({"title": "Overview", "html_chunks": []})
                elif idx > 0:
                    pages.append({"title": f"Section {len(pages) + 1}", "html_chunks": []})

                pages[-1]["html_chunks"].append(
                    f'<article class="md-section">{render_markdown_block(sec_md)}</article>'
                )

        elif ctype == "code":
            page = ensure_page("Notebook")
            page["html_chunks"].append(render_code_cell(cell))

    if not pages:
        pages.append({"title": "Empty Notebook", "html_chunks": ["<p>No cells found.</p>"]})

    rendered_pages: list[dict[str, str]] = []
    for i, p in enumerate(pages):
        rendered_pages.append(
            {
                "index": str(i),
                "title": p["title"],
                "content": "\n".join(p["html_chunks"]),
            }
        )
    return rendered_pages


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__TITLE__</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link
    href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,300..500;1,6..72,300..500&display=swap"
    rel="stylesheet"
  />
  <style>
    /* Closest to Anthropic Serif with sturdy distance scaling */
    .label-newsreader {
      font-family: 'Newsreader', serif;
      font-optical-sizing: auto;
      font-weight: 400;
      letter-spacing: 0.01em; /* Serifs need tighter tracking than sans-serifs */
    }

    :root {
      --bg-void: #000000;
      --bg-surface: rgba(255, 255, 255, 0.03);
      --bg-code: rgba(255, 255, 255, 0.045);
      --fg-primary: #f4f4f5;
      --fg-muted: #a1a1aa;
      --fg-subtle: #71717a;
      --border-hairline: rgba(255, 255, 255, 0.12);
      --accent-rare: #93c5fd; /* Rare calm accent for active focus */
    }

    * { box-sizing: border-box; }

    html {
      scrollbar-width: thin;
      scrollbar-color: rgba(255, 255, 255, 0.22) transparent;
    }
    ::-webkit-scrollbar { width: 5px; height: 5px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.2); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.38); }

    html, body {
      margin: 0;
      padding: 0;
      min-height: 100%;
      background-color: var(--bg-void);
      color: var(--fg-primary);
      font-family: 'Newsreader', Georgia, serif;
      font-optical-sizing: auto;
      font-size: 15.5px;
      line-height: 1.6;
      overflow-x: hidden;
    }

    /* Near-black sky; the tiny slow-drifting stars are painted on this canvas */
    #starfield {
      position: fixed;
      inset: 0;
      width: 100vw;
      height: 100vh;
      z-index: 0;
      pointer-events: none;
      background: #000;
    }

    .stage {
      position: relative;
      z-index: 1;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 1.3rem 0 5rem;
    }

    .page-column {
      width: 52vw;
      max-width: 960px;
      min-width: 0;
    }

    @media (max-width: 900px), (orientation: portrait) {
      .page-column { width: min(90vw, 680px); }
      html, body { font-size: 15px; }
    }

    .page-view { display: none; }
    .page-view.is-active { display: block; animation: fadeIn 0.2s ease-out; }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(3px); }
      to   { opacity: 1; transform: translateY(0); }
    }
    @media (prefers-reduced-motion: reduce) {
      .page-view.is-active { animation: none; }
    }

    .md-section { margin-bottom: 1.4rem; }
    .md-section > :first-child { margin-top: 0; }

    .md-section h1,
    .md-section h2,
    .md-section h3,
    .md-section h4 {
      font-family: 'Newsreader', serif;
      font-optical-sizing: auto;
      font-weight: 400;
      color: var(--fg-primary);
      line-height: 1.25;
      letter-spacing: 0.005em;
      margin-top: 1.3rem;
      margin-bottom: 0.5rem;
    }
    .md-section h1 { font-size: 1.55rem; margin-top: 0; }
    .md-section h2 { font-size: 1.25rem; }
    .md-section h3 { font-size: 1.08rem; }
    .md-section h4 { font-size: 1rem; }

    .md-section p { margin: 0 0 0.75rem; }

    .md-section ul,
    .md-section ol { margin: 0 0 0.8rem; padding-left: 1.3rem; }
    .md-section li { margin-bottom: 0.25rem; }

    .md-section blockquote {
      margin: 0.9rem 0;
      padding: 0.1rem 0 0.1rem 0.9rem;
      border-left: 2px solid var(--border-hairline);
      color: var(--fg-muted);
      font-style: italic;
    }

    .md-section a {
      color: var(--accent-rare);
      text-decoration: none;
      border-bottom: 1px solid rgba(147, 197, 253, 0.35);
    }
    .md-section a:hover { border-bottom-color: var(--accent-rare); }

    .section-rule {
      border: 0;
      border-top: 1px solid var(--border-hairline);
      margin: 1.3rem 0;
    }

    .code-cell { margin: 1.1rem 0 1.5rem; }

    .code-meta { display: flex; justify-content: flex-start; margin-bottom: 0.25rem; }
    .code-badge { font-size: 0.75rem; color: var(--fg-subtle); }

    pre, code {
      font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }

    code.inline-code {
      font-size: 0.84em;
      padding: 0.1em 0.33em;
      border-radius: 4px;
      background: var(--bg-code);
      color: var(--fg-primary);
    }

    pre.code-block,
    pre.output-stream,
    pre.output-text,
    pre.output-error {
      margin: 0;
      padding: 0.7rem 0.9rem;
      font-size: 0.76rem;
      line-height: 1.5;
      border-radius: 6px;
      border: 1px solid var(--border-hairline);
      background: var(--bg-code);
      color: var(--fg-primary);
      overflow-x: auto;
      scrollbar-width: thin;
      scrollbar-color: rgba(255, 255, 255, 0.2) transparent;
    }

    /* Syntax highlighting theme (generated from Pygments style: __CODE_STYLE__) */
__PYGMENTS_CSS__
    pre.code-block { background: var(--bg-code); }

    .cell-outputs {
      margin-top: 0.5rem;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }

    pre.output-stream,
    pre.output-text { background: var(--bg-surface); color: var(--fg-muted); }

    pre.output-error {
      background: rgba(255, 255, 255, 0.03);
      border-color: rgba(255, 255, 255, 0.25);
      color: var(--fg-primary);
    }

    .output-visual,
    .md-media {
      margin: 0.6rem 0;
      padding: 0.5rem;
      border-radius: 6px;
      border: 1px solid var(--border-hairline);
      background: rgba(255, 255, 255, 0.02);
      text-align: center;
    }

    .output-visual img,
    .output-visual svg,
    .md-media img {
      max-width: 100%;
      height: auto;
      display: inline-block;
      border-radius: 3px;
    }

    .md-media figcaption { margin-top: 0.35rem; font-size: 0.78rem; color: var(--fg-muted); }

    .output-html {
      overflow-x: auto;
      padding: 0.45rem 0.65rem;
      border-radius: 6px;
      border: 1px solid var(--border-hairline);
      background: rgba(255, 255, 255, 0.02);
      font-size: 0.8rem;
    }

    /* Thin progress line shown while "over-scrolling" towards the next / previous page */
    .edge-hint {
      position: fixed;
      left: 0;
      right: 0;
      height: 2px;
      z-index: 9;
      background: var(--accent-rare);
      opacity: 0;
      transform: scaleX(0);
      transform-origin: center;
      pointer-events: none;
      transition: opacity 0.25s ease;
    }
    .edge-hint.top { top: 0; }
    .edge-hint.bottom { bottom: 0; }

    /* Minimalist navigation near the bottom */
    .bottom-nav-wrap {
      position: fixed;
      left: 0;
      right: 0;
      bottom: 0.8rem;
      z-index: 10;
      display: flex;
      justify-content: center;
      pointer-events: none;
    }

    .bottom-nav {
      pointer-events: auto;
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      max-width: min(92vw, 820px);
      padding: 0.28rem 0.45rem;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.82);
      border: 1px solid var(--border-hairline);
      backdrop-filter: blur(8px);
      overflow-x: auto;
      scrollbar-width: none;
    }
    .bottom-nav::-webkit-scrollbar { display: none; }

    .nav-arrow,
    .page-pill {
      appearance: none;
      border: 0;
      background: transparent;
      color: var(--fg-muted);
      font-family: 'Newsreader', serif;
      font-size: 0.78rem;
      line-height: 1.2;
      padding: 0.28rem 0.52rem;
      border-radius: 999px;
      cursor: pointer;
      white-space: nowrap;
      transition: color 0.15s ease, background-color 0.15s ease;
    }

    .nav-arrow:hover:not(:disabled),
    .page-pill:hover { color: var(--fg-primary); background: rgba(255, 255, 255, 0.06); }

    .nav-arrow:disabled { opacity: 0.25; cursor: default; }

    .page-pill.is-active { color: var(--accent-rare); background: rgba(147, 197, 253, 0.1); }

    .pill-num { color: var(--fg-subtle); font-size: 0.72rem; margin-right: 0.12rem; }
    .page-pill.is-active .pill-num { color: var(--accent-rare); }

    .page-counter { padding: 0 0.4rem; font-size: 0.74rem; color: var(--fg-subtle); white-space: nowrap; }
  </style>
</head>
<body>
  <canvas id="starfield" aria-hidden="true"></canvas>
  <div class="edge-hint top" id="hintTop"></div>
  <div class="edge-hint bottom" id="hintBottom"></div>

  <main class="stage">
    <div class="page-column">
      __PAGES__
    </div>
  </main>

  <div class="bottom-nav-wrap">
    <nav class="bottom-nav" aria-label="Section pages">
      <button type="button" class="nav-arrow" id="prevPage" aria-label="Previous page">&larr;</button>
      __NAV__
      <button type="button" class="nav-arrow" id="nextPage" aria-label="Next page">&rarr;</button>
      <span class="page-counter" id="pageCounter">1 / __TOTAL__</span>
    </nav>
  </div>

  <script>
    /* ---------- Slowly drifting tiny stars (canvas) ---------- */
    (function () {
      const canvas = document.getElementById('starfield');
      const ctx = canvas.getContext('2d');
      const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const STAR_DENSITY = 1 / 11000;   // stars per CSS pixel^2 (about 190 on a 1920x1080 window)
      const DRIFT = 1.0;                // global speed multiplier; stars move only ~1-4 px per second
      let w = 0, h = 0, stars = [], last = 0;

      function resize() {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        w = window.innerWidth;
        h = window.innerHeight;
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const n = Math.round(w * h * STAR_DENSITY);
        stars = Array.from({ length: n }, () => {
          const depth = Math.random();             // 0 = far/faint/slow, 1 = near/brighter/faster
          return {
            x: Math.random() * w,
            y: Math.random() * h,
            r: 0.35 + depth * 0.7,
            a: 0.18 + depth * 0.6,
            v: (0.6 + depth * 2.6) * DRIFT
          };
        });
        draw();
      }

      function draw() {
        ctx.clearRect(0, 0, w, h);
        for (const s of stars) {
          ctx.globalAlpha = s.a;
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(s.x, s.y, s.r, 0, 6.2832);
          ctx.fill();
        }
        ctx.globalAlpha = 1;
      }

      function tick(t) {
        const dt = Math.min((t - last) / 1000 || 0, 0.1);
        last = t;
        for (const s of stars) {
          s.x += s.v * dt * 0.92;        // gentle drift to the right ...
          s.y -= s.v * dt * 0.38;        // ... and slightly upwards
          if (s.x > w + 2) s.x = -2;
          if (s.y < -2) s.y = h + 2;
        }
        draw();
        requestAnimationFrame(tick);
      }

      window.addEventListener('resize', resize);
      resize();
      if (!reduceMotion) requestAnimationFrame(tick);
    })();

    /* ---------- Page navigation ---------- */
    (function () {
      const pages = Array.from(document.querySelectorAll('.page-view'));
      const pills = Array.from(document.querySelectorAll('.page-pill'));
      const prevBtn = document.getElementById('prevPage');
      const nextBtn = document.getElementById('nextPage');
      const counter = document.getElementById('pageCounter');
      const hintTop = document.getElementById('hintTop');
      const hintBottom = document.getElementById('hintBottom');
      const root = document.documentElement;
      let current = 0;

      function showPage(index, where) {
        if (index < 0 || index >= pages.length) return;
        current = index;

        pages.forEach((el, i) => el.classList.toggle('is-active', i === current));
        pills.forEach((el, i) => {
          const active = i === current;
          el.classList.toggle('is-active', active);
          if (active) el.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
        });

        if (prevBtn) prevBtn.disabled = current === 0;
        if (nextBtn) nextBtn.disabled = current === pages.length - 1;
        if (counter) counter.textContent = (current + 1) + ' / ' + pages.length;

        if (where === 'top') window.scrollTo(0, 0);
        else if (where === 'bottom') window.scrollTo(0, root.scrollHeight);
      }

      pills.forEach((pill) => {
        pill.addEventListener('click', () => showPage(Number(pill.dataset.target), 'top'));
      });
      if (prevBtn) prevBtn.addEventListener('click', () => showPage(current - 1, 'top'));
      if (nextBtn) nextBtn.addEventListener('click', () => showPage(current + 1, 'top'));

      document.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowLeft') showPage(current - 1, 'top');
        if (e.key === 'ArrowRight') showPage(current + 1, 'top');
      });

      /* ---- Over-scroll navigation: keep scrolling past the page end / start ---- */
      const THRESHOLD = 450;     // accumulated wheel distance (px) needed to flip the page
      const GESTURE_GAP = 250;   // ms of silence that separates two scroll gestures
      const IDLE_RESET = 800;    // ms of silence after which accumulated over-scroll is forgotten
      const COOLDOWN = 700;      // ms during which wheel input is ignored after a page flip
      let lastWheel = 0, armed = 0, accum = 0, lockUntil = 0;

      function atEdge(dir) {
        if (dir > 0) return window.innerHeight + window.scrollY >= root.scrollHeight - 2;
        return window.scrollY <= 0;
      }

      function showHint(dir, amount) {
        const p = Math.max(0, Math.min(1, amount / THRESHOLD));
        const el = dir > 0 ? hintBottom : hintTop;
        const other = dir > 0 ? hintTop : hintBottom;
        other.style.opacity = 0;
        el.style.opacity = p > 0 ? 0.7 : 0;
        el.style.transform = 'scaleX(' + p + ')';
      }
      function clearHints() { showHint(1, 0); showHint(-1, 0); }

      window.addEventListener('wheel', (e) => {
        if (e.ctrlKey) return;                                   // pinch-zoom, not scrolling
        let dy = e.deltaY;
        if (e.deltaMode === 1) dy *= 16;
        else if (e.deltaMode === 2) dy *= window.innerHeight;
        if (!dy || Math.abs(dy) < Math.abs(e.deltaX)) return;

        const now = performance.now();
        if (now < lockUntil) { lastWheel = now; return; }

        const dir = dy > 0 ? 1 : -1;
        if (now - lastWheel > IDLE_RESET) accum = 0;
        // A gesture only counts if it STARTED while the page was already at its end/start,
        // so the momentum of the scroll that merely reached the edge never flips the page.
        if (now - lastWheel > GESTURE_GAP) armed = atEdge(dir) ? dir : 0;
        lastWheel = now;

        if (armed !== dir || !atEdge(dir)) { accum = 0; clearHints(); return; }

        accum += Math.abs(dy);
        showHint(dir, accum);

        if (accum >= THRESHOLD) {
          const target = current + dir;
          accum = 0;
          armed = 0;
          lockUntil = now + COOLDOWN;
          clearHints();
          if (target >= 0 && target < pages.length) showPage(target, dir > 0 ? 'top' : 'bottom');
        }
      }, { passive: true });

      window.addEventListener('scroll', () => {
        if (accum > 0 && !atEdge(1) && !atEdge(-1)) { accum = 0; clearHints(); }
      }, { passive: true });

      showPage(0, null);
    })();
  </script>
</body>
</html>
"""


def build_html(notebook_title: str, pages: list[dict[str, str]]) -> str:
    """Assemble the complete static HTML document."""
    pages_html_list: list[str] = []
    nav_buttons_list: list[str] = []

    for p in pages:
        idx = int(p["index"])
        active_cls = " is-active" if idx == 0 else ""
        short_label = p["title"] if len(p["title"]) <= 34 else p["title"][:31].rstrip() + "..."
        pages_html_list.append(
            f'<div class="page-view{active_cls}" data-page="{idx}" role="tabpanel" '
            f'aria-label="{html.escape(p["title"])}">\n'
            f"{p['content']}\n"
            f"</div>"
        )
        nav_buttons_list.append(
            f'<button type="button" class="page-pill{active_cls}" data-target="{idx}" '
            f'title="{html.escape(p["title"])}">'
            f'<span class="pill-num">{idx + 1}</span> '
            f'<span class="pill-label">{html.escape(short_label)}</span>'
            f"</button>"
        )

    return (
        HTML_TEMPLATE.replace("__TITLE__", html.escape(notebook_title))
        .replace("__CODE_STYLE__", CODE_STYLE)
        .replace("__PYGMENTS_CSS__", pygments_css())
        .replace("__PAGES__", "\n".join(pages_html_list))
        .replace("__NAV__", "\n".join(nav_buttons_list))
        .replace("__TOTAL__", str(len(pages)))
    )


def convert_notebook_to_html(ipynb_path: str | Path) -> Path:
    """Read an .ipynb file and write a matching .html file in the same directory."""
    source_path = Path(ipynb_path).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Notebook not found: {source_path}")
    if source_path.suffix.lower() != ".ipynb":
        raise ValueError(f"Expected a .ipynb file, got: {source_path}")

    notebook_data = json.loads(source_path.read_text(encoding="utf-8"))
    pages = build_pages(notebook_data)
    title = source_path.stem.replace("_", " ").replace("-", " ").title()
    html_output = build_html(title, pages)

    target_path = source_path.with_suffix(".html")
    target_path.write_text(html_output, encoding="utf-8")
    return target_path


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python ipynb_to_starry_html.py <path/to/notebook.ipynb>", file=sys.stderr)
        return 1

    try:
        out_file = convert_notebook_to_html(argv[1])
        print(f"Generated: {out_file}")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
