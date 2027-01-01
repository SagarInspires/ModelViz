//! Self-contained interactive HTML model explorer (zero external CDN dependencies).

use std::fmt::Write as _;

use modelviz_core::{graph_to_json, validate_graph, ModelGraph};

use crate::svg::{render_svg, xml_escape, RenderOptions};
use crate::theme::VisualStyle;

/// Renders a complete interactive HTML explorer for a [`ModelGraph`].
///
/// Includes pan/zoom viewport, live style switcher (`modern`, `scientific`, `technical`),
/// clickable node inspector panel, and embedded reproducible JSON IR.
#[must_use]
pub fn render_html(graph: &ModelGraph, default_style: VisualStyle) -> String {
    let svg_modern = render_svg(
        graph,
        RenderOptions {
            style: VisualStyle::Modern,
            ..RenderOptions::default()
        },
    );
    let svg_scientific = render_svg(
        graph,
        RenderOptions {
            style: VisualStyle::Scientific,
            ..RenderOptions::default()
        },
    );
    let svg_technical = render_svg(
        graph,
        RenderOptions {
            style: VisualStyle::Technical,
            ..RenderOptions::default()
        },
    );
    let ir_json = graph_to_json(graph)
        .replace('<', "\\u003c")
        .replace('>', "\\u003e");
    let report = validate_graph(graph);
    let summary = graph.summary();

    let mut html = String::with_capacity(64_000);
    let _ = writeln!(
        html,
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{} — ModelViz Explorer</title>
<style>
  :root {{ --bg:#0b1120; --panel:#111827; --border:#1f2937; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; overflow:hidden; }}
  header {{ display:flex; align-items:center; justify-content:space-between; padding:12px 20px; background:var(--panel); border-bottom:1px solid var(--border); gap:16px; }}
  .brand {{ font-weight:800; letter-spacing:-0.02em; font-size:15px; }}
  .brand span {{ color:var(--accent); }}
  .controls {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  button {{ background:#1e293b; color:var(--text); border:1px solid #334155; padding:6px 12px; border-radius:6px; font-size:12px; font-weight:600; cursor:pointer; }}
  button:hover {{ border-color:var(--accent); }}
  button.active {{ background:#0284c7; border-color:#38bdf8; }}
  main {{ flex:1; display:grid; grid-template-columns:1fr 340px; min-height:0; }}
  .stage {{ position:relative; overflow:auto; display:flex; align-items:center; justify-content:center; padding:24px; background:#090e1a; }}
  .viewport {{ transform-origin:center center; transition:transform 0.12s ease-out; }}
  aside {{ background:var(--panel); border-left:1px solid var(--border); padding:16px; overflow-y:auto; display:flex; flex-direction:column; gap:14px; }}
  .card {{ background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .card h3 {{ margin:0 0 8px; font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }}
  .kv {{ display:grid; grid-template-columns:100px 1fr; gap:6px 8px; font-size:12px; }}
  .kv .k {{ color:var(--muted); }}
  .mono {{ font-family:ui-monospace,Consolas,monospace; font-size:11.5px; word-break:break-word; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:#064e3b; color:#34d399; }}
  .hidden {{ display:none !important; }}
  pre {{ margin:0; max-height:220px; overflow:auto; font-size:10.5px; background:#020617; padding:10px; border-radius:6px; border:1px solid var(--border); color:#cbd5e1; }}
</style>
</head>
<body>
<header>
  <div class="brand">Model<span>Viz</span> · {}</div>
  <div class="controls">
    <button data-style="modern" class="style-btn{}">Modern</button>
    <button data-style="scientific" class="style-btn{}">Scientific</button>
    <button data-style="technical" class="style-btn{}">Technical</button>
    <button id="zoomOut">−</button>
    <button id="zoomReset">100%</button>
    <button id="zoomIn">+</button>
  </div>
</header>
<main>
  <section class="stage">
    <div id="viewport" class="viewport">
      <div id="svg-modern" class="svg-layer{}">{svg_modern}</div>
      <div id="svg-scientific" class="svg-layer{}">{svg_scientific}</div>
      <div id="svg-technical" class="svg-layer{}">{svg_technical}</div>
    </div>
  </section>
  <aside>
    <div class="card">
      <h3>Model Summary</h3>
      <div class="kv">
        <div class="k">Family</div><div>{}</div>
        <div class="k">Nodes</div><div class="mono">{}</div>
        <div class="k">Edges</div><div class="mono">{}</div>
        <div class="k">Parameters</div><div class="mono">{}</div>
        <div class="k">FLOPs</div><div class="mono">{}</div>
        <div class="k">Validation</div><div><span class="badge">{} ({:.0}% verified)</span></div>
      </div>
    </div>
    <div class="card">
      <h3>Node Inspector</h3>
      <div id="inspector" class="mono" style="color:var(--muted)">Click any node in the diagram to inspect its operation, tensor shapes, and parameters.</div>
    </div>
    <div class="card">
      <h3>Reproducible IR (JSON)</h3>
      <pre id="ir-json"></pre>
    </div>
  </aside>
</main>
<script>
const IR = {ir_json};
document.getElementById('ir-json').textContent = JSON.stringify(IR, null, 2);

let zoom = 1.0;
const vp = document.getElementById('viewport');
const zReset = document.getElementById('zoomReset');
function applyZoom() {{
  vp.style.transform = `scale(${{zoom.toFixed(2)}})`;
  zReset.textContent = `${{Math.round(zoom * 100)}}%`;
}}
document.getElementById('zoomIn').onclick = () => {{ zoom = Math.min(3.0, zoom + 0.15); applyZoom(); }};
document.getElementById('zoomOut').onclick = () => {{ zoom = Math.max(0.35, zoom - 0.15); applyZoom(); }};
zReset.onclick = () => {{ zoom = 1.0; applyZoom(); }};

document.querySelectorAll('.style-btn').forEach(btn => {{
  btn.onclick = () => {{
    const s = btn.dataset.style;
    document.querySelectorAll('.style-btn').forEach(b => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.svg-layer').forEach(el => el.classList.toggle('hidden', el.id !== `svg-${{s}}`));
  }};
}});

const nodeMap = new Map(IR.nodes.map(n => [n.id, n]));
const inspector = document.getElementById('inspector');
document.addEventListener('click', (ev) => {{
  const g = ev.target.closest('.mv-node');
  if (!g) return;
  const n = nodeMap.get(g.dataset.nodeId);
  if (!n) return;
  const outs = (n.outputs || []).map(t => `${{t.name}}: ${{t.shape}} (${{t.dtype}})`).join('\n') || '—';
  const ins = (n.inputs || []).map(t => `${{t.name}}: ${{t.shape}} (${{t.dtype}})`).join('\n') || '—';
  inspector.style.color = '#f1f5f9';
  inspector.replaceChildren();
  const grid = document.createElement('div');
  grid.className = 'kv';
  const rows = [
    ['Name', n.name],
    ['ID', n.id],
    ['Op', n.op],
    ['Category', n.category],
    ['Params', `${{n.params.total.toLocaleString()}} (${{n.params.trainable.toLocaleString()}} trainable)`],
    ['Coverage', n.coverage],
    ['Inputs', ins],
    ['Outputs', outs],
  ];
  for (const [label, val] of rows) {{
    const kEl = document.createElement('div');
    kEl.className = 'k';
    kEl.textContent = label;
    const vEl = document.createElement('div');
    vEl.textContent = String(val ?? '—');
    grid.appendChild(kEl);
    grid.appendChild(vEl);
  }}
  inspector.appendChild(grid);
}});
</script>
</body>
</html>
"#,
        xml_escape(&graph.name),
        xml_escape(&graph.name),
        if default_style == VisualStyle::Modern { " active" } else { "" },
        if default_style == VisualStyle::Scientific { " active" } else { "" },
        if default_style == VisualStyle::Technical { " active" } else { "" },
        if default_style == VisualStyle::Modern { "" } else { " hidden" },
        if default_style == VisualStyle::Scientific { "" } else { " hidden" },
        if default_style == VisualStyle::Technical { "" } else { " hidden" },
        xml_escape(graph.family.display_name()),
        summary.node_count,
        summary.edge_count,
        ModelGraph::format_count(summary.total_params),
        if summary.total_flops > 0 {
            ModelGraph::format_count(summary.total_flops)
        } else {
            "—".to_string()
        },
        if report.is_valid { "VALID" } else { "ISSUES" },
        report.verified_coverage_pct,
    );
    html
}
