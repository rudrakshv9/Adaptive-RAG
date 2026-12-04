"""Self-contained interactive HTML5 Canvas graph explorer (monochrome white theme)."""

from __future__ import annotations

import json
from typing import Any

import streamlit.components.v1 as components

from src.ui.config import COLORS, hex_rgba


def build_subgraph_payload(
    focus_id: str,
    nodes_by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    hops: int = 1,
    max_edges: int = 35,
) -> dict[str, Any]:
    """Build a bounded 1-hop or 2-hop neighborhood around `focus_id`."""
    if focus_id not in nodes_by_id:
        return {"focus_id": focus_id, "nodes": [], "edges": []}

    selected_edges: list[dict[str, Any]] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()
    frontier = {focus_id}
    hop_distance: dict[str, int] = {focus_id: 0}

    for depth in range(1, max(1, min(int(hops), 2)) + 1):
        next_frontier: set[str] = set()
        for edge in edges:
            src = edge.get("source")
            tgt = edge.get("target")
            rel = edge.get("relation", "")
            if src not in frontier and tgt not in frontier:
                continue
            key = (str(src), str(rel), str(tgt))
            if key in seen_edge_keys:
                continue
            if src not in nodes_by_id or tgt not in nodes_by_id:
                continue
            seen_edge_keys.add(key)
            selected_edges.append(edge)
            if src not in hop_distance:
                hop_distance[src] = depth
                next_frontier.add(src)
            if tgt not in hop_distance:
                hop_distance[tgt] = depth
                next_frontier.add(tgt)
            if len(selected_edges) >= max_edges:
                break
        frontier = next_frontier
        if len(selected_edges) >= max_edges or not frontier:
            break

    sub_degrees: dict[str, int] = {nid: 0 for nid in hop_distance}
    for edge in selected_edges:
        src = edge.get("source")
        tgt = edge.get("target")
        if src in sub_degrees:
            sub_degrees[src] += 1
        if tgt in sub_degrees:
            sub_degrees[tgt] += 1

    nodes_payload = []
    for nid, hop in hop_distance.items():
        node = nodes_by_id[nid]
        nodes_payload.append({
            "id": nid,
            "label": node.get("name", nid),
            "type": ", ".join(node.get("types", [])) or "ENTITY",
            "mentions": len(node.get("mentions", [])),
            "degree": sub_degrees.get(nid, 0),
            "hop": hop,
            "is_focus": nid == focus_id,
        })

    edges_payload = [
        {
            "source": e.get("source"),
            "target": e.get("target"),
            "relation": e.get("relation", ""),
        }
        for e in selected_edges
    ]
    return {
        "focus_id": focus_id,
        "nodes": nodes_payload,
        "edges": edges_payload,
    }


def render_graph_canvas(payload: dict[str, Any], *, height: int = 520) -> None:
    """Render an interactive monochrome force-directed neighborhood explorer."""
    safe_json = json.dumps(payload).replace("</", "<\\/")
    palette = json.dumps({
        **COLORS,
        "grid_dot": hex_rgba(COLORS["text"], 0.06),
        "edge_default": COLORS["border_strong"],
        "edge_active": COLORS["text"],
        "edge_dim": hex_rgba(COLORS["text"], 0.10),
        "text_dim": COLORS["subtle"],
        "legend_bg": hex_rgba(COLORS["soft_bg"], 0.94),
        "label_halo": hex_rgba(COLORS["background"], 0.92),
    })

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: {COLORS["background"]};
    overflow: hidden;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    user-select: none;
  }}
  #wrap {{
    position: relative;
    width: 100%;
    height: {height}px;
    border: 1px solid {COLORS["border"]};
    border-radius: 12px;
    background: {COLORS["background"]};
    box-sizing: border-box;
    overflow: hidden;
  }}
  canvas {{
    display: block;
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  canvas.hover-node {{ cursor: pointer; }}
  canvas.dragging {{ cursor: grabbing; }}
  #hud {{
    position: absolute;
    top: 12px;
    left: 12px;
    display: flex;
    gap: 6px;
    z-index: 10;
  }}
  .hud-btn {{
    background: {COLORS["background"]};
    color: {COLORS["secondary"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 9999px;
    padding: 4px 11px;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
  }}
  .hud-btn:hover {{
    background: {COLORS["soft_bg"]};
    border-color: {COLORS["text"]};
    color: {COLORS["text"]};
  }}
  .hud-btn.active {{
    background: {COLORS["dark_surface"]};
    border-color: {COLORS["dark_surface"]};
    color: {COLORS["dark_surface_text"]};
  }}
  #legend {{
    position: absolute;
    bottom: 12px;
    left: 12px;
    background: {hex_rgba(COLORS["soft_bg"], 0.94)};
    border: 1px solid {COLORS["border"]};
    border-radius: 9999px;
    padding: 4px 11px;
    font-size: 11px;
    color: {COLORS["muted"]};
    pointer-events: none;
  }}
  #tooltip {{
    position: absolute;
    display: none;
    pointer-events: none;
    background: {COLORS["background"]};
    border: 1px solid {COLORS["border_strong"]};
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 11px;
    line-height: 1.4;
    color: {COLORS["text"]};
    max-width: 260px;
    z-index: 20;
  }}
</style>
</head>
<body>
<div id="wrap">
  <div id="hud">
    <button class="hud-btn" id="zoomIn" title="Zoom in">+</button>
    <button class="hud-btn" id="zoomOut" title="Zoom out">-</button>
    <button class="hud-btn" id="resetView">Reset view</button>
    <button class="hud-btn" id="toggleEdgeLabels">Edge labels</button>
  </div>
  <div id="legend">Hover node for relations · Scroll to zoom · Drag canvas or nodes</div>
  <div id="tooltip"></div>
  <canvas id="graph"></canvas>
</div>
<script>
(function() {{
  const data = {safe_json};
  const colors = {palette};
  const canvas = document.getElementById("graph");
  const ctx = canvas.getContext("2d");
  const tooltip = document.getElementById("tooltip");
  const edgeBtn = document.getElementById("toggleEdgeLabels");

  let dpr = window.devicePixelRatio || 1;
  let width = 800, height = {height};

  function resize() {{
    const rect = canvas.parentElement.getBoundingClientRect();
    width = Math.max(320, rect.width);
    height = {height};
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }}
  resize();
  window.addEventListener("resize", () => {{ resize(); draw(); }});

  const rawEdges = data.edges || [];
  let showAllEdgeLabels = rawEdges.length <= 8;
  if (showAllEdgeLabels) edgeBtn.classList.add("active");

  const nodes = (data.nodes || []).map((n) => {{
    const hop = typeof n.hop === "number" ? n.hop : (n.is_focus ? 0 : 1);
    const deg = n.degree || 1;
    const radius = n.is_focus ? 16 : (hop === 1 ? Math.min(13, 9.5 + deg * 0.45) : 8.5);
    return {{ ...n, hop, x: 0, y: 0, vx: 0, vy: 0, r: radius }};
  }});
  const nodeById = Object.fromEntries(nodes.map(n => [n.id, n]));
  const edges = rawEdges.filter(e => nodeById[e.source] && nodeById[e.target]);

  // Hop-aware radial initialization avoids edge crossings before force settling.
  const hop1 = nodes.filter(n => !n.is_focus && n.hop === 1);
  const hop2 = nodes.filter(n => !n.is_focus && n.hop >= 2);
  const ring1 = 165 + Math.min(95, hop1.length * 6);
  const angleById = {{}};

  hop1.forEach((n, idx) => {{
    const angle = (2 * Math.PI * idx) / Math.max(1, hop1.length);
    angleById[n.id] = angle;
    n.x = Math.cos(angle) * ring1;
    n.y = Math.sin(angle) * ring1;
  }});

  hop2.forEach((n, idx) => {{
    let parentAngle = null;
    for (const e of edges) {{
      if (e.source === n.id && angleById[e.target] !== undefined) {{ parentAngle = angleById[e.target]; break; }}
      if (e.target === n.id && angleById[e.source] !== undefined) {{ parentAngle = angleById[e.source]; break; }}
    }}
    const baseAngle = parentAngle !== null ? parentAngle : (2 * Math.PI * idx) / Math.max(1, hop2.length);
    const jitter = ((idx % 5) - 2) * 0.14;
    const ring2 = ring1 + 115 + (idx % 2) * 32;
    n.x = Math.cos(baseAngle + jitter) * ring2;
    n.y = Math.sin(baseAngle + jitter) * ring2;
  }});

  // Force relaxation + post-settle minimum separation pass to minimize overlap.
  const springTarget = 148 + Math.min(72, nodes.length * 2.5);
  const repulsion = 3600 + Math.min(2400, nodes.length * 60);

  for (let step = 0; step < 220; step++) {{
    for (let i = 0; i < nodes.length; i++) {{
      for (let j = i + 1; j < nodes.length; j++) {{
        const a = nodes[i], b = nodes[j];
        const dx = b.x - a.x, dy = b.y - a.y;
        const dist2 = dx * dx + dy * dy + 0.01;
        const dist = Math.sqrt(dist2);
        const force = repulsion / dist2;
        const fx = (dx / dist) * force, fy = (dy / dist) * force;
        if (!a.is_focus) {{ a.vx -= fx; a.vy -= fy; }}
        if (!b.is_focus) {{ b.vx += fx; b.vy += fy; }}
      }}
    }}
    for (const e of edges) {{
      const a = nodeById[e.source], b = nodeById[e.target];
      const dx = b.x - a.x, dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const desired = (a.is_focus || b.is_focus) ? ring1 * 0.92 : springTarget;
      const k = (dist - desired) * 0.045;
      const fx = (dx / dist) * k, fy = (dy / dist) * k;
      if (!a.is_focus) {{ a.vx += fx; a.vy += fy; }}
      if (!b.is_focus) {{ b.vx -= fx; b.vy -= fy; }}
    }}
    for (const n of nodes) {{
      if (n.is_focus) {{ n.x = 0; n.y = 0; continue; }}
      n.vx = (n.vx - n.x * 0.008) * 0.82;
      n.vy = (n.vy - n.y * 0.008) * 0.82;
      n.x += n.vx;
      n.y += n.vy;
    }}
  }}

  // Collision-avoidance sweeps ensure node circles and labels maintain clear space.
  for (let sweep = 0; sweep < 32; sweep++) {{
    for (let i = 0; i < nodes.length; i++) {{
      for (let j = i + 1; j < nodes.length; j++) {{
        const a = nodes[i], b = nodes[j];
        const minSep = a.r + b.r + 44;
        const dx = b.x - a.x, dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
        if (dist < minSep) {{
          const push = (minSep - dist) * 0.45;
          const px = (dx / dist) * push, py = (dy / dist) * push;
          if (a.is_focus) {{
            b.x += px * 2; b.y += py * 2;
          }} else if (b.is_focus) {{
            a.x -= px * 2; a.y -= py * 2;
          }} else {{
            a.x -= px; a.y -= py;
            b.x += px; b.y += py;
          }}
        }}
      }}
    }}
  }}

  for (const n of nodes) {{
    n.initX = n.x;
    n.initY = n.y;
  }}

  let camX = width / 2, camY = height / 2, scale = 1.0;

  function fitViewport() {{
    if (!nodes.length) {{
      camX = width / 2;
      camY = height / 2;
      scale = 1.0;
      return;
    }}
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodes) {{
      minX = Math.min(minX, n.x - n.r - 48);
      maxX = Math.max(maxX, n.x + n.r + 48);
      minY = Math.min(minY, n.y - n.r - 24);
      maxY = Math.max(maxY, n.y + n.r + 32);
    }}
    const spanX = Math.max(140, maxX - minX);
    const spanY = Math.max(140, maxY - minY);
    const padX = Math.max(80, width - 64);
    const padY = Math.max(80, height - 84);
    scale = Math.min(1.05, Math.max(0.38, Math.min(padX / spanX, padY / spanY)));
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    camX = width / 2 - cx * scale;
    camY = height / 2 - cy * scale + 6;
  }}
  fitViewport();

  let hovered = null, draggedNode = null, panning = false, lastX = 0, lastY = 0;

  function toWorld(sx, sy) {{
    return {{ x: (sx - camX) / scale, y: (sy - camY) / scale }};
  }}

  function zoomAt(sx, sy, factor) {{
    const next = Math.min(3.0, Math.max(0.35, scale * factor));
    camX = sx - (sx - camX) * (next / scale);
    camY = sy - (sy - camY) * (next / scale);
    scale = next;
    draw();
  }}

  function pickNode(wx, wy) {{
    for (let i = nodes.length - 1; i >= 0; i--) {{
      const n = nodes[i];
      const dx = wx - n.x, dy = wy - n.y;
      if (dx * dx + dy * dy <= (n.r + 6) * (n.r + 6)) return n;
    }}
    return null;
  }}

  function drawPill(text, x, y, strokeColor, textColor, bgColor) {{
    ctx.font = "500 9px ui-monospace, SFMono-Regular, Menlo, monospace";
    const tw = ctx.measureText(text).width;
    const pw = tw + 10, ph = 14;
    const rx = x - pw / 2, ry = y - ph / 2;
    ctx.beginPath();
    ctx.roundRect(rx, ry, pw, ph, 7);
    ctx.fillStyle = bgColor;
    ctx.fill();
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = strokeColor;
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = textColor;
    ctx.fillText(text, x, y + 0.5);
    ctx.textBaseline = "alphabetic";
  }}

  function draw() {{
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = colors.grid_dot;
    const grid = 28 * scale;
    if (grid >= 12) {{
      const ox = ((camX % grid) + grid) % grid;
      const oy = ((camY % grid) + grid) % grid;
      for (let gx = ox; gx < width; gx += grid) {{
        for (let gy = oy; gy < height; gy += grid) {{
          ctx.fillRect(gx, gy, 1.2, 1.2);
        }}
      }}
    }}

    ctx.save();
    ctx.translate(camX, camY);
    ctx.scale(scale, scale);

    const pairCount = {{}};
    for (const e of edges) {{
      const key = e.source < e.target ? e.source + "|" + e.target : e.target + "|" + e.source;
      pairCount[key] = (pairCount[key] || 0) + 1;
    }}
    const pairIdx = {{}};
    const pendingEdgePills = [];

    for (const e of edges) {{
      const a = nodeById[e.source], b = nodeById[e.target];
      const isActive = hovered && (hovered.id === a.id || hovered.id === b.id);
      const dimmed = hovered && !isActive;

      const key = e.source < e.target ? e.source + "|" + e.target : e.target + "|" + e.source;
      const total = pairCount[key];
      const idx = pairIdx[key] || 0;
      pairIdx[key] = idx + 1;
      const offset = total > 1 ? (idx - (total - 1) / 2) * 26 : 0;

      const dx = b.x - a.x, dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const nx = -dy / dist, ny = dx / dist;
      const cx = (a.x + b.x) / 2 + nx * offset;
      const cy = (a.y + b.y) / 2 + ny * offset;

      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      if (offset === 0) {{
        ctx.lineTo(b.x, b.y);
      }} else {{
        ctx.quadraticCurveTo(cx, cy, b.x, b.y);
      }}
      ctx.strokeStyle = isActive ? colors.edge_active : (dimmed ? colors.edge_dim : colors.edge_default);
      ctx.lineWidth = isActive ? 1.8 : 1.1;
      ctx.stroke();

      // Directional arrowhead right outside target node border
      const t = 0.85;
      const ax = offset === 0 ? a.x + dx * 0.5 : (1 - t) * (1 - t) * a.x + 2 * (1 - t) * t * cx + t * t * b.x;
      const ay = offset === 0 ? a.y + dy * 0.5 : (1 - t) * (1 - t) * a.y + 2 * (1 - t) * t * cy + t * t * b.y;
      const ang = Math.atan2(b.y - ay, b.x - ax);
      const tipX = b.x - Math.cos(ang) * (b.r + 3.5);
      const tipY = b.y - Math.sin(ang) * (b.r + 3.5);
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(tipX - Math.cos(ang - 0.36) * 7.5, tipY - Math.sin(ang - 0.36) * 7.5);
      ctx.lineTo(tipX - Math.cos(ang + 0.36) * 7.5, tipY - Math.sin(ang + 0.36) * 7.5);
      ctx.closePath();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.fill();

      if (showAllEdgeLabels || isActive) {{
        const lx = offset === 0 ? (a.x + b.x) / 2 : 0.25 * a.x + 0.5 * cx + 0.25 * b.x;
        const ly = offset === 0 ? (a.y + b.y) / 2 : 0.25 * a.y + 0.5 * cy + 0.25 * b.y;
        pendingEdgePills.push({{ text: e.relation, x: lx, y: ly, isActive, dimmed }});
      }}
    }}

    for (const pill of pendingEdgePills) {{
      if (pill.dimmed) continue;
      drawPill(
        pill.text,
        pill.x,
        pill.y,
        pill.isActive ? colors.text : colors.border,
        pill.isActive ? colors.text : colors.muted,
        colors.background
      );
    }}

    // Draw outer nodes first, then hop-1, then focus node on top
    const orderedNodes = [...nodes].sort((a, b) => b.hop - a.hop);
    for (const n of orderedNodes) {{
      const isHovered = hovered && hovered.id === n.id;
      const connected = hovered && edges.some(e => (e.source === hovered.id && e.target === n.id) || (e.target === hovered.id && e.source === n.id));
      const dimmed = hovered && !isHovered && !connected;

      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = n.is_focus ? colors.dark_surface : (isHovered ? colors.input_bg : (n.hop >= 2 ? colors.soft_bg : colors.background));
      ctx.fill();

      if (n.is_focus) {{
        ctx.lineWidth = 2.0;
        ctx.strokeStyle = colors.text;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r - 2.5, 0, Math.PI * 2);
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = colors.background;
        ctx.stroke();
      }} else {{
        ctx.lineWidth = isHovered || connected ? 1.8 : (n.hop === 1 ? 1.3 : 1.0);
        ctx.strokeStyle = isHovered || connected ? colors.text : (dimmed ? colors.border : (n.hop === 1 ? colors.secondary : colors.border_strong));
        ctx.stroke();
      }}

      const shortLabel = n.label.length > 26 ? n.label.slice(0, 24) + "…" : n.label;
      ctx.font = (n.is_focus ? "600 11.5px " : (n.hop === 1 ? "500 10.5px " : "400 9.5px ")) + "ui-sans-serif, -apple-system, sans-serif";
      ctx.textAlign = "center";
      const tw = ctx.measureText(shortLabel).width;
      ctx.beginPath();
      ctx.roundRect(n.x - tw / 2 - 5, n.y + n.r + 4, tw + 10, 15, 7);
      ctx.fillStyle = colors.label_halo;
      ctx.fill();
      ctx.fillStyle = dimmed ? colors.text_dim : (n.is_focus || isHovered ? colors.text : (n.hop === 1 ? colors.text : colors.muted));
      ctx.fillText(shortLabel, n.x, n.y + n.r + 15);
    }}

    ctx.restore();
  }}

  canvas.addEventListener("mousedown", (ev) => {{
    const rect = canvas.getBoundingClientRect();
    const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
    const w = toWorld(sx, sy);
    const hit = pickNode(w.x, w.y);
    if (hit) {{
      draggedNode = hit;
    }} else {{
      panning = true;
      canvas.classList.add("dragging");
    }}
    lastX = sx; lastY = sy;
  }});

  window.addEventListener("mousemove", (ev) => {{
    const rect = canvas.getBoundingClientRect();
    const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
    if (draggedNode) {{
      draggedNode.x += (sx - lastX) / scale;
      draggedNode.y += (sy - lastY) / scale;
      lastX = sx; lastY = sy;
      draw();
      return;
    }}
    if (panning) {{
      camX += sx - lastX;
      camY += sy - lastY;
      lastX = sx; lastY = sy;
      draw();
      return;
    }}
    if (sx >= 0 && sy >= 0 && sx <= width && sy <= height) {{
      const w = toWorld(sx, sy);
      const hit = pickNode(w.x, w.y);
      canvas.classList.toggle("hover-node", Boolean(hit));
      if (hit !== hovered) {{
        hovered = hit;
        draw();
      }}
      if (hit) {{
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(width - 210, sx + 14) + "px";
        tooltip.style.top = Math.max(10, sy - 10) + "px";
        tooltip.innerHTML =
          "<strong>" + hit.label.replace(/</g, "&lt;") + "</strong>" +
          "<br/><span style='color:" + colors.muted + "'>" + hit.type + " · " + hit.degree + " edges · " + hit.mentions + " mentions</span>";
      }} else {{
        tooltip.style.display = "none";
      }}
    }}
  }});

  window.addEventListener("mouseup", () => {{
    draggedNode = null;
    panning = false;
    canvas.classList.remove("dragging");
  }});

  canvas.addEventListener("wheel", (ev) => {{
    ev.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const sx = ev.clientX - rect.left, sy = ev.clientY - rect.top;
    zoomAt(sx, sy, ev.deltaY < 0 ? 1.12 : 0.89);
  }}, {{ passive: false }});

  document.getElementById("zoomIn").onclick = () => zoomAt(width / 2, height / 2, 1.2);
  document.getElementById("zoomOut").onclick = () => zoomAt(width / 2, height / 2, 0.82);
  document.getElementById("resetView").onclick = () => {{
    for (const n of nodes) {{
      n.x = n.initX;
      n.y = n.initY;
    }}
    fitViewport();
    draw();
  }};
  edgeBtn.onclick = () => {{
    showAllEdgeLabels = !showAllEdgeLabels;
    edgeBtn.classList.toggle("active", showAllEdgeLabels);
    draw();
  }};

  draw();
}})();
</script>
</body>
</html>"""
    components.html(html_doc, height=height + 6, scrolling=False)
