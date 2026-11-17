# anywidget patterns for interactive lessons

Templates for common lesson widgets. Copy one, then adapt the drawing and the
traits. All templates use plain SVG and DOM, with no external JS dependencies, so they
work offline and need no bundling.

## Contents
1. Integration basics (read first)
2. Template A: draggable points on an SVG canvas
3. Template B: paint-a-shape (bar painter with presets)
4. Template C: animated simulation (play/pause/step/reset)
5. Template D: algorithm stepper
6. Template E: predict-then-reveal
7. Common pitfalls

---

## 1. Integration basics

```python
class MyWidget(anywidget.AnyWidget):
    _esm = r"""
function render({ model, el }) {
  // build DOM inside `el`; read with model.get, write with model.set + model.save_changes
  model.on("change:points", draw);   // redraw when Python (or JS) changes a trait
  draw();
  return () => {};                    // optional cleanup (clear intervals!)
}
export default { render };
"""
    points = traitlets.List(traitlets.Float()).tag(sync=True)
```

```python
w = mo.ui.anywidget(MyWidget(points=[1.0, 2.0]))   # cell 1: display
w                                                   
```
```python
xs = np.array(w.value["points"])                    # cell 2: reacts on save_changes()
```

- `w.value` is a **dict of all synced traits**.
- Python → JS: set the trait from another cell via scratchpad (`w.widget.points = [...]`) or
  re-create the widget. JS → Python: only after `model.save_changes()`.
- Put the class in its own cell (it is a public name) and the instance in another cell. Then
  editing the instance's arguments doesn't redefine the class.
- Use `r"""..."""` for `_esm` so backslashes and `${}` survive. Never use Python f-strings for JS.
- When generating cells from a Python build script, store the cell code in `'''...'''` and the
  JS in `r"""..."""` inside it. Also prefix the outer string with `r` if the JS contains `\`.

### SVG helpers (reuse in every template)

```js
const NS = "http://www.w3.org/2000/svg";
const svg = document.createElementNS(NS, "svg");
svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
el.appendChild(svg);
const mk = (tag, attrs, parent = svg) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent.appendChild(e); return e;
};
// screen -> svg coords (correct under CSS scaling)
const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
  return p.matrixTransform(svg.getScreenCTM().inverse()); };
```

Data ↔ pixel scales: `sx = v => PAD + (v - XMIN) / (XMAX - XMIN) * (W - 2*PAD)`, and its inverse.

---

## 2. Template A: draggable points

Use for: balance and center of mass, vectors, regression points, decision boundaries, and moving a pivot or median.

```js
function render({ model, el }) {
  const W = 640, H = 220, PAD = 30, XMIN = -10, XMAX = 10, Y0 = 150;
  /* ...SVG helpers... */
  const sx = v => PAD + (v - XMIN) / (XMAX - XMIN) * (W - 2 * PAD);
  const inv = px => XMIN + (px - PAD) / (W - 2 * PAD) * (XMAX - XMIN);
  let drag = -1;
  function draw() {
    const xs = model.get("values");
    svg.innerHTML = "";
    mk("line", { x1: sx(XMIN), x2: sx(XMAX), y1: Y0, y2: Y0, stroke: "#555", "stroke-width": 4 });
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;       // instant JS feedback
    mk("polygon", { points: `${sx(mean)},${Y0+2} ${sx(mean)-14},${Y0+34} ${sx(mean)+14},${Y0+34}`, fill: "#e4572e" });
    xs.forEach((v, i) => {
      const c = mk("circle", { cx: sx(v), cy: Y0 - 14, r: 11, fill: "#6c5b7b", stroke: "#fff", "stroke-width": 2 });
      c.style.cursor = "grab";
      c.addEventListener("pointerdown", e => { drag = i; svg.setPointerCapture(e.pointerId); });
      c.addEventListener("dblclick", e => { e.stopPropagation();           // remove point
        const a = [...model.get("values")]; if (a.length > 2) { a.splice(i, 1); model.set("values", a); model.save_changes(); } });
    });
  }
  svg.addEventListener("dblclick", e => {                             // add point
    model.set("values", [...model.get("values"), Math.round(inv(toSvg(e).x) * 2) / 2]); model.save_changes(); });
  svg.addEventListener("pointermove", e => {
    if (drag < 0) return;
    const a = [...model.get("values")];
    a[drag] = Math.max(XMIN, Math.min(XMAX, Math.round(inv(toSvg(e).x) * 2) / 2));  // snap 0.5
    model.set("values", a);                                           // local only, no save
  });
  const stop = () => { if (drag >= 0) { drag = -1; model.save_changes(); } };   // sync once
  svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
  model.on("change:values", draw); draw();
}
export default { render };
```

For a 2D variant, store `traitlets.List(traitlets.List(traitlets.Float()))` of `[x, y]` pairs and scale both axes.

---

## 3. Template B: paint-a-shape

Use for: drawing a distribution, a signal, or a loss curve; any "draw the input, see the output" lesson.

Key parts: a row of preset buttons, pointerdown/move painting that sets the height from the pointer's y, and
`save_changes()` on pointer-up.

```js
const presets = {
  "Uniform": (k, n) => 1,
  "Bell": (k, n) => Math.exp(-0.5 * ((k - n/2) / (n/7)) ** 2),
  "Right-skewed": (k, n) => Math.pow(k + .5, 1.5) * Math.exp(-(k + .5) / (n/8)),
  "Bimodal": (k, n) => Math.exp(-0.5*((k-n/4)/(n/12))**2) + Math.exp(-0.5*((k-3*n/4)/(n/12))**2),
  "Clear": () => 0,
};
for (const name in presets) {
  const b = document.createElement("button"); b.textContent = name;
  b.onclick = () => { const n = model.get("weights").length;
    const w = Array.from({ length: n }, (_, k) => presets[name](k, n));
    const m = Math.max(...w, 1e-9); model.set("weights", w.map(v => v / m)); model.save_changes(); };
  toolbar.appendChild(b);
}
function paint(evt) {
  const p = toSvg(evt), n = model.get("weights").length, bw = (W - PADL) / n;
  const k = Math.floor((p.x - PADL) / bw); if (k < 0 || k >= n) return;
  const w = [...model.get("weights")];
  w[k] = Math.max(0, Math.min(1, (TOP + plotH - p.y) / plotH));
  model.set("weights", w);
}
svg.addEventListener("pointerdown", e => { painting = true; svg.setPointerCapture(e.pointerId); paint(e); });
svg.addEventListener("pointermove", e => painting && paint(e));
svg.addEventListener("pointerup", () => { painting = false; model.save_changes(); });
```

Overlay the cheap stats in JS (a mean line and a ±σ band). Compute the full stats in Python.

---

## 4. Template C: animated simulation

Use for: coin flips, random walks, Monte Carlo, diffusion, queueing, and gradient-descent trajectories.

Run the animation in JS (60 fps without the kernel in the loop). Periodically push a **summary** to Python
(counts or history), not every frame.

```js
function render({ model, el }) {
  let timer = null, state = { n: 0, heads: 0, path: [] };
  const ctl = document.createElement("div"); el.appendChild(ctl);
  const btn = (label, fn) => { const b = document.createElement("button"); b.textContent = label; b.onclick = fn; ctl.appendChild(b); return b; };
  const canvas = document.createElement("canvas"); canvas.width = 640; canvas.height = 220; el.appendChild(canvas);
  const ctx = canvas.getContext("2d");
  function step() {
    const p = model.get("p");
    state.n++; if (Math.random() < p) state.heads++;
    state.path.push(state.heads / state.n);
    draw();
    if (state.n % 25 === 0) { model.set("history", state.path.slice(-2000)); model.save_changes(); }
  }
  function draw() {
    ctx.clearRect(0, 0, 640, 220);
    ctx.strokeStyle = "#e4572e"; ctx.setLineDash([5, 4]);           // true value
    const yp = 210 - model.get("p") * 200; ctx.beginPath(); ctx.moveTo(0, yp); ctx.lineTo(640, yp); ctx.stroke();
    ctx.setLineDash([]); ctx.strokeStyle = "#6c5b7b"; ctx.beginPath();
    state.path.forEach((v, i) => { const x = i / Math.max(state.path.length - 1, 1) * 640, y = 210 - v * 200;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
  }
  const play = btn("▶ play", () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; }
                                     else { timer = setInterval(step, 1000 / model.get("speed")); play.textContent = "⏸ pause"; } });
  btn("step", step);
  btn("↺ reset", () => { state = { n: 0, heads: 0, path: [] }; draw(); model.set("history", []); model.save_changes(); });
  model.on("change:p", draw); draw();
  return () => clearInterval(timer);                                  // cleanup on re-render
}
export default { render };
```
Traits: `p = traitlets.Float(0.5)`, `speed = traitlets.Int(30)`, `history = traitlets.List(traitlets.Float())`.
Drive `p` from a `mo.ui.slider` by passing it in when you construct the widget. Alternatively, make it an in-widget `<input type=range>`.

---

## 5. Template D: algorithm stepper

Use for: sorting, graph search, k-means, backprop, matrix row reduction, and dynamic programming tables.

Compute **all states in Python** (the correctness lives there) and pass them as a list. JS only renders
`states[i]`, with prev/next/play controls and highlighting.

```python
class Stepper(anywidget.AnyWidget):
    _esm = r"""
function render({ model, el }) {
  const view = document.createElement("div"), ctl = document.createElement("div"), cap = document.createElement("div");
  el.append(ctl, view, cap);
  const go = d => { const n = model.get("states").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
  for (const [t, d] of [["⏮", -1e9], ["◀", -1], ["▶", 1], ["⏭", 1e9]]) { const b = document.createElement("button"); b.textContent = t; b.onclick = () => go(d); ctl.appendChild(b); }
  function draw() {
    const s = model.get("states")[model.get("i")];
    view.innerHTML = s.array.map((v, j) =>
      `<span style="display:inline-block;width:34px;margin:2px;text-align:center;padding:6px 0;border-radius:6px;
        background:${s.highlight.includes(j) ? "#f18f01" : "#e9e4f0"}">${v}</span>`).join("");
    cap.innerHTML = `<b>step ${model.get("i")}/${model.get("states").length - 1}</b>: ${s.caption}`;
  }
  model.on("change:i", draw); model.on("change:states", draw); draw();
}
export default { render };
"""
    states = traitlets.List(traitlets.Dict()).tag(sync=True)   # [{"array": [...], "highlight": [j], "caption": "..."}]
    i = traitlets.Int(0).tag(sync=True)
```

Downstream Python cells can read `stepper.value["i"]` and show the matching code line, invariant, or loss value.

---

## 6. Template E: predict-then-reveal

Learners remember more when they commit to a guess first. This needs no custom widget:

```python
guess = mo.ui.slider(-3, 3, step=0.1, label="Your guess for the skewness")
lock = mo.ui.run_button(label="Lock in guess")
mo.hstack([guess, lock])
```
```python
mo.stop(not lock.value, mo.md("_Make your guess, then lock it in to see the answer._"))
_err = abs(guess.value - true_skew)
mo.vstack([chart, mo.md(f"True: **{true_skew:.2f}**, your guess was off by {_err:.2f} {'🎯' if _err < .3 else ''}")])
```

For a guess placed *on a plot*, use Template A with a single draggable marker plus a "reveal" trait.

---

## 7. Common pitfalls

- **Lag while dragging**: you are calling `save_changes()` in pointermove. Move it to pointerup.
- **The widget doesn't update when Python changes a trait**: you forgot `model.on("change:<trait>", draw)`.
- **Intervals keep running after a re-run**: return a cleanup function from `render`.
- **Coordinates are off when the notebook is resized**: use `getScreenCTM().inverse()`, not `offsetX`.
- **`Multiply-defined names`**: two cells assign the same public name (often loop variables such as `i`,
  `k`, `name`). Prefix them with `_`.
- **Altair `width="container"` inside `vconcat`/`facet`**: this collapses the chart. Use fixed pixel widths there.
- **Random data changes every run**: seed with `np.random.default_rng(<seed>)`, except where re-rolling
  *is* the lesson (then add a button that re-rolls).
- **Too much data shipped to the browser**: altair embeds the data. Aggregate (histogram in numpy) before
  charting anything above ~5k rows.
- **Dark mode**: avoid hard-coded white backgrounds. Use light, semi-transparent fills, or `currentColor` for text.
