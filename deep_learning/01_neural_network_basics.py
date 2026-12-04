# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "traitlets",
# ]
# requires-python = ">=3.12"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import altair as alt
    import anywidget
    import traitlets

    return alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md(
                "# Neural networks are squiggle-fitting machines: an explorable lesson"
            ),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/CqOfi41LfDw" title="The Essential Main Ideas of Neural Networks" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on three StatQuest videos by Josh Starmer:
    [*Happy Halloween (Neural Networks Are Not Scary)*](https://youtu.be/zxagGtF9MeU),
    [*The Essential Main Ideas of Neural Networks*](https://youtu.be/CqOfi41LfDw) and
    [*Neural Networks Pt. 3: ReLU In Action!!!*](https://youtu.be/68BZ5f7P94E).

    A neural network fits a **squiggle** (or a bent shape) to data. It takes identical activation functions,
    and its weights and biases slice, flip, stretch and shift them. Then it adds the new shapes together.
    This is notebook 1 of the `deep_learning/` series. Next: `02_chain_rule_and_gradient_descent.py`, which shows how the parameters are found.

    **Color language used throughout:** <span style="color:#6c5b7b">**purple = observed data**</span> ·
    <span style="color:#2E86AB">**blue = top hidden node**</span> ·
    <span style="color:#F18F01">**orange = bottom hidden node**</span> ·
    <span style="color:#2a9d3f">**green = the squiggle (network output)**</span> ·
    <span style="color:#e4572e">**red = the part of the activation function that is used**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "data": "#6c5b7b",
        "top": "#2E86AB",
        "bottom": "#F18F01",
        "out": "#2a9d3f",
        "box": "#e4572e",
    }

    ACTIVATIONS = {
        "softplus": lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0),
        "relu": lambda x: np.maximum(x, 0),
        "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    }

    # The video's fitted parameters. ReLU bottom-node values are reconstructed (see section 4).
    PRESETS = {
        "softplus (Part 1)": {
            "w1": -34.4,
            "b1": 2.14,
            "w2": -2.52,
            "b2": 1.29,
            "w3": -1.3,
            "w4": 2.28,
            "b3": -0.58,
            "act": "softplus",
            "out_act": "none",
        },
        "ReLU (Pt. 3)": {
            "w1": 1.70,
            "b1": -0.85,
            "w2": 12.6,
            "b2": 0.0,
            "w3": -40.8,
            "w4": 2.70,
            "b3": -16.0,
            "act": "relu",
            "out_act": "relu",
        },
    }

    DOSE = np.array([0.0, 0.5, 1.0])
    EFFECT = np.array([0.0, 1.0, 0.0])

    def network(dosage, w1, b1, w2, b2, w3, w4, b3, act="softplus", out_act="none"):
        """One input, two hidden nodes, one output. Returns every intermediate value."""
        f = ACTIVATIONS[act]
        d = np.asarray(dosage, float)
        x_top, x_bot = w1 * d + b1, w2 * d + b2
        y_top, y_bot = f(x_top), f(x_bot)
        s = w3 * y_top + w4 * y_bot + b3
        out = np.maximum(s, 0) if out_act == "relu" else s
        return {
            "x_top": x_top,
            "x_bot": x_bot,
            "y_top": y_top,
            "y_bot": y_bot,
            "sum": s,
            "out": out,
        }

    return ACTIVATIONS, COLORS, DOSE, EFFECT, PRESETS, network


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The problem: a drug that works only at a medium dosage

    A drug is tested on three groups. Dosages go from **0 (low)** to **1 (high)**.
    Low and high dosages are not effective (effectiveness 0). The medium dosage is effective (effectiveness 1).

    A straight line cannot fit these data. Move the line below: whatever the slope and intercept, the line can be correct for at most two of the three dosages.
    """)
    return


@app.cell
def line_controls(mo):
    line_slope = mo.ui.slider(
        -3, 3, step=0.1, value=0.0, label="slope", show_value=True
    )
    line_icpt = mo.ui.slider(
        -1, 2, step=0.05, value=0.35, label="intercept", show_value=True
    )
    mo.hstack([line_slope, line_icpt], justify="start")
    return line_icpt, line_slope


@app.cell
def line_chart(COLORS, DOSE, EFFECT, alt, line_icpt, line_slope, mo, np, pd):
    _d = np.linspace(0, 1, 50)
    _pred = line_slope.value * DOSE + line_icpt.value
    _ssr = float(((EFFECT - _pred) ** 2).sum())
    _hits = int((np.abs(EFFECT - _pred) < 0.25).sum())
    _chart = (
        alt.Chart(
            pd.DataFrame({"dosage": _d, "y": line_slope.value * _d + line_icpt.value})
        )
        .mark_line(color="#888", strokeWidth=3)
        .encode(
            x="dosage:Q",
            y=alt.Y(
                "y:Q",
                scale=alt.Scale(domain=[-0.5, 1.5], clamp=True),
                title="effectiveness",
            ),
        )
        + alt.Chart(pd.DataFrame({"dosage": DOSE, "y": EFFECT}))
        .mark_circle(size=200, color=COLORS["data"], opacity=1)
        .encode(x="dosage:Q", y="y:Q")
    ).properties(width="container", height=220)
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Sum of squared residuals: **{_ssr:.2f}** · dosages predicted within ±0.25: **{_hits} / 3**. "
                "The best straight line (slope 0, intercept 1/3) still has SSR = 0.67."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Inside the network: weights, biases and activation functions

    The network in the video has **one input node** (dosage), **one hidden layer with two nodes**, and **one output node** (predicted effectiveness).
    Each connection into the hidden layer **multiplies** the dosage by a **weight** and **adds** a **bias**. The result is an **x-axis coordinate** for the activation function:

    $$x_\text{top} = -34.4 \times \text{dosage} + 2.14, \qquad x_\text{bottom} = -2.52 \times \text{dosage} + 1.29$$

    The node then plugs that coordinate into its **activation function**. The video uses **softplus**:

    $$\text{softplus}(x) = \log(1 + e^x) \quad (\log = \text{natural log})$$

    The two outputs are scaled by the next weights (−1.3 and 2.28), added together, and shifted by the final bias (−0.58):

    $$\text{squiggle} = -1.3\,\text{softplus}(x_\text{top}) + 2.28\,\text{softplus}(x_\text{bottom}) - 0.58$$

    **Predict first.** What is the output for dosage = 0.5? Make a guess, then lock it in.
    """)
    return


@app.cell
def guess_controls(mo):
    guess = mo.ui.slider(
        -1, 3, step=0.05, value=0.0, label="your guess for dosage 0.5", show_value=True
    )
    lock = mo.ui.run_button(label="Lock in guess")
    mo.hstack([guess, lock], justify="start")
    return guess, lock


@app.cell
def guess_reveal(PRESETS, guess, lock, mo, network):
    mo.stop(not lock.value, mo.md("_Make a guess, then lock it in to see the answer._"))
    _r = network(0.5, **PRESETS["softplus (Part 1)"])
    _err = abs(guess.value - float(_r["out"]))
    mo.md(
        f"""The network says **{float(_r["out"]):.2f}** (the video: 1.03). Your guess was off by **{_err:.2f}** {"🎯" if _err < 0.15 else ""}.

    How it comes out: top node $x = -34.4 \\times 0.5 + 2.14 = {float(_r["x_top"]):.2f}$, softplus ≈ **{float(_r["y_top"]):.4f}** (the top node is switched off).
    Bottom node $x = -2.52 \\times 0.5 + 1.29 = {float(_r["x_bot"]):.2f}$, softplus = **{float(_r["y_bot"]):.3f}**.
    Output $= -1.3 \\times {float(_r["y_top"]):.4f} + 2.28 \\times {float(_r["y_bot"]):.3f} - 0.58 = {float(_r["out"]):.2f}$.
    Because 1.03 is closer to 1 than to 0, a dosage of 0.5 is predicted to be **effective**."""
    )
    return


@app.cell
def builder_class(anywidget, traitlets):
    class SquiggleBuilder(anywidget.AnyWidget):
        """Four linked panels: activation function → hidden node curves → scaled curves → summed squiggle."""

        _esm = r"""
    function render({ model, el }) {
      const C = { data: "#6c5b7b", top: "#2E86AB", bot: "#F18F01", out: "#2a9d3f", box: "#e4572e" };
      const ACT = {
        softplus: x => Math.log1p(Math.exp(-Math.abs(x))) + Math.max(x, 0),
        relu: x => Math.max(x, 0),
        sigmoid: x => 1 / (1 + Math.exp(-x)),
      };
      const PRE = {
        "softplus (Part 1)": { w1: -34.4, b1: 2.14, w2: -2.52, b2: 1.29, w3: -1.3, w4: 2.28, b3: -0.58, act: "softplus", out_act: "none" },
        "ReLU (Pt. 3)": { w1: 1.70, b1: -0.85, w2: 12.6, b2: 0.0, w3: -40.8, w4: 2.70, b3: -16.0, act: "relu", out_act: "relu" },
      };
      const SL = [
        ["w1", "w₁ (dosage → top)", -50, 50, 0.01, C.top], ["b1", "b₁ (top bias)", -20, 20, 0.01, C.top],
        ["w2", "w₂ (dosage → bottom)", -50, 50, 0.01, C.bot], ["b2", "b₂ (bottom bias)", -20, 20, 0.01, C.bot],
        ["w3", "w₃ (top → output)", -50, 50, 0.01, C.top], ["w4", "w₄ (bottom → output)", -50, 50, 0.01, C.bot],
        ["b3", "b₃ (final bias)", -20, 20, 0.01, C.out],
      ];
      el.style.font = "13px sans-serif";
      const bar = document.createElement("div"); bar.style.marginBottom = "6px"; el.appendChild(bar);
      const mkSel = (label, trait, opts) => {
        const l = document.createElement("label"); l.textContent = label + " "; l.style.marginRight = "12px";
        const s = document.createElement("select");
        opts.forEach(o => { const op = document.createElement("option"); op.value = o; op.textContent = o; s.appendChild(op); });
        s.onchange = () => { model.set(trait, s.value); model.save_changes(); draw(); };
        l.appendChild(s); bar.appendChild(l); return s;
      };
      const actSel = mkSel("hidden activation", "act", ["softplus", "relu", "sigmoid"]);
      const outSel = mkSel("output activation", "out_act", ["none", "relu"]);
      for (const name in PRE) {
        const b = document.createElement("button"); b.textContent = "preset: " + name; b.style.marginRight = "6px";
        b.onclick = () => { for (const k in PRE[name]) model.set(k, PRE[name][k]); model.save_changes(); draw(); };
        bar.appendChild(b);
      }
      const grid = document.createElement("div");
      Object.assign(grid.style, { display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(230px, 1fr))", gap: "2px 16px", marginBottom: "6px" });
      el.appendChild(grid);
      const inputs = {};
      SL.forEach(([k, lab, lo, hi, st, col]) => {
        const row = document.createElement("div");
        const t = document.createElement("div"); t.style.color = col; row.appendChild(t);
        const r = document.createElement("input"); Object.assign(r, { type: "range", min: lo, max: hi, step: st }); r.style.width = "100%";
        r.oninput = () => { model.set(k, +r.value); draw(); };
        r.onchange = () => model.save_changes();
        row.appendChild(r); grid.appendChild(row); inputs[k] = [r, t, lab];
      });
      const NS = "http://www.w3.org/2000/svg", W = 700, H = 470;
      const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); svg.appendChild(e); return e; };
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const N = 201, D = Array.from({ length: N }, (_, i) => i / (N - 1));
      const nice = v => Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2);
      // one panel: x/y domains, list of series {xs, ys, color, width, dash}
      function panel(px, py, pw, ph, xd, yd, title, series, extra) {
        const sx = v => px + (v - xd[0]) / (xd[1] - xd[0]) * pw;
        const sy = v => py + ph - (Math.max(yd[0], Math.min(yd[1], v)) - yd[0]) / (yd[1] - yd[0]) * ph;
        mk("rect", { x: px, y: py, width: pw, height: ph, fill: "rgba(128,128,128,0.06)", stroke: "rgba(128,128,128,0.4)" });
        if (yd[0] < 0 && yd[1] > 0) mk("line", { x1: px, x2: px + pw, y1: sy(0), y2: sy(0), stroke: "rgba(128,128,128,0.5)" });
        if (xd[0] < 0 && xd[1] > 0) mk("line", { x1: sx(0), x2: sx(0), y1: py, y2: py + ph, stroke: "rgba(128,128,128,0.5)" });
        mk("text", { x: px, y: py - 6, "font-size": 12, "font-weight": "bold", fill: "currentColor" }).textContent = title;
        [[xd[0], "start"], [xd[1], "end"]].forEach(([v, a]) => mk("text", { x: sx(v), y: py + ph + 13, "text-anchor": a, "font-size": 10, fill: "currentColor" }).textContent = nice(v));
        [yd[0], yd[1]].forEach(v => mk("text", { x: px - 3, y: sy(v) + 4, "text-anchor": "end", "font-size": 10, fill: "currentColor" }).textContent = nice(v));
        if (extra) extra(sx, sy);
        series.forEach(s => mk("polyline", { points: s.xs.map((x, i) => `${sx(x)},${sy(s.ys[i])}`).join(" "), fill: "none",
          stroke: s.color, "stroke-width": s.width || 2.5, "stroke-dasharray": s.dash || "", opacity: s.op || 1 }));
        return [sx, sy];
      }
      const yDom = (arrs, lo, hi) => {
        let a = Math.min(...arrs.flat()), b = Math.max(...arrs.flat());
        a = Math.max(a, lo); b = Math.min(b, hi); if (b - a < 1e-6) { a -= 0.5; b += 0.5; }
        const p = (b - a) * 0.08; return [a - p, b + p];
      };
      let drag = false, P4 = null;
      function draw() {
        const g = k => model.get(k), f = ACT[g("act")];
        actSel.value = g("act"); outSel.value = g("out_act");
        for (const k in inputs) { const [r, t, lab] = inputs[k]; r.value = g(k); t.textContent = `${lab} = ${g(k).toFixed(2)}`; }
        const xt = D.map(d => g("w1") * d + g("b1")), xb = D.map(d => g("w2") * d + g("b2"));
        const yt = xt.map(f), yb = xb.map(f);
        const st = yt.map(v => g("w3") * v), sb = yb.map(v => g("w4") * v);
        const sum = st.map((v, i) => v + sb[i] + g("b3"));
        const out = g("out_act") === "relu" ? sum.map(v => Math.max(v, 0)) : sum;
        svg.innerHTML = "";
        // (1) the activation function with the used x-ranges
        const ranges = [[Math.min(xt[0], xt[N - 1]), Math.max(xt[0], xt[N - 1])], [Math.min(xb[0], xb[N - 1]), Math.max(xb[0], xb[N - 1])]];
        const xlo = Math.min(-4, ...ranges.map(r => r[0])) - 0.5, xhi = Math.max(4, ...ranges.map(r => r[1])) + 0.5;
        const AX = Array.from({ length: 300 }, (_, i) => xlo + i * (xhi - xlo) / 299), AY = AX.map(f);
        panel(50, 24, 270, 170, [xlo, xhi], yDom([AY], -1, 10), "① activation function " + g("act") + "(x)", [{ xs: AX, ys: AY, color: "#888" }],
          (sx, sy) => ranges.forEach((r, j) => {
            mk("rect", { x: sx(r[0]), y: 24 + j * 6, width: Math.max(2, sx(r[1]) - sx(r[0])), height: 164 - j * 6, fill: "none",
              stroke: C.box, "stroke-width": 1.5, "stroke-dasharray": j ? "4 3" : "" });
            mk("polyline", { points: AX.filter(x => x >= r[0] && x <= r[1]).map(x => `${sx(x)},${sy(f(x))}`).join(" "), fill: "none", stroke: j ? C.bot : C.top, "stroke-width": 5, opacity: 0.6 });
          }));
        // (2) hidden node outputs over dosage
        panel(410, 24, 270, 170, [0, 1], yDom([yt, yb], -50, 50), "② each hidden node: " + g("act") + "(w·dosage + b)",
          [{ xs: D, ys: yt, color: C.top }, { xs: D, ys: yb, color: C.bot }]);
        // (3) scaled by w3, w4
        panel(50, 260, 270, 170, [0, 1], yDom([st, sb], -50, 50), "③ scaled: w₃·top, w₄·bottom",
          [{ xs: D, ys: yt, color: C.top, width: 1, dash: "3 3", op: 0.6 }, { xs: D, ys: yb, color: C.bot, width: 1, dash: "3 3", op: 0.6 },
           { xs: D, ys: st, color: C.top }, { xs: D, ys: sb, color: C.bot }]);
        // (4) sum + bias (+ output ReLU) vs data
        const [sx4, sy4] = panel(410, 260, 270, 170, [0, 1], [-1, 2.5], "④ sum + b₃ = squiggle (drag ↕ to move b₃)",
          [{ xs: D, ys: st.map((v, i) => v + sb[i]), color: "#888", width: 1, dash: "3 3" },
           ...(g("out_act") === "relu" ? [{ xs: D, ys: sum, color: C.out, width: 1, dash: "4 3" }] : []),
           { xs: D, ys: out, color: C.out, width: 3.5 }]);
        P4 = sy4;
        [[0, 0], [0.5, 1], [1, 0]].forEach(([d, y]) => mk("circle", { cx: sx4(d), cy: sy4(y), r: 7, fill: C.data }));
        const hit = mk("rect", { x: 410, y: 260, width: 270, height: 170, fill: "transparent" }); hit.style.cursor = "ns-resize";
        hit.addEventListener("pointerdown", e => { drag = { y0: toSvg(e).y, b0: g("b3") }; svg.setPointerCapture(e.pointerId); });
        mk("text", { x: 320, y: 228, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent =
          `output at dosage 0 / 0.5 / 1: ${out[0].toFixed(2)} / ${out[100].toFixed(2)} / ${out[N - 1].toFixed(2)}`;
      }
      svg.addEventListener("pointermove", e => {
        if (!drag) return;
        const dy = (drag.y0 - toSvg(e).y) / 170 * 3.5;
        model.set("b3", Math.round((drag.b0 + dy) * 100) / 100); draw();
      });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      ["w1", "b1", "w2", "b2", "w3", "w4", "b3", "act", "out_act"].forEach(k => model.on("change:" + k, draw));
      draw();
    }
    export default { render };
    """
        w1 = traitlets.Float(-34.4).tag(sync=True)
        b1 = traitlets.Float(2.14).tag(sync=True)
        w2 = traitlets.Float(-2.52).tag(sync=True)
        b2 = traitlets.Float(1.29).tag(sync=True)
        w3 = traitlets.Float(-1.3).tag(sync=True)
        w4 = traitlets.Float(2.28).tag(sync=True)
        b3 = traitlets.Float(-0.58).tag(sync=True)
        act = traitlets.Unicode("softplus").tag(sync=True)
        out_act = traitlets.Unicode("none").tag(sync=True)

    return (SquiggleBuilder,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Build the green squiggle yourself

    The four panels follow the video step by step:

    1. **① The activation function.** Dosages from 0 to 1 map to only a narrow range of x-axis coordinates. The **red boxes** mark the part of the curve each node uses (solid = top node, dashed = bottom node).
    2. **② Each hidden node** gives a new curve over dosage. Different weights and biases select different parts of the same activation function.
    3. **③ Scale** each curve by its output weight. A negative weight **flips** the curve; a large weight **stretches** it. Dashed lines show the curves before scaling.
    4. **④ Add** the two curves (gray dashed) and **shift** by the final bias b₃. The result is the green squiggle. The purple dots are the data.

    Move the sliders, or drag inside panel ④ to move b₃. Python reads the values when the slider is released.
    """)
    return


@app.cell
def builder(SquiggleBuilder, mo):
    builder = mo.ui.anywidget(SquiggleBuilder())
    builder
    return (builder,)


@app.cell
def builder_readout(DOSE, EFFECT, builder, mo, network, pd):
    params = {
        k: builder.value[k]
        for k in ["w1", "b1", "w2", "b2", "w3", "w4", "b3", "act", "out_act"]
    }
    _r = network(DOSE, **params)
    _ssr = float(((EFFECT - _r["out"]) ** 2).sum())
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{_ssr:.3f}", label="sum of squared residuals", bordered=True
                    ),
                    mo.stat(
                        f"{float(_r['out'][1]):.2f}",
                        label="output at dosage 0.5",
                        bordered=True,
                    ),
                ],
                justify="start",
            ),
            mo.ui.table(
                pd.DataFrame(
                    {
                        "dosage": DOSE,
                        "observed": EFFECT,
                        "x top": _r["x_top"].round(2),
                        "y top": _r["y_top"].round(3),
                        "x bottom": _r["x_bot"].round(2),
                        "y bottom": _r["y_bot"].round(3),
                        "w₃·y top + w₄·y bottom + b₃": _r["sum"].round(2),
                        "output": _r["out"].round(2),
                    }
                ),
                selection=None,
            ),
        ]
    )
    return (params,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Start with the softplus preset. Look at the table: dosage 0 gives x = **2.14** and softplus = **2.25** (the video's blue dot); 2.25 × −1.3 = **−2.93**. The bottom node gives **1.53**.
    2. Change **w₃** from −1.3 to +1.3. The blue curve flips and the squiggle no longer has a bump in the middle.
    3. Switch the hidden activation to **sigmoid** with the same parameters. The squiggle changes, because these weights were fitted for softplus. Try to repair the fit with the sliders and watch the sum of squared residuals.
    """),
        kind="info",
    )
    return


@app.cell
def act_compare(ACTIVATIONS, COLORS, alt, mo, np, pd):
    _x = np.linspace(-4, 4, 161)
    _df = pd.concat(
        [
            pd.DataFrame({"x": _x, "y": f(_x), "activation": n})
            for n, f in ACTIVATIONS.items()
        ]
    )
    mo.vstack(
        [
            mo.md(
                r"""**The three activation functions from the video.** softplus $= \log(1+e^x)$ (curved),
    ReLU $= \max(0, x)$ (bent), sigmoid $= \frac{1}{1+e^{-x}}$ (S-shape). Most teaching uses sigmoid; in practice ReLU and softplus are more common."""
            ),
            alt.Chart(_df)
            .mark_line(strokeWidth=3)
            .encode(
                x="x:Q",
                y=alt.Y(
                    "y:Q", scale=alt.Scale(domain=[-0.5, 4.5]), title="activation(x)"
                ),
                color=alt.Color(
                    "activation:N",
                    scale=alt.Scale(
                        range=[COLORS["top"], COLORS["box"], COLORS["bottom"]]
                    ),
                ),
            )
            .transform_filter("datum.y <= 4.5")
            .properties(width="container", height=220),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The same idea with ReLU (Pt. 3)

    Pt. 3 swaps softplus for **ReLU**, $\max(0, x)$, and also puts a ReLU right before the output.
    The top node multiplies the dosage by **1.70** and adds **−0.85**: dosage 0 gives x = −0.85, so ReLU outputs 0.
    Dosage 0.2 gives −0.51 → 0. Dosage 0.6 gives **0.17** → 0.17. The bent blue line is then scaled by **−40.8**.
    The bottom node gives a straight orange line, scaled by **2.70**. The two are added into a green **wedge**, the final bias **−16** is added, and the output ReLU sets every negative value to 0: a green **pointy thing**.

    The transcript does not state the bottom node's weight and bias. This notebook uses w₂ = **12.6**, b₂ = **0** (reconstructed). With these values the transcript's numbers come out: the wedge is **−16** at dosage 0 and **−9.2** at dosage 0.2.

    **Trace a single dosage** through the network: drag the purple marker on the dosage axis. The diagram uses the parameters of the builder above, so load the ReLU preset there first.
    """)
    return


@app.cell
def tracer_class(anywidget, traitlets):
    class DosageTracer(anywidget.AnyWidget):
        """Drag a dosage; every connection and node shows the number that passes through it."""

        _esm = r"""
    function render({ model, el }) {
      const C = { data: "#6c5b7b", top: "#2E86AB", bot: "#F18F01", out: "#2a9d3f" };
      const ACT = {
        softplus: x => Math.log1p(Math.exp(-Math.abs(x))) + Math.max(x, 0),
        relu: x => Math.max(x, 0),
        sigmoid: x => 1 / (1 + Math.exp(-x)),
      };
      const NS = "http://www.w3.org/2000/svg", W = 700, H = 330;
      const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", font: "13px sans-serif" });
      el.appendChild(svg);
      const mk = (tag, a, txt) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt !== undefined) e.textContent = txt; svg.appendChild(e); return e; };
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const AL = 60, AR = 640, AY = 34, sx = d => AL + d * (AR - AL), inv = px => Math.max(0, Math.min(1, (px - AL) / (AR - AL)));
      let drag = false;
      const f2 = v => (Math.abs(v) < 0.005 && v !== 0 ? v.toExponential(1) : v.toFixed(2));
      function draw() {
        const p = model.get("params"), d = model.get("dosage"), f = ACT[p.act];
        const xt = p.w1 * d + p.b1, xb = p.w2 * d + p.b2, yt = f(xt), yb = f(xb);
        const s = p.w3 * yt + p.w4 * yb + p.b3, o = p.out_act === "relu" ? Math.max(s, 0) : s;
        svg.innerHTML = "";
        mk("line", { x1: AL, x2: AR, y1: AY, y2: AY, stroke: "#888", "stroke-width": 3 });
        [0, 0.25, 0.5, 0.75, 1].forEach(v => mk("text", { x: sx(v), y: AY + 18, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }, v));
        mk("text", { x: AL - 8, y: AY + 4, "text-anchor": "end", fill: "currentColor" }, "dosage");
        const m = mk("circle", { cx: sx(d), cy: AY, r: 10, fill: C.data, stroke: "#fff", "stroke-width": 2 }); m.style.cursor = "ew-resize";
        m.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
        const IN = [90, 200], T = [330, 120], B = [330, 280], OUT = [590, 200];
        const edge = (a, b, col, lab) => {
          mk("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: col, "stroke-width": 2.5 });
          mk("text", { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 - 8, "text-anchor": "middle", fill: col, "font-size": 12 }, lab);
        };
        edge(IN, T, C.top, `×${p.w1.toFixed(2)} + ${p.b1.toFixed(2)}`);
        edge(IN, B, C.bot, `×${p.w2.toFixed(2)} + ${p.b2.toFixed(2)}`);
        edge(T, OUT, C.top, `×${p.w3.toFixed(2)} → ${f2(p.w3 * yt)}`);
        edge(B, OUT, C.bot, `×${p.w4.toFixed(2)} → ${f2(p.w4 * yb)}`);
        const node = (c, col, l1, l2) => {
          mk("circle", { cx: c[0], cy: c[1], r: 30, fill: "rgba(128,128,128,0.08)", stroke: col, "stroke-width": 3 });
          mk("text", { x: c[0], y: c[1] - 3, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }, l1);
          mk("text", { x: c[0], y: c[1] + 13, "text-anchor": "middle", "font-size": 12, "font-weight": "bold", fill: col }, l2);
        };
        node(IN, C.data, "dosage", d.toFixed(2));
        node(T, C.top, `${p.act}(${f2(xt)})`, f2(yt));
        node(B, C.bot, `${p.act}(${f2(xb)})`, f2(yb));
        node(OUT, C.out, (p.out_act === "relu" ? "ReLU" : "Σ") + ` + ${p.b3.toFixed(2)}`, f2(o));
        mk("text", { x: OUT[0], y: OUT[1] + 52, "text-anchor": "middle", "font-size": 12, fill: "currentColor" },
          `${f2(p.w3 * yt)} + ${f2(p.w4 * yb)} + ${p.b3.toFixed(2)} = ${f2(s)}` + (p.out_act === "relu" ? ` → ReLU → ${f2(o)}` : ""));
      }
      svg.addEventListener("pointermove", e => { if (!drag) return; model.set("dosage", Math.round(inv(toSvg(e).x) * 100) / 100); draw(); });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:params", draw); model.on("change:dosage", draw); draw();
    }
    export default { render };
    """
        params = traitlets.Dict().tag(sync=True)
        dosage = traitlets.Float(0.0).tag(sync=True)

    return (DosageTracer,)


@app.cell
def tracer(DosageTracer, mo, params):
    tracer = mo.ui.anywidget(DosageTracer(params=params, dosage=0.0))
    tracer
    return (tracer,)


@app.cell
def tracer_readout(mo, network, params, tracer):
    _d = tracer.value["dosage"]
    _r = {k: float(v) for k, v in network(_d, **params).items()}
    mo.md(
        f"Python check at dosage **{_d:.2f}**: top node {params['act']}({_r['x_top']:.2f}) = {_r['y_top']:.3f}, "
        f"bottom node {params['act']}({_r['x_bot']:.2f}) = {_r['y_bot']:.3f}, output **{_r['out']:.3f}**."
    )
    return


@app.cell
def presets_table(DOSE, PRESETS, mo, network, np, pd):
    _rows = []
    for _name, _p in PRESETS.items():
        _probe = np.array([0.0, 0.1, 0.2, 0.5, 0.6, 1.0])
        _r = network(_probe, **_p)
        for _i, _d in enumerate(_probe):
            _rows.append(
                {
                    "network": _name,
                    "dosage": _d,
                    "x top": round(float(_r["x_top"][_i]), 2),
                    "y top": round(float(_r["y_top"][_i]), 2),
                    "x bottom": round(float(_r["x_bot"][_i]), 2),
                    "y bottom": round(float(_r["y_bot"][_i]), 2),
                    "sum + b₃": round(float(_r["sum"][_i]), 2),
                    "output": round(float(_r["out"][_i]), 2),
                }
            )
    _sp = network(DOSE, **PRESETS["softplus (Part 1)"])["out"]
    _rl = network(DOSE, **PRESETS["ReLU (Pt. 3)"])["out"]
    mo.vstack(
        [
            mo.md(
                "**Both video networks, computed in Python** (compare with the numbers in the transcripts):"
            ),
            mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=12),
            mo.md(
                f"Softplus network at dosage 0 / 0.5 / 1: **{_sp[0]:.2f} / {_sp[1]:.2f} / {_sp[2]:.2f}** (observed 0 / 1 / 0). "
                f"ReLU network: **{_rl[0]:.2f} / {_rl[1]:.2f} / {_rl[2]:.2f}**. "
                "Note: between the data points the softplus squiggle overshoots (about 2.2 at dosage 0.1). The network was fitted to three points only."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Load the **ReLU preset** in the builder. Drag the dosage marker to **0**, **0.2** and **0.6**: the top node shows x = −0.85, −0.51 and 0.17, like the video.
    2. In the builder, set **output activation** to *none*. Panel ④ now shows the full green wedge, which goes far below 0. The output ReLU cuts it off at 0.
    3. ReLU is bent, so its derivative is not defined at x = 0. For gradient descent, the derivative there is simply defined as 0 or 1. Notebook `02_chain_rule_and_gradient_descent.py` shows why derivatives are needed.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Terminology

    | term | meaning in the dosage example |
    |---|---|
    | node | a circle in the diagram: input, hidden or output |
    | weight | a number that **multiplies**: −34.4, −2.52, −1.3, 2.28 |
    | bias | a number that is **added**: 2.14, 1.29, −0.58 |
    | activation function | the curved or bent line inside a hidden node: softplus, ReLU, sigmoid |
    | hidden layer | the nodes between input and output; here one layer with two nodes |
    | backpropagation | the method that estimates the weights and biases (next notebooks) |

    The name "neural network" comes from the 1940s and 1950s: the nodes were thought to be vaguely like neurons, and the connections like synapses.
    The video suggests a better name: **big fancy squiggle-fitting machine**. With more nodes and more hidden layers, a network can fit a squiggle to almost any data set.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "Why can a straight line not fit the dosage data?",
            [
                "it has too many parameters",
                "it can be correct for at most two of the three dosages",
                "the data are not numbers",
            ],
            "it can be correct for at most two of the three dosages",
        ),
        "q2": (
            "Dosage 0 into the top node: −34.4 × 0 + 2.14 = 2.14. softplus(2.14) = ?",
            ["2.14", "2.25", "0.89"],
            "2.25",
        ),
        "q3": (
            "The parameters that multiply are called…",
            ["biases", "weights", "activations"],
            "weights",
        ),
        "q4": (
            "A negative output weight (e.g. −1.3) does what to a hidden node's curve?",
            [
                "flips it upside down (and scales it)",
                "moves it to the right",
                "nothing",
            ],
            "flips it upside down (and scales it)",
        ),
        "q5": (
            "Why do the two hidden nodes give different shapes from the same activation function?",
            [
                "they use different activation functions",
                "different weights and biases select different parts of the curve",
                "random noise",
            ],
            "different weights and biases select different parts of the curve",
        ),
        "q6": (
            "ReLU(−0.85) = ?",
            ["−0.85", "0", "0.85"],
            "0",
        ),
        "q7": (
            "The video's softplus network gives 1.03 at dosage 0.5. The prediction is…",
            ["effective (closer to 1)", "not effective (closer to 0)", "undefined"],
            "effective (closer to 1)",
        ),
        "q8": (
            "What does the final bias (−0.58 or −16) do?",
            [
                "shifts the summed squiggle up or down",
                "changes the activation function",
                "scales the dosage",
            ],
            "shifts the summed squiggle up or down",
        ),
    }
    quiz = mo.ui.dictionary(
        {k: mo.ui.dropdown(o, label=q) for k, (q, o, _a) in quiz_questions.items()}
    )
    reveal = mo.ui.switch(label="reveal answers")
    mo.vstack([quiz, reveal])
    return quiz, quiz_questions, reveal


@app.cell
def quiz_score(mo, quiz, quiz_questions, reveal):
    _score = sum(quiz.value[k] == a for k, (_q, _o, a) in quiz_questions.items())
    _rows = [
        f"| {q} | {quiz.value[k] or '–'} | {'✅' if quiz.value[k] == a else '❌'} {a if reveal.value else ''} |"
        for k, (q, _o, a) in quiz_questions.items()
    ]
    mo.vstack(
        [
            mo.stat(f"{_score} / {len(quiz_questions)}", label="score", bordered=True),
            mo.md("| question | your answer | |\n|---|---|---|\n" + "\n".join(_rows))
            if reveal.value
            else mo.md("_Flip **reveal answers** to see the correct ones._"),
        ]
    )
    return


@app.cell(hide_code=True)
def recap(mo):
    mo.md(r"""
    ## Recap

    | step | softplus network (Part 1) | ReLU network (Pt. 3) |
    |---|---|---|
    | input → top node | $x = -34.4\,d + 2.14$ | $x = 1.70\,d - 0.85$ |
    | input → bottom node | $x = -2.52\,d + 1.29$ | $x = 12.6\,d + 0$ (reconstructed) |
    | activation | $\log(1 + e^x)$ | $\max(0, x)$ |
    | scale (output weights) | −1.3 (flip), 2.28 | −40.8 (flip), 2.70 |
    | add + final bias | sum − 0.58 | sum − 16, then ReLU |
    | output at d = 0 / 0.5 / 1 | −0.01 / 1.03 / 0.00 | 0 / 1.01 / 0 |

    **Main idea:** identical activation functions are sliced, flipped and stretched by the weights and biases, then added together and shifted to fit the data.
    How the weights and biases are found: `02_chain_rule_and_gradient_descent.py`.
    """)
    return


if __name__ == "__main__":
    app.run()
