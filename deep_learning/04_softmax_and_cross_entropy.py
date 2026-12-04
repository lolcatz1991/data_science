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
                "# Multiple outputs, SoftMax and cross entropy: an explorable lesson"
            ),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/83LYR-1IcjA" title="StatQuest: Neural Networks Pt. 4: Multiple Inputs and Outputs" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on five StatQuest videos by Josh Starmer:
    [*Neural Networks Pt. 4: Multiple Inputs and Outputs*](https://youtu.be/83LYR-1IcjA),
    [*Part 5: ArgMax and SoftMax*](https://youtu.be/KpKog-L9veg),
    [*The SoftMax Derivative, Step-by-Step*](https://youtu.be/M59JElEPgIg),
    [*Part 6: Cross Entropy*](https://youtu.be/6ArSys5qHAU) and
    [*Part 7: Cross Entropy Derivatives and Backpropagation*](https://youtu.be/xBEh66V9gZo).

    A network with two inputs (petal width, sepal width) and three outputs (setosa, versicolor, virginica) gives three **raw output values**.
    SoftMax turns them into predicted probabilities. Cross entropy measures how bad those probabilities are. Backpropagation then uses the derivative of the cross entropy.
    Previous: `03_backpropagation.py`. Next: `05_convolutional_neural_networks.py`.

    **Color language used throughout:**
    <span style="color:#2E86AB">**blue = top hidden node**</span> ·
    <span style="color:#F18F01">**orange = bottom hidden node**</span> ·
    <span style="color:#59a14f">**green = setosa**</span> ·
    <span style="color:#e15759">**red = versicolor**</span> ·
    <span style="color:#9467bd">**purple = virginica**</span> (the colors of the video's crinkled surfaces)"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "top": "#2E86AB",
        "bottom": "#F18F01",
        "setosa": "#59a14f",
        "versicolor": "#e15759",
        "virginica": "#9467bd",
    }
    SPECIES = ["setosa", "versicolor", "virginica"]

    # The video's network. Rows of W1 = hidden nodes (top, bottom), columns = (petal, sepal).
    W1 = np.array([[-2.5, 0.6], [-1.5, 0.4]])
    B1 = np.array([1.6, 0.7])
    # Rows of W2 = outputs (setosa, versicolor, virginica), columns = (top, bottom).
    W2 = np.array([[-0.1, 1.5], [2.4, -5.2], [-2.2, 3.7]])
    B2 = np.array([0.0, 0.0, 1.0])  # B2[0] is b3, B2[1] is b4, B2[2] is b5

    def softmax(z):
        _e = np.exp(z - np.max(z, axis=-1, keepdims=True))
        return _e / _e.sum(axis=-1, keepdims=True)

    def softmax_jacobian(p):
        """J[i, j] = d p_i / d raw_j = p_i (1[i = j] - p_j)."""
        return np.diag(p) - np.outer(p, p)

    def forward(petal, sepal, b3=0.0):
        """Return hidden values, raw outputs and SoftMax probabilities."""
        _x = np.array([petal, sepal], float)
        h = np.maximum(0.0, W1 @ _x + B1)
        raw = W2 @ h + B2
        raw[0] += b3 - B2[0]
        return h, raw, softmax(raw)

    return B1, B2, COLORS, SPECIES, W1, W2, forward, softmax, softmax_jacobian


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Two inputs, three outputs (Pt. 4)

    The network measures an iris: **petal width** and **sepal width**, both scaled to 0…1 (0 = the smallest width in the training data, 1 = the largest).
    It predicts the species: **setosa**, **versicolor** or **virginica**.

    Each hidden node gets a weighted sum of both inputs plus a bias, then the ReLU:

    $$\text{top} = \text{ReLU}(-2.5\,\text{petal} + 0.6\,\text{sepal} + 1.6), \qquad \text{bottom} = \text{ReLU}(-1.5\,\text{petal} + 0.4\,\text{sepal} + 0.7)$$

    With two inputs, each hidden node makes a **bent surface**, not a bent line. Each output scales the two bent surfaces, adds them and adds a bias. The result is a **crinkled surface**:

    | output | × top (blue) | × bottom (orange) | bias |
    |---|---|---|---|
    | setosa | −0.1 | 1.5 | $b_3 = 0$ |
    | versicolor | 2.4 | −5.2 | $b_4 = 0$ |
    | virginica | −2.2 | 3.7 | $b_5 = 1$ |

    The video shows the weights of the top node, all output weights and the biases. The bottom node's weights (−1.5, 0.4, bias 0.7) are reconstructed so that the stated numbers come out: 1.5 × 0.7 = **1.05** at the corner (0, 0), and the iris found in the woods (0.5, 0.37) gives setosa **0.09**, versicolor **0.86**.

    **Drag the white point** across the plane. The background shows which raw output is largest at each position (the argmax decision regions).
    """)
    return


@app.cell
def iris_plane_class(anywidget, traitlets):
    class IrisPlane(anywidget.AnyWidget):
        """Drag a flower over the (petal, sepal) plane; see hidden nodes, raw outputs, ArgMax and SoftMax."""

        _esm = r"""
    function render({ model, el }) {
      const S = 300, PAD = 36, W = 720, H = S + 2 * PAD;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", font: "12px sans-serif" });
      el.appendChild(svg);
      const mk = (tag, attrs, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const W1 = [[-2.5, 0.6], [-1.5, 0.4]], B1 = [1.6, 0.7];
      const W2 = [[-0.1, 1.5], [2.4, -5.2], [-2.2, 3.7]], B2 = [0, 0, 1];
      const COL = ["#59a14f", "#e15759", "#9467bd"], NAMES = ["setosa", "versicolor", "virginica"];
      const net = (pw, sw) => {
        const h = W1.map((w, j) => Math.max(0, w[0] * pw + w[1] * sw + B1[j]));
        const z = W2.map((w, k) => w[0] * h[0] + w[1] * h[1] + B2[k]);
        const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
        return { h, z, p: e.map(v => v / s), am: z.indexOf(m) };
      };
      const sx = v => PAD + v * S, sy = v => PAD + (1 - v) * S;
      const ix = px => Math.max(0, Math.min(1, (px - PAD) / S)), iy = py => Math.max(0, Math.min(1, 1 - (py - PAD) / S));
      // static background: argmax regions on a grid
      const N = 40, bg = mk("g", {});
      for (let a = 0; a < N; a++) for (let b = 0; b < N; b++) {
        const r = net((a + 0.5) / N, (b + 0.5) / N);
        mk("rect", { x: sx(a / N), y: sy((b + 1) / N), width: S / N + 0.5, height: S / N + 0.5, fill: COL[r.am], opacity: 0.25 }, bg);
      }
      mk("rect", { x: PAD, y: PAD, width: S, height: S, fill: "none", stroke: "#888" });
      for (let k = 0; k <= 4; k++) {
        mk("text", { x: sx(k / 4), y: PAD + S + 16, "text-anchor": "middle", fill: "currentColor" }).textContent = k / 4;
        mk("text", { x: PAD - 6, y: sy(k / 4) + 4, "text-anchor": "end", fill: "currentColor" }).textContent = k / 4;
      }
      mk("text", { x: PAD + S / 2, y: H - 2, "text-anchor": "middle", fill: "currentColor" }).textContent = "petal width (scaled)";
      const ylab = mk("text", { x: 10, y: PAD + S / 2, "text-anchor": "middle", fill: "currentColor", transform: `rotate(-90 10 ${PAD + S / 2})` });
      ylab.textContent = "sepal width (scaled)";
      const dyn = mk("g", {});
      let drag = false;
      function draw() {
        const pw = model.get("petal"), sw = model.get("sepal"), r = net(pw, sw);
        dyn.innerHTML = "";
        const dot = mk("circle", { cx: sx(pw), cy: sy(sw), r: 10, fill: "#fff", stroke: "#333", "stroke-width": 2 }, dyn);
        dot.style.cursor = "grab";
        dot.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
        const X0 = PAD + S + 40;
        let y = PAD + 4;
        mk("text", { x: X0, y: y, fill: "currentColor", "font-weight": "bold" }, dyn).textContent = `petal = ${pw.toFixed(2)}, sepal = ${sw.toFixed(2)}`;
        y += 22;
        ["top", "bottom"].forEach((nm, j) => {
          mk("text", { x: X0, y: y, fill: j ? "#F18F01" : "#2E86AB" }, dyn).textContent = `${nm} hidden node (after ReLU): ${r.h[j].toFixed(3)}`; y += 18; });
        y += 10;
        mk("text", { x: X0, y: y, fill: "currentColor", "font-weight": "bold" }, dyn).textContent = "raw output   ArgMax   SoftMax";
        y += 8;
        NAMES.forEach((nm, k) => {
          const yy = y + 14 + k * 46;
          mk("text", { x: X0, y: yy, fill: COL[k], "font-weight": "bold" }, dyn).textContent = nm;
          mk("text", { x: X0, y: yy + 18, fill: "currentColor" }, dyn).textContent = r.z[k].toFixed(2);
          mk("text", { x: X0 + 78, y: yy + 18, fill: "currentColor", "font-weight": k === r.am ? "bold" : "normal" }, dyn).textContent = k === r.am ? "1" : "0";
          const bw = 150;
          mk("rect", { x: X0 + 120, y: yy + 6, width: bw, height: 16, fill: "rgba(128,128,128,0.15)" }, dyn);
          mk("rect", { x: X0 + 120, y: yy + 6, width: bw * r.p[k], height: 16, fill: COL[k] }, dyn);
          mk("text", { x: X0 + 124 + bw, y: yy + 18, fill: "currentColor" }, dyn).textContent = r.p[k].toFixed(2);
        });
      }
      svg.addEventListener("pointermove", e => { if (!drag) return; const p = toSvg(e);
        model.set("petal", Math.round(ix(p.x) * 100) / 100); model.set("sepal", Math.round(iy(p.y) * 100) / 100); draw(); });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:petal", draw); model.on("change:sepal", draw); draw();
    }
    export default { render };
    """
        petal = traitlets.Float(0.5).tag(sync=True)
        sepal = traitlets.Float(0.37).tag(sync=True)

    return (IrisPlane,)


@app.cell
def iris_plane(IrisPlane, mo):
    iris_plane = mo.ui.anywidget(IrisPlane(petal=0.5, sepal=0.37))
    iris_plane
    return (iris_plane,)


@app.cell
def iris_readout(SPECIES, forward, iris_plane, mo, pd):
    _pw, _sw = iris_plane.value["petal"], iris_plane.value["sepal"]
    _h, _raw, _p = forward(_pw, _sw)
    mo.vstack(
        [
            mo.md(
                f"**Python check** at petal = {_pw:.2f}, sepal = {_sw:.2f}: "
                f"top = {_h[0]:.3f}, bottom = {_h[1]:.3f}. Prediction (ArgMax): **{SPECIES[int(_raw.argmax())]}**."
            ),
            mo.ui.table(
                pd.DataFrame(
                    {
                        "species": SPECIES,
                        "raw output": _raw.round(3),
                        "ArgMax": (_raw == _raw.max()).astype(int),
                        "SoftMax": _p.round(3),
                    }
                ),
                selection=None,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Start at (0.5, 0.37), the iris found in the woods: setosa **0.09**, versicolor **0.86**. The network says versicolor.
    2. Drag to the corner petal = 0, sepal = 1: the raw outputs are **1.43, −0.44, 0.23** (the video rounds versicolor to −0.4). Setosa is **larger than 1**, versicolor is **negative**. Raw outputs are hard to read.
    3. Drag the petal width from 0 to 1 at a fixed sepal width: setosa wins for narrow petals, versicolor near 0.4, virginica near 1. That is the video's reading of the three crinkled surfaces.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The three crinkled surfaces

    Each panel is one raw output over the whole input plane (the video draws these in 3D; here the height is a color).
    """)
    return


@app.cell
def surfaces(SPECIES, alt, forward, np, pd):
    _g = np.linspace(0, 1, 26)
    _rows = []
    for _a in _g:
        for _b in _g:
            _h, _raw, _p = forward(_a, _b)
            for _k, _s in enumerate(SPECIES):
                _rows.append(
                    {"petal": _a, "sepal": _b, "species": _s, "raw output": _raw[_k]}
                )
    _df = pd.DataFrame(_rows)
    alt.Chart(_df).mark_rect().encode(
        x=alt.X("petal:O", axis=alt.Axis(values=[0, 0.4, 0.8], format=".1f")),
        y=alt.Y(
            "sepal:O",
            sort="descending",
            axis=alt.Axis(values=[0, 0.4, 0.8], format=".1f"),
        ),
        color=alt.Color("raw output:Q", scale=alt.Scale(scheme="redblue", domainMid=0)),
        column=alt.Column("species:N", sort=SPECIES, title=None),
    ).properties(width=190, height=190)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. ArgMax and SoftMax (Part 5)

    **ArgMax** sets the largest raw output to 1 and the others to 0. That is easy to read.
    But the ArgMax output is a step: it is a constant 0 or 1 on each side of the second-largest value. Its slope is **0** (or undefined at the jump).
    A 0 in the chain rule makes the whole derivative 0, so gradient descent cannot move. **ArgMax is useless for backpropagation.**

    **SoftMax** is the smooth alternative:

    $$p_i = \frac{e^{\text{raw}_i}}{\sum_{j=1}^{3} e^{\text{raw}_j}}$$

    **Predict first:** with raw outputs 1.43 (setosa), −0.4 (versicolor), 0.23 (virginica), what is the SoftMax value for setosa?
    """)
    return


@app.cell
def predict_controls(mo):
    sm_guess = mo.ui.slider(
        0.0,
        1.0,
        step=0.01,
        value=0.5,
        label="your guess for p(setosa)",
        show_value=True,
    )
    sm_lock = mo.ui.run_button(label="Lock in guess")
    mo.hstack([sm_guess, sm_lock], justify="start")
    return sm_guess, sm_lock


@app.cell
def predict_reveal(mo, np, sm_guess, sm_lock, softmax):
    mo.stop(not sm_lock.value, mo.md("_Make a guess, then lock it in._"))
    _p = softmax(np.array([1.43, -0.4, 0.23]))
    _err = abs(sm_guess.value - _p[0])
    mo.md(
        f"SoftMax gives setosa **{_p[0]:.2f}**, versicolor **{_p[1]:.2f}**, virginica **{_p[2]:.2f}** (the video shows 0.69, 0.10, 0.21; the exact value for setosa is 0.684). "
        f"Your guess was off by {_err:.2f}{' 🎯' if _err < 0.05 else ''}. "
        "A difference of 1.2 in raw output is a factor $e^{1.2} \\approx 3.3$ in probability."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### SoftMax properties and derivatives

    1. It keeps the **order** of the raw outputs.
    2. Every output is **between 0 and 1**.
    3. The outputs **add up to 1**, so they can be read as predicted "probabilities". The quotes are deliberate: other random initial weights give an equally good network with different probabilities.

    The derivative is not 0. With the quotient rule (*The SoftMax Derivative, Step-by-Step*):

    $$\frac{\partial p_\text{setosa}}{\partial \text{raw}_\text{setosa}} = \frac{e^{s}\sum e - e^{s}e^{s}}{\left(\sum e\right)^2} = p_\text{setosa}(1 - p_\text{setosa}), \qquad \frac{\partial p_\text{setosa}}{\partial \text{raw}_\text{versicolor}} = \frac{0 - e^{v}e^{s}}{\left(\sum e\right)^2} = -p_\text{setosa}\,p_\text{versicolor}$$

    In general $\partial p_i / \partial \text{raw}_j = p_i(\delta_{ij} - p_j)$, a 3 × 3 matrix. **Move the logit sliders** (raw outputs) and watch the bars and the matrix.
    The ArgMax row below the bars shows the step function that has no useful slope.
    """)
    return


@app.cell
def logit_class(anywidget, traitlets):
    class LogitSliders(anywidget.AnyWidget):
        """Three raw outputs as sliders; SoftMax bars, ArgMax and the derivative matrix update in JS."""

        _esm = r"""
    function render({ model, el }) {
      const NAMES = ["setosa", "versicolor", "virginica"], COL = ["#59a14f", "#e15759", "#9467bd"], SH = ["s", "ve", "vi"];
      const wrap = document.createElement("div"); wrap.style.font = "13px sans-serif"; el.appendChild(wrap);
      const ctl = document.createElement("div"); wrap.appendChild(ctl);
      const out = document.createElement("div"); out.style.marginTop = "8px"; wrap.appendChild(out);
      const inputs = NAMES.map((nm, k) => {
        const row = document.createElement("div"); row.style.margin = "3px 0";
        const lab = document.createElement("span"); lab.style.cssText = `display:inline-block;width:150px;color:${COL[k]};font-weight:bold`;
        const inp = document.createElement("input"); Object.assign(inp, { type: "range", min: -4, max: 4, step: 0.01 }); inp.style.width = "260px";
        const val = document.createElement("span"); val.style.marginLeft = "8px";
        row.append(lab, inp, val); ctl.appendChild(row);
        inp.addEventListener("input", () => { const z = [...model.get("raw")]; z[k] = +inp.value; model.set("raw", z); draw(); });
        inp.addEventListener("change", () => model.save_changes());
        return { lab, inp, val, nm };
      });
      const pre = document.createElement("div"); pre.style.margin = "4px 0";
      [["video: 1.43, −0.4, 0.23", [1.43, -0.4, 0.23]], ["all equal", [0, 0, 0]], ["one huge", [4, 0, 0]], ["shift all +2", null]].forEach(([t, v]) => {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px";
        b.onclick = () => { model.set("raw", v ? v : model.get("raw").map(x => Math.min(4, x + 2))); model.save_changes(); draw(); };
        pre.appendChild(b); });
      ctl.appendChild(pre);
      function draw() {
        const z = model.get("raw"), m = Math.max(...z), e = z.map(v => Math.exp(v - m)), S = e.reduce((a, b) => a + b, 0), p = e.map(v => v / S);
        const am = z.indexOf(m);
        inputs.forEach((o, k) => { o.inp.value = z[k]; o.lab.textContent = `raw ${o.nm}`; o.val.textContent = z[k].toFixed(2); });
        let h = "<table style='border-collapse:collapse'><tr><th></th><th style='text-align:left'>SoftMax p</th><th>ArgMax</th></tr>";
        NAMES.forEach((nm, k) => {
          h += `<tr><td style='color:${COL[k]};padding-right:8px'>${nm}</td><td><div style='display:inline-block;width:${Math.round(260 * p[k])}px;height:14px;background:${COL[k]};vertical-align:middle'></div> ${p[k].toFixed(3)}</td><td style='text-align:center'>${k === am ? 1 : 0}</td></tr>`;
        });
        h += `</table><div>Σ p = ${p.reduce((a, b) => a + b, 0).toFixed(3)}</div>`;
        h += "<div style='margin-top:8px'><b>∂p<sub>i</sub> / ∂raw<sub>j</sub> = p<sub>i</sub>(δ<sub>ij</sub> − p<sub>j</sub>)</b> (row i = probability, column j = raw output)</div>";
        h += "<table style='border-collapse:collapse;margin-top:4px'><tr><td></td>" + SH.map((s, j) => `<td style='padding:3px 8px;color:${COL[j]}'>∂raw<sub>${s}</sub></td>`).join("") + "</tr>";
        NAMES.forEach((nm, i) => {
          h += `<tr><td style='padding:3px 8px;color:${COL[i]}'>∂p<sub>${SH[i]}</sub></td>`;
          NAMES.forEach((_, j) => {
            const d = p[i] * ((i === j ? 1 : 0) - p[j]), a = Math.min(1, Math.abs(d) / 0.25);
            const bg = d >= 0 ? `rgba(241,143,1,${a * 0.6})` : `rgba(46,134,171,${a * 0.6})`;
            h += `<td style='padding:3px 8px;text-align:right;background:${bg};border:1px solid rgba(128,128,128,0.3)'>${d.toFixed(3)}</td>`;
          });
          h += "</tr>";
        });
        h += "</table><div style='font-size:11px;opacity:0.7'>orange = positive, blue = negative. Each row adds up to 0.</div>";
        out.innerHTML = h;
      }
      model.on("change:raw", draw); draw();
    }
    export default { render };
    """
        raw = traitlets.List(traitlets.Float(), default_value=[1.43, -0.4, 0.23]).tag(
            sync=True
        )

    return (LogitSliders,)


@app.cell
def logit_sliders(LogitSliders, mo):
    logit_sliders = mo.ui.anywidget(LogitSliders(raw=[1.43, -0.4, 0.23]))
    logit_sliders
    return (logit_sliders,)


@app.cell
def logit_check(SPECIES, logit_sliders, mo, np, pd, softmax, softmax_jacobian):
    _z = np.array(logit_sliders.value["raw"], float)
    _p = softmax(_z)
    _J = softmax_jacobian(_p)
    # finite-difference check of the analytic derivative
    _eps = 1e-6
    _Jn = np.column_stack(
        [(softmax(_z + _eps * np.eye(3)[j]) - _p) / _eps for j in range(3)]
    )
    mo.vstack(
        [
            mo.md(
                f"**Python check:** p = {', '.join(f'{v:.3f}' for v in _p)}. "
                f"Largest difference between $p_i(\\delta_{{ij}} - p_j)$ and a numerical derivative: **{np.abs(_J - _Jn).max():.1e}**."
            ),
            mo.ui.table(
                pd.DataFrame(
                    _J.round(3),
                    index=[f"∂p_{s}" for s in SPECIES],
                    columns=[f"∂raw_{s}" for s in SPECIES],
                ).reset_index(names=""),
                selection=None,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With the video's values, read the setosa row: **0.22, −0.08, −0.14**. The video gets **0.21, −0.07, −0.15** from the rounded probabilities 0.69, 0.10, 0.21.
    2. Press **shift all +2** (several times, until a slider hits the limit): the probabilities do not change. SoftMax only sees differences between raw outputs.
    3. Press **one huge**: setosa goes to 0.96 and all derivatives become small. A confident SoftMax has a flat slope, the same way the sigmoid does at its ends.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Cross entropy (Part 6)

    For one observation, cross entropy is the general formula $-\sum_{c=1}^{M} \text{observed}_c \log(\text{predicted}_c)$ with $M = 3$ classes.
    The observed probability is 1 for the true species and 0 for the others, so only one term stays:

    $$\text{Cross Entropy} = -\log_e(p_\text{observed species})$$

    The video's small training set has one flower per species. The table runs each row through the network and SoftMax.
    The video shows the predicted probabilities and cross entropies; the three input rows are **reconstructed** so that these numbers come out.
    """)
    return


@app.cell
def train_data(SPECIES, forward, mo, np, pd):
    TRAIN = pd.DataFrame(
        {
            "petal": [0.04, 1.0, 0.5],
            "sepal": [0.42, 0.54, 0.37],
            "species": ["setosa", "virginica", "versicolor"],
        }
    )
    TRAIN_Y = np.array([SPECIES.index(s) for s in TRAIN["species"]])

    def total_ce(b3):
        """Total cross entropy of the training data for a given b3."""
        _ce = 0.0
        for (_pw, _sw), _c in zip(TRAIN[["petal", "sepal"]].to_numpy(), TRAIN_Y):
            _ce -= np.log(forward(_pw, _sw, b3)[2][_c])
        return _ce

    _rows = []
    for (_pw, _sw), _c in zip(TRAIN[["petal", "sepal"]].to_numpy(), TRAIN_Y):
        _p = forward(_pw, _sw)[2]
        _rows.append(
            {
                "predicted p (observed species)": round(_p[_c], 2),
                "cross entropy": round(-np.log(_p[_c]), 2),
                "residual 1 − p": round(1 - _p[_c], 2),
                "squared residual": round((1 - _p[_c]) ** 2, 2),
            }
        )
    _tab = pd.concat([TRAIN, pd.DataFrame(_rows)], axis=1)
    mo.vstack(
        [
            mo.ui.table(_tab, selection=None),
            mo.md(
                f"Total cross entropy = **{total_ce(0.0):.2f}** (the video adds the rounded values 0.56 + 0.54 + 0.65 = 1.75)."
            ),
        ]
    )
    return TRAIN, TRAIN_Y, total_ce


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why not the squared residual?

    Residuals also exist here: observed probability 1 minus predicted. So why use cross entropy?
    Move the predicted probability for the observed species. The tangent lines show the slope of each loss. The step size of backpropagation depends on these slopes.
    """)
    return


@app.cell
def p_slider(mo):
    ce_p = mo.ui.slider(
        0.01,
        0.99,
        step=0.01,
        value=0.57,
        label="predicted probability for the observed species",
        show_value=True,
    )
    ce_p
    return (ce_p,)


@app.cell
def loss_curves(alt, ce_p, mo, np, pd):
    _x = np.linspace(0.005, 1, 200)
    _p = ce_p.value
    _curves = pd.concat(
        [
            pd.DataFrame(
                {"p": _x, "loss": -np.log(_x), "loss function": "cross entropy −log(p)"}
            ),
            pd.DataFrame(
                {
                    "p": _x,
                    "loss": (1 - _x) ** 2,
                    "loss function": "squared residual (1 − p)²",
                }
            ),
        ]
    )
    _d_ce, _d_sq = -1 / _p, -2 * (1 - _p)
    _tx = np.linspace(max(0.0, _p - 0.15), min(1.0, _p + 0.15), 2)
    _tan = pd.concat(
        [
            pd.DataFrame(
                {
                    "p": _tx,
                    "loss": -np.log(_p) + _d_ce * (_tx - _p),
                    "loss function": "cross entropy −log(p)",
                }
            ),
            pd.DataFrame(
                {
                    "p": _tx,
                    "loss": (1 - _p) ** 2 + _d_sq * (_tx - _p),
                    "loss function": "squared residual (1 − p)²",
                }
            ),
        ]
    )
    _color = alt.Color(
        "loss function:N",
        scale=alt.Scale(range=["#e4572e", "#6c5b7b"]),
        legend=alt.Legend(orient="top-right"),
    )
    _chart = (
        alt.Chart(_curves)
        .mark_line(strokeWidth=3)
        .encode(
            x=alt.X("p:Q", title="predicted probability for the observed species"),
            y=alt.Y("loss:Q", scale=alt.Scale(domain=[0, 5], clamp=True)),
            color=_color,
        )
        + alt.Chart(_tan)
        .mark_line(strokeDash=[5, 3], strokeWidth=2)
        .encode(x="p:Q", y="loss:Q", color=_color, detail="loss function:N")
    ).properties(width="container", height=280)
    mo.vstack(
        [
            _chart,
            mo.hstack(
                [
                    mo.stat(f"{-np.log(_p):.2f}", label="cross entropy", bordered=True),
                    mo.stat(
                        f"{_d_ce:.2f}", label="slope d/dp of −log p", bordered=True
                    ),
                    mo.stat(
                        f"{(1 - _p) ** 2:.2f}", label="squared residual", bordered=True
                    ),
                    mo.stat(f"{_d_sq:.2f}", label="slope of (1 − p)²", bordered=True),
                    mo.stat(
                        f"{_d_ce / _d_sq:.1f}×",
                        label="slope ratio CE / SR",
                        bordered=True,
                    ),
                ],
                justify="start",
                wrap=True,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. At p = 0.57 (the setosa row) the cross entropy is **0.56** and the squared residual is 0.18.
    2. Move p to **0.01**, a terrible prediction. The cross entropy "explodes" to 4.6 with slope −100. The squared residual cannot exceed 1 and its slope is at most −2.
    3. Move p near 1: both losses and both slopes go to 0. Cross entropy pushes hard only when the prediction is bad.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Backpropagation with cross entropy: optimize $b_3$ (Part 7)

    $b_3$ is the bias of the setosa output. It changes $\text{raw}_\text{setosa}$, and through the SoftMax denominator it changes all three probabilities. The chain rule:

    $$\frac{d\,\text{CE}}{d b_3} = \frac{d\,\text{CE}}{d p_\text{obs}} \cdot \frac{d p_\text{obs}}{d\,\text{raw}_\text{setosa}} \cdot \frac{d\,\text{raw}_\text{setosa}}{d b_3}$$

    - $\dfrac{d\,\text{CE}}{d p_\text{obs}} = -\dfrac{1}{p_\text{obs}}$, and $\dfrac{d\,\text{raw}_\text{setosa}}{d b_3} = 1$ (the bent surfaces do not depend on $b_3$).
    - Observed **setosa**: $-\frac{1}{p_s}\cdot p_s(1 - p_s) = p_\text{setosa} - 1$.
    - Observed **virginica** (or versicolor): $-\frac{1}{p_{vi}}\cdot(-p_s\,p_{vi}) = p_\text{setosa}$.

    So for the whole training set, each term uses the setosa probability **of its own row**:

    $$\frac{d\,\text{Total CE}}{d b_3} = (p_{\text{setosa},1} - 1) + p_{\text{setosa},2} + p_{\text{setosa},3}, \qquad b_3^\text{new} = b_3 - \text{learning rate} \times \frac{d\,\text{Total CE}}{d b_3}$$

    The video starts at $b_3 = -2$ with learning rate 1. **Step through the gradient descent**: the pink curve is the total cross entropy for every $b_3$.
    """)
    return


@app.cell
def gd_controls(mo):
    gd_lr = mo.ui.slider(
        steps=[0.1, 0.3, 1.0, 2.0, 4.0],
        value=1.0,
        label="learning rate",
        show_value=True,
    )
    gd_start = mo.ui.slider(
        -4.0, 3.0, step=0.5, value=-2.0, label="start value of b₃", show_value=True
    )
    mo.hstack([gd_start, gd_lr], justify="start")
    return gd_lr, gd_start


@app.cell
def gd_run(TRAIN, TRAIN_Y, forward, gd_lr, gd_start, np, total_ce):
    def descend(b3, lr, steps=30):
        """Gradient descent on b3 with the cross entropy derivatives from the video."""
        _states = []
        for _ in range(steps + 1):
            _ps = np.array(
                [
                    forward(_pw, _sw, b3)[2][0]
                    for _pw, _sw in TRAIN[["petal", "sepal"]].to_numpy()
                ]
            )
            _terms = np.where(TRAIN_Y == 0, _ps - 1, _ps)
            _slope = float(_terms.sum())
            _states.append(
                {
                    "b3": float(b3),
                    "ce": float(total_ce(b3)),
                    "ps": _ps.round(4).tolist(),
                    "terms": _terms.round(4).tolist(),
                    "slope": _slope,
                    "step": lr * _slope,
                }
            )
            if abs(lr * _slope) < 1e-4:
                break
            b3 = b3 - lr * _slope
        return _states

    gd_states = descend(gd_start.value, gd_lr.value)
    _grid = np.linspace(-4.5, 3.5, 161)
    gd_curve = [[float(b), float(total_ce(b))] for b in _grid]
    return descend, gd_curve, gd_states


@app.cell
def gd_class(anywidget, traitlets):
    class B3Stepper(anywidget.AnyWidget):
        """Step through gradient descent on b3: curve, current point, tangent line."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 280, PL = 46, PR = 16, PT = 16, PB = 36;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", font: "12px sans-serif" }); el.appendChild(svg);
      const cap = document.createElement("div"); cap.style.font = "13px sans-serif"; el.appendChild(cap);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      let timer = null;
      const go = d => { const n = model.get("states").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ step", -1], ["step ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      play.onclick = () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; }
        if (model.get("i") >= model.get("states").length - 1) { model.set("i", 0); model.save_changes(); }
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= model.get("states").length - 1) { clearInterval(timer); timer = null; play.textContent = "▶ play"; return; } go(1); }, 600); };
      function draw() {
        const C = model.get("curve"), S = model.get("states"), i = Math.min(model.get("i"), S.length - 1), s = S[i];
        const xs = C.map(c => c[0]), x0 = Math.min(...xs), x1 = Math.max(...xs), y1 = 4.5;
        const sx = v => PL + (v - x0) / (x1 - x0) * (W - PL - PR), sy = v => PT + (1 - Math.min(v, y1) / y1) * (H - PT - PB);
        svg.innerHTML = "";
        for (let v = Math.ceil(x0); v <= x1; v++) { mk("line", { x1: sx(v), x2: sx(v), y1: PT, y2: H - PB, stroke: "rgba(128,128,128,0.2)" });
          mk("text", { x: sx(v), y: H - PB + 14, "text-anchor": "middle", fill: "currentColor" }).textContent = v; }
        for (let v = 0; v <= 4; v++) mk("text", { x: PL - 6, y: sy(v) + 4, "text-anchor": "end", fill: "currentColor" }).textContent = v;
        mk("text", { x: (W + PL) / 2, y: H - 4, "text-anchor": "middle", fill: "currentColor" }).textContent = "b₃";
        mk("text", { x: PL + 4, y: PT + 10, fill: "currentColor" }).textContent = "total cross entropy";
        mk("polyline", { points: C.map(c => `${sx(c[0])},${sy(c[1])}`).join(" "), fill: "none", stroke: "#e377c2", "stroke-width": 3 });
        S.slice(0, i).forEach(t => mk("circle", { cx: sx(t.b3), cy: sy(t.ce), r: 4, fill: "#999" }));
        const dx = 0.8; mk("line", { x1: sx(s.b3 - dx), y1: sy(s.ce - s.slope * dx), x2: sx(s.b3 + dx), y2: sy(s.ce + s.slope * dx), stroke: "#333", "stroke-dasharray": "5 3", "stroke-width": 2 });
        mk("circle", { cx: sx(s.b3), cy: sy(s.ce), r: 7, fill: "#59a14f", stroke: "#fff", "stroke-width": 2 });
        const t = s.terms;
        cap.innerHTML = `<b>step ${i}/${S.length - 1}</b> · b₃ = <b>${s.b3.toFixed(2)}</b> · total CE = <b>${s.ce.toFixed(2)}</b><br>` +
          `slope = (${s.ps[0].toFixed(2)} − 1) + ${s.ps[1].toFixed(2)} + ${s.ps[2].toFixed(2)} = <b>${s.slope.toFixed(2)}</b> · ` +
          `step size = ${model.get("lr")} × ${s.slope.toFixed(2)} = ${s.step.toFixed(2)} · next b₃ = ${s.b3.toFixed(2)} − (${s.step.toFixed(2)}) = <b>${(s.b3 - s.step).toFixed(2)}</b>`;
      }
      model.on("change:i", draw); model.on("change:states", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        states = traitlets.List(traitlets.Dict()).tag(sync=True)
        curve = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)
        lr = traitlets.Float(1.0).tag(sync=True)

    return (B3Stepper,)


@app.cell
def gd_stepper(B3Stepper, gd_curve, gd_lr, gd_states, mo):
    gd_stepper = mo.ui.anywidget(
        B3Stepper(states=gd_states, curve=gd_curve, lr=gd_lr.value)
    )
    gd_stepper
    return (gd_stepper,)


@app.cell
def gd_table(SPECIES, TRAIN, gd_states, gd_stepper, mo, pd):
    _i = min(gd_stepper.value["i"], len(gd_states) - 1)
    _s = gd_states[_i]
    mo.vstack(
        [
            mo.md(f"**Step {_i} in detail** (b₃ = {_s['b3']:.3f})"),
            mo.ui.table(
                pd.DataFrame(
                    {
                        "observed species": TRAIN["species"],
                        "predicted p(setosa)": [round(v, 3) for v in _s["ps"]],
                        "dCE/db₃ rule": [
                            "p(setosa) − 1" if sp == SPECIES[0] else "p(setosa)"
                            for sp in TRAIN["species"]
                        ],
                        "dCE/db₃": [round(v, 3) for v in _s["terms"]],
                    }
                ),
                selection=None,
            ),
            mo.md(
                f"Final b₃ after {len(gd_states) - 1} steps: **{gd_states[-1]['b3']:.2f}**, total cross entropy **{gd_states[-1]['ce']:.2f}**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Step 0 is the video: p(setosa) = **0.15, 0.04, 0.04**, slope **−0.77**, total CE **2.67**. Step 1 gives b₃ = **−1.23**. Press ⏭: b₃ stops near **−0.03**.
    2. Set the learning rate to **4**: the point jumps over the minimum and oscillates.
    3. Start at **b₃ = 3**: setosa is now too likely for the virginica and versicolor rows, the slope is positive and b₃ moves left.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "Raw outputs 1.43, −0.4, 0.23 go through ArgMax. The output is…",
            ["0.69, 0.10, 0.21", "1, 0, 0", "1.43, 0, 0"],
            "1, 0, 0",
        ),
        "q2": (
            "Why is ArgMax not used for backpropagation?",
            [
                "its derivative is 0 or undefined",
                "it is too slow",
                "its outputs do not add up to 1",
            ],
            "its derivative is 0 or undefined",
        ),
        "q3": (
            "Add 5 to every raw output. The SoftMax values…",
            ["all increase", "do not change", "become ArgMax"],
            "do not change",
        ),
        "q4": (
            "∂p_setosa / ∂raw_setosa equals…",
            ["p_setosa (1 − p_setosa)", "−p_setosa p_versicolor", "1"],
            "p_setosa (1 − p_setosa)",
        ),
        "q5": (
            "Observed species virginica, predicted p(virginica) = 0.58. Cross entropy?",
            ["0.18", "0.54", "0.42"],
            "0.54",
        ),
        "q6": (
            "For a very bad prediction (p near 0), compared with the squared residual, cross entropy has…",
            ["a much steeper slope", "a flatter slope", "the same slope"],
            "a much steeper slope",
        ),
        "q7": (
            "Observed setosa. dCE/db₃ (b₃ = setosa output bias) is…",
            ["p_setosa − 1", "p_setosa", "−1 / p_setosa"],
            "p_setosa − 1",
        ),
        "q8": (
            "b₃ = −2, slope −0.77, learning rate 1. New b₃?",
            ["−2.77", "−1.23", "−0.77"],
            "−1.23",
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

    | idea | formula | video example |
    |---|---|---|
    | multiple inputs | hidden = ReLU(w₁·petal + w₂·sepal + b): bent **surfaces** | top node at (0, 0): 1.6 |
    | multiple outputs | raw = Σ weight × hidden + bias: crinkled surfaces | iris (0.5, 0.37): versicolor 0.86 |
    | ArgMax | largest = 1, others = 0 | 1.43, −0.4, 0.23 → 1, 0, 0 |
    | SoftMax | $p_i = e^{\text{raw}_i} / \sum_j e^{\text{raw}_j}$ | → 0.69, 0.10, 0.21 |
    | SoftMax derivative | $\partial p_i/\partial \text{raw}_j = p_i(\delta_{ij} - p_j)$ | 0.21, −0.07, −0.15 |
    | cross entropy | $-\log p_\text{observed}$, total = sum over rows | 0.56 + 0.54 + 0.65 ≈ 1.75 |
    | CE vs squared residual | slope $-1/p$ vs $-2(1-p)$ | CE takes big steps for bad predictions |
    | $d\,\text{CE}/d b_3$ | $p_\text{setosa} - 1$ (setosa row), $p_\text{setosa}$ (other rows) | −2 → −1.23 → … → −0.03 |

    Train with SoftMax + cross entropy; classify new flowers with ArgMax.
    """)
    return


if __name__ == "__main__":
    app.run()
