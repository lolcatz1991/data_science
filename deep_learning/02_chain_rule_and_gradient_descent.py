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
            mo.md("# The chain rule and gradient descent: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/wl1myxrtQHQ" title="The Chain Rule, Clearly Explained" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on two StatQuest videos by Josh Starmer:
    [*The Chain Rule, Clearly Explained!!!*](https://youtu.be/wl1myxrtQHQ) and
    [*Gradient Descent, Step-by-Step*](https://youtu.be/sDv4f4s2SB8).

    A neural network has many parameters. To fit them, two tools are necessary.
    The **chain rule** gives the derivative of a function that is built from other functions.
    **Gradient descent** uses these derivatives to walk downhill on the loss, one step at a time.
    Previous notebook: `01_neural_network_basics.py`. Next notebook: `03_backpropagation.py`, which combines both tools.

    **Color language used throughout:** <span style="color:#6c5b7b">**purple = observed data**</span> ·
    <span style="color:#2a9d8f">**green = first function / the line**</span> ·
    <span style="color:#F18F01">**orange = second function / the loss curve**</span> ·
    <span style="color:#e4572e">**red = current value and its tangent (slope)**</span> ·
    <span style="color:#999">**gray = earlier steps**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "data": "#6c5b7b",
        "f1": "#2a9d8f",
        "f2": "#F18F01",
        "cur": "#e4572e",
        "ghost": "#999999",
    }

    # Gradient descent video: 3 people, weight (x) and height (y)
    GD_WEIGHT = np.array([0.5, 2.3, 2.9])
    GD_HEIGHT = np.array([1.4, 1.9, 3.2])

    def ssr(intercept, slope, x=GD_WEIGHT, y=GD_HEIGHT):
        """Sum of squared residuals for the line height = intercept + slope × weight."""
        _b = np.asarray(intercept, float)[..., None]
        _s = np.asarray(slope, float)[..., None]
        return ((y - (_b + _s * x)) ** 2).sum(-1)

    def gradient(intercept, slope, x=GD_WEIGHT, y=GD_HEIGHT):
        """d SSR / d intercept and d SSR / d slope (chain rule: 2 × residual × (−1) or (−weight))."""
        _r = y - (intercept + slope * x)
        return float(np.sum(-2 * _r)), float(np.sum(-2 * x * _r))

    def descend(
        start, lr, fit_slope, max_steps=1000, min_step=0.001, sample=None, seed=0
    ):
        """Gradient descent as in the video. Returns the list of (intercept, slope) and why it stopped.

        fit_slope=False keeps the slope fixed at start[1]. sample=k uses k random points per step (SGD)."""
        _rng = np.random.default_rng(seed)
        _b, _s = float(start[0]), float(start[1])
        path = [(_b, _s)]
        for _k in range(max_steps):
            if sample:
                _idx = _rng.choice(len(GD_WEIGHT), sample, replace=False)
                _gb, _gs = gradient(_b, _s, GD_WEIGHT[_idx], GD_HEIGHT[_idx])
                _gb, _gs = (
                    _gb * len(GD_WEIGHT) / sample,
                    _gs * len(GD_WEIGHT) / sample,
                )
            else:
                _gb, _gs = gradient(_b, _s)
            _step_b = _gb * lr
            _step_s = _gs * lr if fit_slope else 0.0
            _b, _s = _b - _step_b, _s - _step_s
            path.append((_b, _s))
            if not np.isfinite(_b) or abs(_b) + abs(_s) > 1e6:
                return path, "diverged"
            if max(abs(_step_b), abs(_step_s)) < min_step:
                return path, f"step size < {min_step}"
        return path, f"maximum of {max_steps} steps"

    # Least squares, the gold standard
    _X = np.c_[np.ones(3), GD_WEIGHT]
    LS_INTERCEPT, LS_SLOPE = (float(v) for v in np.linalg.lstsq(_X, GD_HEIGHT)[0])
    return (
        COLORS,
        GD_HEIGHT,
        GD_WEIGHT,
        LS_INTERCEPT,
        LS_SLOPE,
        descend,
        gradient,
        ssr,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The chain rule: derivatives of linked functions

    The video starts with two lines. Weight predicts height, and height predicts shoe size:

    $$\text{Height} = 2 \times \text{Weight}, \qquad \text{Shoe Size} = \tfrac14 \times \text{Height}$$

    A one-unit increase in weight gives a two-unit increase in height. A one-unit increase in height gives a ¼-unit increase in shoe size.
    Height **links** weight to shoe size, so the derivatives multiply:

    $$\frac{d\,\text{Shoe Size}}{d\,\text{Weight}} = \frac{d\,\text{Shoe Size}}{d\,\text{Height}} \times \frac{d\,\text{Height}}{d\,\text{Weight}} = \tfrac14 \times 2 = \tfrac12$$

    This product is the essence of the chain rule. It also works for curves.
    The second example: $\text{Hunger} = \text{Time}^2 + \tfrac12$ and $\text{Craves Ice Cream} = (\text{Hunger})^{1/2}$.
    Then $\frac{d\,\text{Craves}}{d\,\text{Time}} = \frac{1}{2\sqrt{\text{Hunger}}} \times 2\,\text{Time} = \frac{\text{Time}}{\sqrt{\text{Time}^2 + \frac12}}$.

    **Drag the red handle** on the input axis of the left graph. The value flows through the green function into the middle and then through the orange function.
    Each graph shows the tangent (red) at the current point. The box on the right multiplies the two slopes.
    """)
    return


@app.cell
def chain_class(anywidget, traitlets):
    class ChainWidget(anywidget.AnyWidget):
        """Two linked functions. Drag the input; see both tangents and the product of their slopes."""

        _esm = r"""
    const CHAINS = {
      shoe: { xn: "Weight", un: "Height", yn: "Shoe Size", xr: [0, 4], ur: [0, 8], yr: [0, 2],
              f1: x => 2 * x, d1: x => 2, f2: u => u / 4, d2: u => 0.25 },
      icecream: { xn: "Time since snack", un: "Hunger", yn: "Craves Ice Cream", xr: [0, 2], ur: [0, 4.5], yr: [0, 2.2],
              f1: x => x * x + 0.5, d1: x => 2 * x, f2: u => Math.sqrt(u), d2: u => 1 / (2 * Math.sqrt(u)) },
      residual: { xn: "Intercept", un: "Residual", yn: "Residual²", xr: [-1, 3], ur: [-2, 2], yr: [0, 4],
              f1: x => 3 - (x + 1 * 2), d1: x => -1, f2: u => u * u, d2: u => 2 * u },
    };
    function render({ model, el }) {
      const W = 720, H = 270, PW = 230, PH = 190, TOP = 20, L1 = 45, L2 = 330;
      const NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", font: "12px sans-serif" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const txt = (x, y, s, attrs = {}) => { const t = mk("text", Object.assign({ x, y, fill: "currentColor" }, attrs)); t.textContent = s; return t; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      let drag = false;
      function panel(left, xr, yr, f, d, xv, color, xn, yn) {
        const sx = v => left + (v - xr[0]) / (xr[1] - xr[0]) * PW;
        const sy = v => TOP + PH - (v - yr[0]) / (yr[1] - yr[0]) * PH;
        mk("rect", { x: left, y: TOP, width: PW, height: PH, fill: "rgba(128,128,128,0.06)", stroke: "rgba(128,128,128,0.4)" });
        if (yr[0] < 0 && yr[1] > 0) mk("line", { x1: left, x2: left + PW, y1: sy(0), y2: sy(0), stroke: "rgba(128,128,128,0.4)" });
        if (xr[0] < 0 && xr[1] > 0) mk("line", { x1: sx(0), x2: sx(0), y1: TOP, y2: TOP + PH, stroke: "rgba(128,128,128,0.4)" });
        txt(left + PW / 2, TOP + PH + 30, xn, { "text-anchor": "middle" });
        txt(left - 32, TOP + PH / 2, yn, { "text-anchor": "middle", transform: `rotate(-90 ${left - 32} ${TOP + PH / 2})` });
        for (const v of [xr[0], xr[1]]) txt(sx(v), TOP + PH + 14, +v.toFixed(1), { "text-anchor": "middle", "font-size": 10 });
        for (const v of [yr[0], yr[1]]) txt(left - 4, sy(v) + 4, +v.toFixed(1), { "text-anchor": "end", "font-size": 10 });
        const N = 80, pts = [];
        for (let k = 0; k < N; k++) { const x = xr[0] + k * (xr[1] - xr[0]) / (N - 1), y = f(x);
          if (y >= yr[0] - 0.01 && y <= yr[1] + 0.01) pts.push(`${sx(x)},${sy(y)}`); }
        mk("polyline", { points: pts.join(" "), fill: "none", stroke: color, "stroke-width": 3 });
        const y0 = f(xv), m = d(xv), dx = (xr[1] - xr[0]) * 0.22;
        const clip = v => Math.max(yr[0] - (yr[1] - yr[0]) * 0.05, Math.min(yr[1] + (yr[1] - yr[0]) * 0.05, v));
        mk("line", { x1: sx(xv - dx), y1: sy(clip(y0 - m * dx)), x2: sx(xv + dx), y2: sy(clip(y0 + m * dx)), stroke: "#e4572e", "stroke-width": 2, "stroke-dasharray": "5 3" });
        mk("line", { x1: sx(xv), x2: sx(xv), y1: TOP + PH, y2: sy(y0), stroke: "#999", "stroke-dasharray": "2 3" });
        mk("line", { x1: left, x2: sx(xv), y1: sy(y0), y2: sy(y0), stroke: "#999", "stroke-dasharray": "2 3" });
        mk("circle", { cx: sx(xv), cy: sy(y0), r: 6, fill: "#e4572e" });
        txt(left + 6, TOP + 14, `slope = ${m.toFixed(3)}`, { fill: "#e4572e", "font-weight": "bold" });
        return { sx, y0, m };
      }
      function draw() {
        const c = CHAINS[model.get("chain")], x = model.get("x");
        svg.innerHTML = "";
        const p1 = panel(L1, c.xr, c.ur, c.f1, c.d1, x, "#2a9d8f", c.xn, c.un);
        const p2 = panel(L2, c.ur, c.yr, c.f2, c.d2, p1.y0, "#F18F01", c.un, c.yn);
        // handle on the input axis
        const hx = p1.sx(x), hy = TOP + PH;
        const h = mk("polygon", { points: `${hx},${hy} ${hx - 10},${hy + 18} ${hx + 10},${hy + 18}`, fill: "#e4572e" });
        h.style.cursor = "ew-resize";
        h.addEventListener("pointerdown", e => { drag = true; svg.setPointerCapture(e.pointerId); });
        // the result box
        const bx = 585;
        txt(bx, 40, `${c.xn} = ${x.toFixed(2)}`, { "font-weight": "bold" });
        txt(bx, 60, `→ ${c.un} = ${p1.y0.toFixed(3)}`, { fill: "#2a9d8f" });
        txt(bx, 80, `→ ${c.yn} = ${c.f2(p1.y0).toFixed(3)}`, { fill: "#F18F01" });
        txt(bx, 120, "d out / d in =");
        txt(bx, 140, `${p2.m.toFixed(3)} × ${p1.m.toFixed(3)}`, { fill: "#e4572e" });
        txt(bx, 165, `= ${(p2.m * p1.m).toFixed(3)}`, { fill: "#e4572e", "font-size": 18, "font-weight": "bold" });
      }
      svg.addEventListener("pointermove", e => {
        if (!drag) return;
        const c = CHAINS[model.get("chain")], p = toSvg(e);
        const v = c.xr[0] + (p.x - L1) / PW * (c.xr[1] - c.xr[0]);
        model.set("x", Math.round(Math.max(c.xr[0], Math.min(c.xr[1], v)) * 100) / 100); draw();
      });
      const stop = () => { if (drag) { drag = false; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:x", draw); model.on("change:chain", draw); draw();
    }
    export default { render };
    """
        chain = traitlets.Unicode("shoe").tag(sync=True)
        x = traitlets.Float(1.0).tag(sync=True)

    return (ChainWidget,)


@app.cell
def chain_choice(mo):
    chain_choice = mo.ui.radio(
        options={
            "Weight → Height → Shoe Size": "shoe",
            "Time → Hunger → Craves Ice Cream": "icecream",
            "Intercept → Residual → Residual²": "residual",
        },
        value="Weight → Height → Shoe Size",
        label="example from the video",
        inline=True,
    )
    chain_choice
    return (chain_choice,)


@app.cell
def chain_widget(ChainWidget, chain_choice, mo):
    chain_widget = mo.ui.anywidget(
        ChainWidget(
            chain=chain_choice.value,
            x={"shoe": 1.0, "icecream": 1.0, "residual": 0.0}[chain_choice.value],
        )
    )
    chain_widget
    return (chain_widget,)


@app.cell
def chain_check(chain_choice, chain_widget, mo, np):
    _funcs = {
        "shoe": (lambda x: 2 * x, lambda u: u / 4),
        "icecream": (lambda x: x**2 + 0.5, lambda u: np.sqrt(u)),
        "residual": (lambda x: 3 - (x + 1 * 2), lambda u: u**2),
    }
    _f1, _f2 = _funcs[chain_choice.value]
    _x = chain_widget.value["x"]
    _h = 1e-6
    _numeric = (_f2(_f1(_x + _h)) - _f2(_f1(_x - _h))) / (2 * _h)
    mo.md(
        f"Python check: the composed function $f_2(f_1(x))$ is differentiated **numerically** at $x = {_x:.2f}$, "
        f"without the chain rule: slope = **{_numeric:.3f}**. It agrees with the product of the two tangent slopes."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. In the shoe-size example, drag the handle anywhere. The product stays **2 × ¼ = 0.5**, because both functions are straight lines.
    2. Switch to the ice-cream example. Near Time = 0 the craving barely changes; at Time = 2 the slope is close to 1. Compare with $\\text{Time} / \\sqrt{\\text{Time}^2 + 1/2}$.
    3. Switch to the residual example and drag the intercept to the point where the product is **0**. That is the best intercept (section 2).
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The "stuff inside" trick and the squared residual

    Usually, one equation is "jammed" into the other: $\text{Craves} = \sqrt{\text{Time}^2 + \tfrac12}$.
    Put parentheses around the **stuff inside** and apply the chain rule to "outer function of the stuff inside".

    The last example of the video fits a line $\text{Height} = \text{intercept} + 1 \times \text{Weight}$ to **one** person, and only the intercept can change.
    The residual links the intercept to the squared residual:

    $$\frac{d\,\text{Residual}^2}{d\,\text{intercept}} = \frac{d\,\text{Residual}^2}{d\,\text{Residual}} \times \frac{d\,\text{Residual}}{d\,\text{intercept}} = 2 \times \text{Residual} \times (-1) = -2\,(\text{Observed} - (\text{intercept} + 1 \times \text{Weight}))$$

    The derivative of the residual is $-1$: the residual $\text{Observed} - \text{intercept} - 1 \times \text{Weight}$ falls by one for each unit of intercept.
    Setting the derivative to 0 gives the best intercept. The video shows the person only on screen and finds **intercept = 1**.
    This notebook uses the reconstructed person **Weight = 2, Height = 3**, which gives the same answer: $-2(3 - \text{intercept} - 2) = 0 \Rightarrow \text{intercept} = 1$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Gradient descent for one parameter: the intercept

    The gradient descent video uses three people (weight, height): **(0.5, 1.4)**, **(2.3, 1.9)** and **(2.9, 3.2)**.
    The slope is fixed at the least-squares value **0.64**. Only the intercept is fitted. The loss is the **sum of squared residuals** (SSR):

    $$\text{SSR} = \big(1.4 - (\text{intercept} + 0.64 \times 0.5)\big)^2 + \big(1.9 - (\text{intercept} + 0.64 \times 2.3)\big)^2 + \big(3.2 - (\text{intercept} + 0.64 \times 2.9)\big)^2$$

    The chain rule gives the derivative of each part, $-2 \times (\text{residual})$, so

    $$\frac{d\,\text{SSR}}{d\,\text{intercept}} = -2\big(1.4 - (\text{intercept} + 0.32)\big) - 2\big(1.9 - (\text{intercept} + 1.472)\big) - 2\big(3.2 - (\text{intercept} + 1.856)\big)$$

    One step of gradient descent:

    $$\text{Step Size} = \text{Slope} \times \text{Learning Rate}, \qquad \text{New Intercept} = \text{Old Intercept} - \text{Step Size}$$

    It stops when the step size is smaller than **0.001**, or after **1000** steps.
    Least squares would solve $d\,\text{SSR}/d\,\text{intercept} = 0$ directly. Gradient descent is useful because it also works when that equation cannot be solved.
    """)
    return


@app.cell
def curve_class(anywidget, traitlets):
    class CurveDescent(anywidget.AnyWidget):
        """Left: the data and the current line. Right: SSR vs intercept with the steps taken so far."""

        _esm = r"""
    function render({ model, el }) {
      const W = 720, H = 280, TOP = 20, PH = 200, L1 = 45, PW1 = 230, L2 = 340, PW2 = 360;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", font: "12px sans-serif" });
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; el.appendChild(cap);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const txt = (x, y, s, attrs = {}) => { const t = mk("text", Object.assign({ x, y, fill: "currentColor" }, attrs)); t.textContent = s; return t; };
      let timer = null;
      const go = d => { const n = model.get("path").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀ step", -1], ["step ▶", 1], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      const halt = () => { clearInterval(timer); timer = null; play.textContent = "▶ play"; };
      play.onclick = () => { if (timer) return halt();
        if (model.get("i") >= model.get("path").length - 1) { model.set("i", 0); model.save_changes(); }
        play.textContent = "⏸ pause";
        timer = setInterval(() => { if (model.get("i") >= model.get("path").length - 1) return halt(); go(1); }, 350); };
      function draw() {
        const P = model.get("path"), i = model.get("i"), b = P[i][0], slope = model.get("slope");
        const xs = model.get("xs"), ys = model.get("ys"), cx = model.get("curve_x"), cy = model.get("curve_y");
        svg.innerHTML = "";
        // data panel
        const dx = v => L1 + v / 3.5 * PW1, dy = v => TOP + PH - v / 4 * PH;
        mk("rect", { x: L1, y: TOP, width: PW1, height: PH, fill: "rgba(128,128,128,0.06)", stroke: "rgba(128,128,128,0.4)" });
        txt(L1 + PW1 / 2, TOP + PH + 30, "Weight", { "text-anchor": "middle" });
        txt(12, TOP + PH / 2, "Height", { "text-anchor": "middle", transform: `rotate(-90 12 ${TOP + PH / 2})` });
        for (const v of [0, 1, 2, 3]) txt(dx(v), TOP + PH + 14, v, { "text-anchor": "middle", "font-size": 10 });
        for (const v of [0, 1, 2, 3, 4]) txt(L1 - 4, dy(v) + 4, v, { "text-anchor": "end", "font-size": 10 });
        const cl = v => Math.max(-0.5, Math.min(4.5, v));
        if (i > 0) { const bp = P[i - 1][0]; mk("line", { x1: dx(0), y1: dy(cl(bp)), x2: dx(3.5), y2: dy(cl(bp + slope * 3.5)), stroke: "#999", "stroke-width": 2, "stroke-dasharray": "4 3" }); }
        mk("line", { x1: dx(0), y1: dy(cl(b)), x2: dx(3.5), y2: dy(cl(b + slope * 3.5)), stroke: "#2a9d8f", "stroke-width": 3 });
        xs.forEach((x, k) => {
          mk("line", { x1: dx(x), x2: dx(x), y1: dy(ys[k]), y2: dy(cl(b + slope * x)), stroke: "#e4572e", "stroke-width": 2, opacity: 0.7 });
          mk("circle", { cx: dx(x), cy: dy(ys[k]), r: 6, fill: "#6c5b7b" });
        });
        // SSR panel
        const bmin = cx[0], bmax = cx[cx.length - 1], smax = Math.max(...cy);
        const sx = v => L2 + (v - bmin) / (bmax - bmin) * PW2, sy = v => TOP + PH - Math.min(v, smax * 1.05) / (smax * 1.05) * PH;
        mk("rect", { x: L2, y: TOP, width: PW2, height: PH, fill: "rgba(128,128,128,0.06)", stroke: "rgba(128,128,128,0.4)" });
        txt(L2 + PW2 / 2, TOP + PH + 30, "Intercept", { "text-anchor": "middle" });
        txt(L2 + 6, TOP + 14, "Sum of squared residuals", {});
        for (let k = 0; k <= 4; k++) { const v = bmin + k * (bmax - bmin) / 4; txt(sx(v), TOP + PH + 14, +v.toFixed(2), { "text-anchor": "middle", "font-size": 10 }); }
        mk("polyline", { points: cx.map((x, k) => `${sx(x)},${sy(cy[k])}`).join(" "), fill: "none", stroke: "#F18F01", "stroke-width": 3 });
        const ssr = v => xs.reduce((s, x, k) => s + (ys[k] - (v + slope * x)) ** 2, 0);
        const inside = v => v >= bmin && v <= bmax;
        for (let k = 0; k < i; k++) {
          const a = P[k][0], c = P[k + 1][0];
          if (inside(a) && inside(c)) mk("line", { x1: sx(a), y1: sy(ssr(a)), x2: sx(c), y2: sy(ssr(c)), stroke: "#999", "stroke-width": 1.5 });
          if (inside(a)) mk("circle", { cx: sx(a), cy: sy(ssr(a)), r: 4, fill: "#999" });
        }
        const g = xs.reduce((s, x, k) => s - 2 * (ys[k] - (b + slope * x)), 0);
        if (inside(b)) {
          const w = (bmax - bmin) * 0.15;
          mk("line", { x1: sx(b - w), y1: sy(Math.max(0, ssr(b) - g * w)), x2: sx(b + w), y2: sy(Math.max(0, ssr(b) + g * w)), stroke: "#e4572e", "stroke-width": 2, "stroke-dasharray": "5 3" });
          mk("circle", { cx: sx(b), cy: sy(ssr(b)), r: 7, fill: "#e4572e" });
        } else {
          txt(L2 + PW2 / 2, TOP + PH / 2, "intercept left the plot: " + b.toExponential(2), { "text-anchor": "middle", fill: "#e4572e", "font-weight": "bold" });
        }
        const lr = model.get("lr");
        cap.innerHTML = `<b>step ${i}/${P.length - 1}</b> · intercept = <b>${b.toFixed(3)}</b> · slope of the curve = ${g.toFixed(3)} · ` +
          `step size = ${g.toFixed(3)} × ${lr} = <b>${(g * lr).toFixed(4)}</b> · SSR = ${ssr(b).toFixed(3)}` +
          (i === P.length - 1 ? ` · <i>stopped: ${model.get("reason")}</i>` : "");
      }
      model.on("change:i", draw); model.on("change:path", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        path = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)
        xs = traitlets.List(traitlets.Float()).tag(sync=True)
        ys = traitlets.List(traitlets.Float()).tag(sync=True)
        slope = traitlets.Float(0.64).tag(sync=True)
        lr = traitlets.Float(0.1).tag(sync=True)
        curve_x = traitlets.List(traitlets.Float()).tag(sync=True)
        curve_y = traitlets.List(traitlets.Float()).tag(sync=True)
        reason = traitlets.Unicode("").tag(sync=True)

    return (CurveDescent,)


@app.cell
def curve_controls(mo):
    lr1 = mo.ui.slider(
        steps=[0.01, 0.03, 0.1, 0.2, 0.3, 0.33, 0.35, 0.4],
        value=0.1,
        label="learning rate",
        show_value=True,
    )
    start1 = mo.ui.slider(
        -1.0, 3.0, step=0.25, value=0.0, label="initial intercept", show_value=True
    )
    mo.hstack([lr1, start1], justify="start")
    return lr1, start1


@app.cell
def curve_widget(CurveDescent, GD_HEIGHT, GD_WEIGHT, descend, lr1, mo, np, ssr, start1):
    curve_path, _reason = descend((start1.value, 0.64), lr1.value, fit_slope=False)
    _cx = np.linspace(-1.0, 3.0, 121)
    curve_widget = mo.ui.anywidget(
        CurveDescent(
            path=[[float(b), float(s)] for b, s in curve_path],
            xs=GD_WEIGHT.tolist(),
            ys=GD_HEIGHT.tolist(),
            slope=0.64,
            lr=lr1.value,
            curve_x=_cx.tolist(),
            curve_y=ssr(_cx, 0.64).tolist(),
            reason=_reason,
        )
    )
    curve_widget
    return curve_path, curve_widget


@app.cell
def curve_table(curve_path, gradient, lr1, mo, pd):
    _rows = []
    for _k, (_b, _s) in enumerate(curve_path[:12]):
        _g = gradient(_b, _s)[0]
        _rows.append(
            {
                "step": _k,
                "intercept": round(_b, 4),
                "slope of SSR curve": round(_g, 4),
                "step size": round(_g * lr1.value, 5),
            }
        )
    mo.vstack(
        [
            mo.md(
                f"**First steps** (learning rate {lr1.value}; {len(curve_path) - 1} steps in total)"
            ),
            mo.ui.table(pd.DataFrame(_rows), selection=None, page_size=12),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Learning rate **0.1**, start at **0**: step through. The video's numbers appear: slope **−5.7**, intercept **0.57**, then **0.8**, **0.89**, **0.92**, **0.94**, **0.95**. Big steps far away, baby steps close to the bottom.
    2. Learning rate **0.01**: the steps are tiny. Gradient descent needs many more steps to reach 0.95.
    3. Learning rate **0.3**: the intercept jumps over the minimum and back. At **0.35** each jump is bigger than the last: gradient descent **diverges**. (For this curve, the limit is 1/3.)
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Predict the next intercept

    Use the stepper above to go to any step (learning rate and start as you like). Then compute the next intercept by hand from the caption:
    $\text{New Intercept} = \text{Old Intercept} - \text{Slope} \times \text{Learning Rate}$. Lock in the guess to compare.
    """)
    return


@app.cell
def predict_controls(mo):
    guess = mo.ui.number(
        start=-1e6, stop=1e6, step=0.001, value=0.0, label="next intercept"
    )
    lock = mo.ui.run_button(label="Lock in guess")
    mo.hstack([guess, lock], justify="start")
    return guess, lock


@app.cell
def predict_reveal(curve_path, curve_widget, gradient, guess, lock, lr1, mo):
    _i = curve_widget.value["i"]
    _b = curve_path[_i][0]
    mo.stop(
        not lock.value,
        mo.md(
            f"_Current step {_i}, intercept {_b:.3f}. Make a guess for step {_i + 1}, then lock it in._"
        ),
    )
    _g = gradient(_b, 0.64)[0]
    _true = _b - _g * lr1.value
    _err = abs(guess.value - _true)
    mo.md(
        f"From intercept **{_b:.4f}**: slope = {_g:.4f}, step size = {_g:.4f} × {lr1.value} = {_g * lr1.value:.4f}, "
        f"new intercept = **{_true:.4f}**. The guess was off by {_err:.4f} {'🎯' if _err < 0.01 else ''}"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Two parameters: intercept and slope

    Now gradient descent fits the intercept **and** the slope. Each part of the SSR gets two derivatives.
    For the derivative with respect to the slope, the chain rule gives $-\text{Weight}$ as the inner derivative (the intercept is a constant):

    $$\frac{\partial\,\text{SSR}}{\partial\,\text{intercept}} = \sum_i -2\,\big(\text{Height}_i - (\text{intercept} + \text{slope} \times \text{Weight}_i)\big)$$
    $$\frac{\partial\,\text{SSR}}{\partial\,\text{slope}} = \sum_i -2 \times \textbf{Weight}_i\,\big(\text{Height}_i - (\text{intercept} + \text{slope} \times \text{Weight}_i)\big)$$

    Two or more derivatives of the same function form a **gradient**. Gradient descent steps against the gradient, hence the name.
    The video starts at intercept 0, slope 1, with learning rate **0.01**. The learning rate 0.1 from section 2 does not work here.
    The valley floor is very flat, so with learning rate 0.01 steps of 0.001 occur long before the minimum (at about (0.86, 0.68)).
    This section therefore uses the "or smaller" option of the video: the minimum step size is **0.00001**.

    The map shows the SSR for each (intercept, slope) pair: darker means lower. **Click on the map** to choose a different start point. Then press play.
    """)
    return


@app.cell
def surface_class(anywidget, traitlets):
    class SurfaceDescent(anywidget.AnyWidget):
        """SSR over (intercept, slope) as a heat map with contour-like bands. Click to set the start."""

        _esm = r"""
    function render({ model, el }) {
      const W = 560, H = 400, L = 50, T = 15, PW = 480, PH = 330;
      const NS = "http://www.w3.org/2000/svg";
      const ctl = document.createElement("div"); el.appendChild(ctl);
      const svg = document.createElementNS(NS, "svg"); el.appendChild(svg);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", font: "12px sans-serif", cursor: "crosshair" });
      const cap = document.createElement("div"); cap.style.font = "14px sans-serif"; el.appendChild(cap);
      const mk = (tag, attrs, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
      const txt = (x, y, s, attrs = {}) => { const t = mk("text", Object.assign({ x, y, fill: "currentColor" }, attrs)); t.textContent = s; return t; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      let timer = null;
      const go = d => { const n = model.get("path").length; model.set("i", Math.max(0, Math.min(n - 1, model.get("i") + d))); model.save_changes(); };
      for (const [t, d] of [["⏮", -1e9], ["◀", -1], ["▶", 1], ["+10", 10], ["⏭", 1e9]]) {
        const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "4px"; b.onclick = () => go(d); ctl.appendChild(b); }
      const play = document.createElement("button"); play.textContent = "▶ play"; ctl.appendChild(play);
      const halt = () => { clearInterval(timer); timer = null; play.textContent = "▶ play"; };
      play.onclick = () => { if (timer) return halt();
        if (model.get("i") >= model.get("path").length - 1) { model.set("i", 0); model.save_changes(); }
        play.textContent = "⏸ pause";
        timer = setInterval(() => { const n = model.get("path").length; if (model.get("i") >= n - 1) return halt(); go(Math.max(1, Math.ceil(n / 120))); }, 60); };
      const br = () => model.get("b_range"), sr = () => model.get("s_range");
      const sx = v => L + (v - br()[0]) / (br()[1] - br()[0]) * PW, sy = v => T + PH - (v - sr()[0]) / (sr()[1] - sr()[0]) * PH;
      svg.addEventListener("click", e => {
        const p = toSvg(e); if (p.x < L || p.x > L + PW || p.y < T || p.y > T + PH) return;
        const b = br()[0] + (p.x - L) / PW * (br()[1] - br()[0]), s = sr()[0] + (T + PH - p.y) / PH * (sr()[1] - sr()[0]);
        halt(); model.set("start", [Math.round(b * 100) / 100, Math.round(s * 100) / 100]); model.save_changes();
      });
      function draw() {
        const G = model.get("grid"), P = model.get("path"), i = model.get("i"), best = model.get("best");
        const ny = G.length, nx = G[0].length, cw = PW / nx, ch = PH / ny;
        let lo = Infinity, hi = -Infinity; G.forEach(r => r.forEach(v => { lo = Math.min(lo, v); hi = Math.max(hi, v); }));
        svg.innerHTML = "";
        G.forEach((row, r) => row.forEach((v, c) => {
          const t = (v - lo) / (hi - lo), band = Math.floor(t * 12) / 12;
          mk("rect", { x: L + c * cw, y: T + PH - (r + 1) * ch, width: cw + 0.5, height: ch + 0.5,
                       fill: `rgba(241,143,1,${0.08 + 0.85 * band})` });
        }));
        mk("rect", { x: L, y: T, width: PW, height: PH, fill: "none", stroke: "rgba(128,128,128,0.6)" });
        for (let k = 0; k <= 4; k++) {
          const b = br()[0] + k * (br()[1] - br()[0]) / 4, s = sr()[0] + k * (sr()[1] - sr()[0]) / 4;
          txt(sx(b), T + PH + 14, +b.toFixed(2), { "text-anchor": "middle", "font-size": 10 });
          txt(L - 4, sy(s) + 4, +s.toFixed(2), { "text-anchor": "end", "font-size": 10 });
        }
        txt(L + PW / 2, T + PH + 32, "Intercept", { "text-anchor": "middle" });
        txt(14, T + PH / 2, "Slope", { "text-anchor": "middle", transform: `rotate(-90 14 ${T + PH / 2})` });
        mk("text", { x: sx(best[0]), y: sy(best[1]) + 5, "text-anchor": "middle", "font-size": 16, fill: "#6c5b7b" }).textContent = "✚";
        const inb = p => p[0] >= br()[0] && p[0] <= br()[1] && p[1] >= sr()[0] && p[1] <= sr()[1];
        const clamp = p => [Math.max(br()[0], Math.min(br()[1], p[0])), Math.max(sr()[0], Math.min(sr()[1], p[1]))];
        const pts = P.slice(0, i + 1).map(clamp).map(p => `${sx(p[0])},${sy(p[1])}`).join(" ");
        mk("polyline", { points: pts, fill: "none", stroke: "#555", "stroke-width": 1.5 });
        const every = Math.max(1, Math.ceil(i / 60));
        for (let k = 0; k < i; k += every) { const p = clamp(P[k]); mk("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 2.5, fill: "#999" }); }
        const cur = P[i], cc = clamp(cur);
        mk("circle", { cx: sx(cc[0]), cy: sy(cc[1]), r: 7, fill: "#e4572e", stroke: inb(cur) ? "white" : "black", "stroke-width": 2 });
        cap.innerHTML = `<b>step ${i}/${P.length - 1}</b> · intercept = <b>${cur[0].toPrecision(4)}</b> · slope = <b>${cur[1].toPrecision(4)}</b>` +
          (inb(cur) ? "" : " · <b style='color:#e4572e'>off the map</b>") +
          (i === P.length - 1 ? ` · <i>stopped: ${model.get("reason")}</i>` : "") + " · ✚ = least squares";
      }
      model.on("change:i", draw); model.on("change:path", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        grid = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        path = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        i = traitlets.Int(0).tag(sync=True)
        start = traitlets.List(traitlets.Float(), [0.0, 1.0]).tag(sync=True)
        b_range = traitlets.List(traitlets.Float(), [-1.0, 3.0]).tag(sync=True)
        s_range = traitlets.List(traitlets.Float(), [-0.5, 1.8]).tag(sync=True)
        best = traitlets.List(traitlets.Float(), [0.95, 0.64]).tag(sync=True)
        reason = traitlets.Unicode("").tag(sync=True)

    return (SurfaceDescent,)


@app.cell
def surface_controls(mo):
    lr2 = mo.ui.slider(
        steps=[0.001, 0.003, 0.01, 0.03, 0.05, 0.06, 0.065, 0.1],
        value=0.01,
        label="learning rate",
        show_value=True,
    )
    sgd = mo.ui.checkbox(
        label="stochastic: use 1 random person per step (gradient × 3)"
    )
    mo.hstack([lr2, sgd], justify="start")
    return lr2, sgd


@app.cell
def surface_start(mo):
    # Start point in its own state so that a click on the map survives a change of learning rate
    get_start, set_start = mo.state([0.0, 1.0])
    return get_start, set_start


@app.cell
def surface_widget(
    LS_INTERCEPT,
    LS_SLOPE,
    SurfaceDescent,
    descend,
    get_start,
    lr2,
    mo,
    np,
    sgd,
    ssr,
):
    _start = get_start()
    surface_path, surface_reason = descend(
        _start,
        lr2.value,
        fit_slope=True,
        sample=1 if sgd.value else None,
        min_step=1e-5,
    )
    _B, _S = np.meshgrid(np.linspace(-1, 3, 48), np.linspace(-0.5, 1.8, 36))
    _grid = np.log1p(ssr(_B, _S))
    surface_widget = mo.ui.anywidget(
        SurfaceDescent(
            grid=_grid.round(4).tolist(),
            path=[[float(b), float(s)] for b, s in surface_path],
            start=list(_start),
            best=[LS_INTERCEPT, LS_SLOPE],
            reason=surface_reason,
        )
    )
    surface_widget
    return surface_path, surface_reason, surface_widget


@app.cell
def surface_click(get_start, set_start, surface_widget):
    # A click on the map changes "start"; store it so the path is recomputed from there
    if list(surface_widget.value["start"]) != list(get_start()):
        set_start(list(surface_widget.value["start"]))
    return


@app.cell
def surface_readout(
    LS_INTERCEPT, LS_SLOPE, gradient, lr2, mo, surface_path, surface_reason
):
    _b1, _s1 = surface_path[1] if len(surface_path) > 1 else surface_path[0]
    _b0, _s0 = surface_path[0]
    _gb, _gs = gradient(_b0, _s0)
    _bn, _sn = surface_path[-1]
    mo.vstack(
        [
            mo.md(
                f"First step from ({_b0:.2f}, {_s0:.2f}): gradient = ({_gb:.2f}, {_gs:.2f}), "
                f"step sizes = ({_gb * lr2.value:.4f}, {_gs * lr2.value:.4f}), new (intercept, slope) = (**{_b1:.4f}**, **{_s1:.4f}**)."
            ),
            mo.hstack(
                [
                    mo.stat(f"{len(surface_path) - 1}", label="steps", bordered=True),
                    mo.stat(
                        f"{_bn:.3g}",
                        label="final intercept",
                        caption=f"least squares {LS_INTERCEPT:.2f}",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_sn:.3g}",
                        label="final slope",
                        caption=f"least squares {LS_SLOPE:.2f}",
                        bordered=True,
                    ),
                    mo.stat(surface_reason, label="stopped because", bordered=True),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Learning rate **0.01** from (0, 1): press play. The path first runs down the steep side of the valley, then follows the flat valley floor to ✚ = (0.95, 0.64).
    2. Learning rate **0.1**: the path leaves the map within a few steps. This is why the video changes to 0.01 for two parameters.
    3. Learning rate **0.06**: it zigzags across the valley but still arrives. Between 0.06 and 0.065 lies the edge of divergence.
    4. Tick **stochastic**: every step uses one random person. The path is noisy and does not settle exactly on ✚ with a fixed learning rate, but each step is 3× cheaper.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The algorithm, and stochastic gradient descent

    1. Take the derivative of the loss function for each parameter in it: the **gradient**.
    2. Pick random values for the parameters.
    3. Plug the parameter values into the derivatives (the gradient).
    4. Calculate the step sizes: $\text{Step Size} = \text{Slope} \times \text{Learning Rate}$.
    5. Calculate the new parameters: $\text{New Parameter} = \text{Old Parameter} - \text{Step Size}$.

    Go back to step 3 until all step sizes are very small (for example < 0.001) or the maximum number of steps (for example 1000) is reached.
    The SSR is only one loss function. With a different loss, the algorithm stays the same.
    In practice, the learning rate can also start large and get smaller at each step.

    With millions of data points, each derivative is expensive. **Stochastic gradient descent** uses a randomly selected subset of the data at each step.
    The checkbox in section 3 shows the extreme case: a subset of one.
    """)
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
            "Height = 2 × Weight and Shoe Size = ¼ × Height. d Shoe Size / d Weight = ?",
            ["2.25", "0.5", "8"],
            "0.5",
        ),
        "q2": (
            "The chain rule says d y / d x through a link u is…",
            ["dy/du + du/dx", "dy/du × du/dx", "dy/du ÷ du/dx"],
            "dy/du × du/dx",
        ),
        "q3": (
            "d (Residual²) / d intercept, with Residual = Observed − (intercept + 1 × Weight), is…",
            ["2 × Residual", "−2 × Residual", "−1"],
            "−2 × Residual",
        ),
        "q4": (
            "Intercept 0.57, slope of the curve −2.3, learning rate 0.1. New intercept?",
            ["0.34", "0.80", "2.87"],
            "0.80",
        ),
        "q5": (
            "Why does gradient descent take big steps far from the minimum?",
            [
                "the learning rate grows",
                "the slope of the loss is far from 0 there",
                "it picks steps at random",
            ],
            "the slope of the loss is far from 0 there",
        ),
        "q6": (
            "Slope 0.009 and learning rate 0.1: what does gradient descent do?",
            [
                "it stops, because the step size 0.0009 < 0.001",
                "it takes a step of 0.009",
                "it doubles the learning rate",
            ],
            "it stops, because the step size 0.0009 < 0.001",
        ),
        "q7": (
            "With a learning rate that is too big…",
            [
                "the steps overshoot and can diverge",
                "it converges faster, always",
                "nothing changes",
            ],
            "the steps overshoot and can diverge",
        ),
        "q8": (
            "Stochastic gradient descent…",
            [
                "adds random noise to the parameters",
                "uses a random subset of the data at each step",
                "uses a random learning rate",
            ],
            "uses a random subset of the data at each step",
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
    | chain rule | $\frac{dy}{dx} = \frac{dy}{du} \times \frac{du}{dx}$ | $\tfrac14 \times 2 = \tfrac12$ (shoe size per weight) |
    | "stuff inside" | $\frac{d}{dx} g(\text{inside}) = g'(\text{inside}) \times \frac{d\,\text{inside}}{dx}$ | $\sqrt{\text{Time}^2 + \tfrac12}$ |
    | squared residual | $\frac{d\,\text{Residual}^2}{d\,\text{intercept}} = 2\,\text{Residual} \times (-1)$ | best intercept = 1 |
    | step size | $\text{Slope} \times \text{Learning Rate}$ | $-5.7 \times 0.1 = -0.57$ |
    | update | $\text{New} = \text{Old} - \text{Step Size}$ | 0 → 0.57 → 0.8 → 0.89 → 0.92 → 0.94 → 0.95 |
    | stop | step size < 0.001 or 1000 steps | |
    | gradient | all partial derivatives of the loss | (∂SSR/∂intercept, ∂SSR/∂slope) |
    | learning rate | too small: slow; too big: overshoot or diverge | 0.1 for 1 parameter, 0.01 for 2 |
    | stochastic GD | random subset of the data per step | for millions of data points |
    """)
    return


if __name__ == "__main__":
    app.run()
