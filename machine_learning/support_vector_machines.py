# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "scikit-learn",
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
    from sklearn.svm import SVC

    return SVC, alt, anywidget, mo, np, pd, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# Support Vector Machines: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/videoseries?list=PLblh5JKOoLUL3IJ4-yor0HzkqDQ3JmJkc" title="StatQuest SVM playlist" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on the **StatQuest Support Vector Machines playlist** by Josh Starmer: *Part 1 Main Ideas*, *Part 2 The Polynomial Kernel*, *Part 3 The Radial (RBF) Kernel* and *SVMs in Python from Start to Finish*.

    An SVM does three things: **start** with data in a low dimension, **move** it to a higher dimension, and **find a support vector classifier** that separates it there.
    A **kernel** does the middle step without really moving the data. In this notebook you drag thresholds, lift data into new dimensions and watch the kernels at work.

    **Color language used throughout:** <span style="color:#d1495b">**red = class 0 (not obese / not cured)**</span> ·
    <span style="color:#3c9d5d">**green = class 1 (obese / cured)**</span> ·
    <span style="color:#6c5b7b">**purple = threshold / classifier**</span> ·
    <span style="color:#2E86AB">**blue = margin**</span> ·
    <span style="color:#F18F01">**orange ring = support vector**</span>"""),
        ]
    )
    return


@app.cell
def helpers(np, pd):
    COLORS = {
        "c0": "#d1495b",
        "c1": "#3c9d5d",
        "clf": "#6c5b7b",
        "margin": "#2E86AB",
        "sv": "#F18F01",
    }

    def surface(model, xlim, ylim, n=70, transform=None):
        """Decision function on a grid, bucketed into class + margin zones for an altair heatmap."""
        _gx, _gy = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
        _pts = np.c_[_gx.ravel(), _gy.ravel()]
        _f = model.decision_function(transform(_pts) if transform else _pts)
        _zone = np.select(
            [_f < -1, _f < 0, _f < 1],
            ["class 0", "class 0, inside margin", "class 1, inside margin"],
            "class 1",
        )
        _dx, _dy = (xlim[1] - xlim[0]) / (n - 1), (ylim[1] - ylim[0]) / (n - 1)
        return pd.DataFrame(
            {
                "x": _pts[:, 0] - _dx / 2,
                "x2": _pts[:, 0] + _dx / 2,
                "y": _pts[:, 1] - _dy / 2,
                "y2": _pts[:, 1] + _dy / 2,
                "zone": _zone,
            }
        )

    ZONES = {
        "domain": [
            "class 0",
            "class 0, inside margin",
            "class 1, inside margin",
            "class 1",
        ],
        "range": ["#f3c5cb", "#fae6e9", "#e3f3e8", "#bfe3ca"],
    }
    return COLORS, ZONES, surface


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Thresholds, margins and the maximal margin classifier

    The video's first example: mice measured by **mass**. Red mice are not obese, green mice are obese. A **threshold** classifies a new mouse.

    A threshold close to one cluster is "lame": a new mouse that is clearly closer to the not-obese mice is still called obese.
    A better idea is to put the threshold **halfway between the edge observations** of the two clusters.
    The shortest distance from the observations to the threshold is the **margin**. The midpoint gives the largest margin, so this is the **maximal margin classifier**.

    **Drag the purple threshold** and watch the margin. Drag the mice, click a mouse to change its class, double-click to add or remove one.
    """)
    return


@app.cell
def line_widget_class(anywidget, traitlets):
    class LabeledLine(anywidget.AnyWidget):
        """1D points with class 0/1 and an optional draggable threshold."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, H = 150, PAD = 40, Y0 = 70;
      const NS = "http://www.w3.org/2000/svg";
      const bar = document.createElement("div"); bar.style.marginBottom = "4px"; el.appendChild(bar);
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const info = document.createElement("div"); info.style.fontFamily = "sans-serif"; info.style.fontSize = "14px"; el.appendChild(info);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const XMIN = () => model.get("xmin"), XMAX = () => model.get("xmax");
      const sx = v => PAD + (v - XMIN()) / (XMAX() - XMIN()) * (W - 2 * PAD);
      const ix = px => XMIN() + (px - PAD) / (W - 2 * PAD) * (XMAX() - XMIN());
      const snap = v => Math.round(v * 4) / 4;
      const show = model.get("show_threshold");
      const button = (t, fn) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "6px"; b.onclick = fn; bar.appendChild(b); };
      if (show) {
        button("snap to maximal margin", () => {
          const p = model.get("points"), a = p.filter(q => q[1] < 0.5).map(q => q[0]), b = p.filter(q => q[1] >= 0.5).map(q => q[0]);
          if (!a.length || !b.length) return;
          const m0 = Math.max(...a), m1 = Math.min(...b);
          if (m0 < m1) { model.set("threshold", (m0 + m1) / 2); model.save_changes(); }
          else { info.innerHTML = "<b>Not separable:</b> a red mouse sits right of a green one, so no threshold has zero errors."; }
        });
        button("add an outlier", () => { model.set("points", [...model.get("points"), [model.get("outlier"), 0]]); model.save_changes(); });
      }
      button("reset", () => { model.set("points", model.get("start")); model.set("threshold", model.get("start_threshold")); model.save_changes(); });
      let drag = -1, moved = false;
      function draw() {
        const pts = model.get("points"), t = model.get("threshold");
        svg.innerHTML = "";
        mk("line", { x1: PAD, x2: W - PAD, y1: Y0, y2: Y0, stroke: "#888", "stroke-width": 2 });
        for (let v = Math.ceil(XMIN()); v <= XMAX(); v += model.get("tick")) mk("text", { x: sx(v), y: Y0 + 36, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        mk("text", { x: W / 2, y: H - 4, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent = model.get("xlabel");
        if (show) {
          const d = pts.map(q => Math.abs(q[0] - t)), m = Math.min(...d);
          mk("rect", { x: sx(t - m), width: sx(t + m) - sx(t - m), y: Y0 - 30, height: 60, fill: "rgba(46,134,171,0.15)" });
          [t - m, t + m].forEach(v => mk("line", { x1: sx(v), x2: sx(v), y1: Y0 - 30, y2: Y0 + 30, stroke: "#2E86AB", "stroke-dasharray": "4,3", "stroke-width": 2 }));
          const errs = pts.filter(q => (q[0] >= t ? 1 : 0) !== (q[1] >= 0.5 ? 1 : 0)).length;
          info.innerHTML = `threshold <b>${t.toFixed(2)}</b> · margin <b style="color:#2E86AB">${m.toFixed(2)}</b> · misclassified <b>${errs}</b>`;
        }
        pts.forEach(([x, lab], i) => {
          const c = mk("circle", { cx: sx(x), cy: Y0, r: 10, fill: lab >= 0.5 ? "#3c9d5d" : "#d1495b", stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "pointer";
          c.addEventListener("pointerdown", e => { e.stopPropagation(); drag = i; moved = false; svg.setPointerCapture(e.pointerId); });
          c.addEventListener("dblclick", e => { e.stopPropagation(); const a = [...model.get("points")];
            if (a.length > 2) { a.splice(i, 1); model.set("points", a); model.save_changes(); } });
        });
        if (show) {
          const g = mk("polygon", { points: `${sx(t)},${Y0 - 38} ${sx(t) - 9},${Y0 - 52} ${sx(t) + 9},${Y0 - 52}`, fill: "#6c5b7b" });
          mk("line", { x1: sx(t), x2: sx(t), y1: Y0 - 38, y2: Y0 + 30, stroke: "#6c5b7b", "stroke-width": 3 });
          g.style.cursor = "ew-resize";
          g.addEventListener("pointerdown", e => { e.stopPropagation(); drag = "t"; svg.setPointerCapture(e.pointerId); });
        }
      }
      svg.addEventListener("dblclick", e => { const x = snap(ix(toSvg(e).x));
        model.set("points", [...model.get("points"), [x, 1]]); model.save_changes(); });
      svg.addEventListener("pointermove", e => {
        if (drag === -1) return;
        const x = Math.max(XMIN(), Math.min(XMAX(), snap(ix(toSvg(e).x))));
        if (drag === "t") { model.set("threshold", x); draw(); return; }
        const a = model.get("points").map(q => [...q]);
        if (x !== a[drag][0]) { moved = true; a[drag][0] = x; model.set("points", a); draw(); }
      });
      svg.addEventListener("pointerup", () => {
        if (drag === -1) return;
        if (drag !== "t" && !moved) { const a = model.get("points").map(q => [...q]); a[drag][1] = 1 - a[drag][1]; model.set("points", a); }
        drag = -1; model.save_changes(); draw();
      });
      model.on("change:points", draw); model.on("change:threshold", draw); draw();
    }
    export default { render };
    """
        points = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        start = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        threshold = traitlets.Float(0.0).tag(sync=True)
        start_threshold = traitlets.Float(0.0).tag(sync=True)
        outlier = traitlets.Float(0.0).tag(sync=True)
        show_threshold = traitlets.Bool(True).tag(sync=True)
        xmin = traitlets.Float(0.0).tag(sync=True)
        xmax = traitlets.Float(20.0).tag(sync=True)
        tick = traitlets.Float(2.0).tag(sync=True)
        xlabel = traitlets.Unicode("mass").tag(sync=True)

    return (LabeledLine,)


@app.cell
def mice(LabeledLine, mo):
    _start = [
        [2.0, 0],
        [3.5, 0],
        [4.5, 0],
        [6.0, 0],
        [12.0, 1],
        [13.0, 1],
        [14.5, 1],
        [16.0, 1],
    ]
    mice = mo.ui.anywidget(
        LabeledLine(
            points=_start,
            start=_start,
            threshold=7.0,
            start_threshold=7.0,
            outlier=11.0,
            xlabel="mouse mass  (red = not obese · green = obese)",
        )
    )
    mice
    return (mice,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Drag the threshold next to the red mice, then next to the green mice. The margin shrinks on both sides. **Snap to maximal margin** puts it in the middle.
    2. Press **add an outlier**: one red mouse now sits next to the green ones. Snap again: the maximal margin threshold moves right up to the green mice, and the margin is tiny.
       A new mouse that is clearly obese-ish would now be called not obese. **Maximal margin classifiers are very sensitive to outliers.**
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Soft margins: allow some mistakes

    The fix is to **allow misclassifications**. That is the bias–variance tradeoff: the maximal margin threshold has low bias but high variance (it follows one outlier),
    a threshold that ignores the outlier has a little more bias but much lower variance.

    When misclassifications are allowed, the distance from the observations to the threshold is a **soft margin**.
    A classifier with a soft margin is a **support vector classifier**. The observations **on the edge of and inside** the soft margin are the **support vectors**.

    How soft? In `scikit-learn` this is the parameter **C**: a **small C** allows many points inside the margin (wide, soft margin), a **large C** punishes every mistake (narrow margin, close to the maximal margin).
    The video picks the softness with **cross-validation**. Below, the support vector classifier is fitted to the mice above:
    """)
    return


@app.cell
def soft_c(mo):
    soft_c = mo.ui.slider(
        steps=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100, 1000],
        value=0.1,
        label="C (small = soft margin, large = hard margin)",
        show_value=True,
    )
    soft_c
    return (soft_c,)


@app.cell
def soft_fit(COLORS, SVC, alt, mice, mo, np, pd, soft_c):
    from sklearn.model_selection import LeaveOneOut, cross_val_score

    _x = np.array([p[0] for p in mice.value["points"]])
    _y = np.array([int(p[1] >= 0.5) for p in mice.value["points"]])
    mo.stop(len(set(_y)) < 2, mo.md("_Both classes need at least one mouse._"))
    _m = SVC(kernel="linear", C=soft_c.value).fit(_x[:, None], _y)
    _w, _b = float(_m.coef_[0, 0]), float(_m.intercept_[0])
    _t, _half = -_b / _w, 1 / abs(_w)
    _sv = set(_m.support_.tolist())
    _df = pd.DataFrame(
        {
            "mass": _x,
            "class": np.where(_y == 1, "obese", "not obese"),
            "support vector": [i in _sv for i in range(len(_x))],
            "row": 0,
        }
    )
    _band = pd.DataFrame({"a": [_t - _half], "b": [_t + _half]})
    _chart = (
        alt.Chart(_band)
        .mark_rect(color=COLORS["margin"], opacity=0.15)
        .encode(x=alt.X("a:Q", scale=alt.Scale(domain=[0, 20]), title="mass"), x2="b:Q")
        + alt.Chart(pd.DataFrame({"t": [_t]}))
        .mark_rule(color=COLORS["clf"], strokeWidth=3)
        .encode(x="t:Q")
        + alt.Chart(_df)
        .mark_point(size=500, color=COLORS["sv"], strokeWidth=3)
        .encode(x="mass:Q", y=alt.Y("row:Q", axis=None))
        .transform_filter(alt.datum["support vector"])
        + alt.Chart(_df)
        .mark_circle(size=180, opacity=1)
        .encode(
            x="mass:Q",
            y=alt.Y("row:Q", axis=None),
            color=alt.Color(
                "class:N",
                scale=alt.Scale(
                    domain=["not obese", "obese"], range=[COLORS["c0"], COLORS["c1"]]
                ),
            ),
            tooltip=["mass", "class", "support vector"],
        )
    ).properties(
        width="container", height=110, title="Support vector classifier (soft margin)"
    )
    _rows = []
    for _c in [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100, 1000]:
        _acc = cross_val_score(
            SVC(kernel="linear", C=_c), _x[:, None], _y, cv=LeaveOneOut()
        )
        _rows.append({"C": _c, "CV accuracy": float(_acc.mean())})
    _cv = pd.DataFrame(_rows)
    _cvchart = (
        alt.Chart(_cv)
        .mark_line(point=True, color=COLORS["clf"])
        .encode(
            x=alt.X("C:Q", scale=alt.Scale(type="log")),
            y=alt.Y("CV accuracy:Q", scale=alt.Scale(domain=[0, 1])),
        )
        + alt.Chart(pd.DataFrame({"C": [soft_c.value]}))
        .mark_rule(color=COLORS["sv"])
        .encode(x="C:Q")
    ).properties(
        width="container",
        height=160,
        title="Leave-one-out cross-validation accuracy for each C",
    )
    mo.vstack(
        [
            _chart,
            mo.hstack(
                [
                    mo.stat(f"{_t:.2f}", label="threshold", bordered=True),
                    mo.stat(
                        f"{2 * _half:.2f}", label="soft margin width", bordered=True
                    ),
                    mo.stat(f"{len(_sv)}", label="support vectors", bordered=True),
                    mo.stat(
                        f"{int((_m.predict(_x[:, None]) != _y).sum())}",
                        label="misclassified",
                        bordered=True,
                    ),
                ],
                justify="start",
            ),
            _cvchart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. With the outlier added above, use **C = 1000**: the threshold hugs the green mice, like the maximal margin classifier. Now try **C = 0.1**: the outlier is allowed to be wrong and the threshold moves back to the middle.
    2. Count the orange rings: every point inside or on the edge of the blue soft margin is a support vector. Points far away do not affect the threshold at all.
    3. The lower chart is what the video means by "use cross-validation to pick the soft margin": choose the C with the best accuracy on points the model did not see.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. More dimensions: lines, planes and hyperplanes

    With two measurements (mass and height) the support vector classifier is a **line**. With three (plus age) it is a **plane**.
    With four or more it is a **hyperplane**. Technically all of these are "flat affine subspaces" and all are hyperplanes, but the word is used when it can no longer be drawn.

    **Click** to add a point of the selected class, **drag** to move it, **double-click** a point to remove it.
    """)
    return


@app.cell
def plane_widget_class(anywidget, traitlets):
    class Points2D(anywidget.AnyWidget):
        """2D points with class labels; click empty space to add, drag to move, double-click to remove."""

        _esm = r"""
    function render({ model, el }) {
      const W = 420, H = 420, PAD = 24, LIM = 3;
      const NS = "http://www.w3.org/2000/svg";
      const bar = document.createElement("div"); bar.style.marginBottom = "4px"; el.appendChild(bar);
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", border: "1px solid rgba(128,128,128,0.4)", borderRadius: "6px" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const sx = v => PAD + (v + LIM) / (2 * LIM) * (W - 2 * PAD), sy = v => H - PAD - (v + LIM) / (2 * LIM) * (H - 2 * PAD);
      const ix = p => -LIM + (p - PAD) / (W - 2 * PAD) * 2 * LIM, iy = p => -LIM + (H - PAD - p) / (H - 2 * PAD) * 2 * LIM;
      let cls = 0;
      const b0 = document.createElement("button"), b1 = document.createElement("button");
      const paint = () => { b0.style.fontWeight = cls === 0 ? "bold" : "normal"; b1.style.fontWeight = cls === 1 ? "bold" : "normal";
        b0.textContent = (cls === 0 ? "● " : "○ ") + "add red"; b1.textContent = (cls === 1 ? "● " : "○ ") + "add green"; };
      b0.onclick = () => { cls = 0; paint(); }; b1.onclick = () => { cls = 1; paint(); }; paint();
      b0.style.color = "#d1495b"; b1.style.color = "#3c9d5d"; b0.style.marginRight = b1.style.marginRight = "6px";
      bar.append(b0, b1);
      const presets = model.get("presets");
      Object.keys(presets).forEach(k => { const b = document.createElement("button"); b.textContent = k; b.style.marginRight = "6px";
        b.onclick = () => { model.set("points", presets[k]); model.save_changes(); }; bar.appendChild(b); });
      let drag = -1, moved = false;
      function draw() {
        svg.innerHTML = "";
        mk("line", { x1: sx(-LIM), x2: sx(LIM), y1: sy(0), y2: sy(0), stroke: "rgba(128,128,128,0.3)" });
        mk("line", { x1: sx(0), x2: sx(0), y1: sy(-LIM), y2: sy(LIM), stroke: "rgba(128,128,128,0.3)" });
        model.get("points").forEach(([x, y, lab], i) => {
          const c = mk("circle", { cx: sx(x), cy: sy(y), r: 8, fill: lab >= 0.5 ? "#3c9d5d" : "#d1495b", stroke: "#fff", "stroke-width": 2 });
          c.style.cursor = "grab";
          c.addEventListener("pointerdown", e => { e.stopPropagation(); drag = i; moved = false; svg.setPointerCapture(e.pointerId); });
          c.addEventListener("dblclick", e => { e.stopPropagation(); const a = [...model.get("points")];
            if (a.length > 2) { a.splice(i, 1); model.set("points", a); model.save_changes(); } });
        });
      }
      svg.addEventListener("pointerdown", e => { if (drag !== -1) return; const p = toSvg(e);
        model.set("points", [...model.get("points"), [Math.round(ix(p.x) * 10) / 10, Math.round(iy(p.y) * 10) / 10, cls]]); model.save_changes(); });
      svg.addEventListener("pointermove", e => {
        if (drag === -1) return; const p = toSvg(e), a = model.get("points").map(q => [...q]);
        a[drag][0] = Math.max(-LIM, Math.min(LIM, Math.round(ix(p.x) * 10) / 10));
        a[drag][1] = Math.max(-LIM, Math.min(LIM, Math.round(iy(p.y) * 10) / 10));
        moved = true; model.set("points", a); draw();
      });
      svg.addEventListener("pointerup", () => { if (drag === -1) return; drag = -1; if (moved) model.save_changes(); draw(); });
      model.on("change:points", draw); draw();
    }
    export default { render };
    """
        points = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        presets = traitlets.Dict().tag(sync=True)

    return (Points2D,)


@app.cell
def plane_presets(np):
    def _blob(rng, cx, cy, n, s, lab):
        return [
            [
                round(float(rng.normal(cx, s)), 1),
                round(float(rng.normal(cy, s)), 1),
                lab,
            ]
            for _ in range(n)
        ]

    _r = np.random.default_rng(4)
    PRESETS = {
        "two clusters": _blob(_r, -1.2, -1.0, 12, 0.5, 0)
        + _blob(_r, 1.2, 1.0, 12, 0.5, 1),
        "overlap": _blob(_r, -0.6, -0.5, 15, 0.8, 0) + _blob(_r, 0.6, 0.5, 15, 0.8, 1),
        "ring": [
            [round(2.2 * float(np.cos(a)), 1), round(2.2 * float(np.sin(a)), 1), 0]
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ]
        + _blob(_r, 0, 0, 12, 0.5, 1),
        "XOR": _blob(_r, -1.3, -1.3, 7, 0.4, 0)
        + _blob(_r, 1.3, 1.3, 7, 0.4, 0)
        + _blob(_r, -1.3, 1.3, 7, 0.4, 1)
        + _blob(_r, 1.3, -1.3, 7, 0.4, 1),
    }
    return (PRESETS,)


@app.cell
def plane(PRESETS, Points2D, mo):
    plane = mo.ui.anywidget(Points2D(points=PRESETS["two clusters"], presets=PRESETS))
    plane_c = mo.ui.slider(
        steps=[0.01, 0.1, 1, 10, 100, 1000], value=1, label="C", show_value=True
    )
    return plane, plane_c


@app.cell
def plane_fit(COLORS, SVC, ZONES, alt, mo, np, pd, plane, plane_c, surface):
    _P = np.array(plane.value["points"])
    _ok = len(_P) > 1 and len(set(_P[:, 2].astype(int))) == 2
    if _ok:
        _X, _y = _P[:, :2], _P[:, 2].astype(int)
        _m = SVC(kernel="linear", C=plane_c.value).fit(_X, _y)
        _sv = pd.DataFrame(_X[_m.support_], columns=["x", "y"])
        _pts = pd.DataFrame(
            {"x": _X[:, 0], "y": _X[:, 1], "class": np.where(_y == 1, "1", "0")}
        )
        _chart = (
            alt.Chart(surface(_m, (-3, 3), (-3, 3)))
            .mark_rect()
            .encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[-3, 3]), title="mass (scaled)"),
                x2="x2:Q",
                y=alt.Y(
                    "y:Q", scale=alt.Scale(domain=[-3, 3]), title="height (scaled)"
                ),
                y2="y2:Q",
                color=alt.Color(
                    "zone:N",
                    scale=alt.Scale(**ZONES),
                    legend=alt.Legend(orient="bottom", columns=2),
                ),
            )
            + alt.Chart(_sv)
            .mark_point(size=260, color=COLORS["sv"], strokeWidth=3)
            .encode(x="x:Q", y="y:Q")
            + alt.Chart(_pts)
            .mark_circle(size=80, opacity=1)
            .encode(
                x="x:Q",
                y="y:Q",
                color=alt.Color(
                    "class:N",
                    scale=alt.Scale(
                        domain=["0", "1"], range=[COLORS["c0"], COLORS["c1"]]
                    ),
                    legend=None,
                ),
            )
        ).properties(
            width=380,
            height=380,
            title=f"Linear support vector classifier · {len(_sv)} support vectors",
        )
        _out = _chart
    else:
        _out = mo.md("_Add points of both classes._")
    mo.vstack([plane_c, mo.hstack([plane, _out], justify="start", align="start")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. **two clusters:** the classifier is a line, and the pale bands are the soft margin. Only the ringed points matter; drag any other point and nothing moves.
    2. **overlap:** compare C = 0.01 and C = 1000. A small C gives a wide margin with many support vectors.
    3. **ring** and **XOR:** no straight line works. That is the problem the next section solves.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The main idea of SVMs: move the data up a dimension

    The video's next example: **drug dosage**. The drug only works at a medium dosage. Red = not cured, green = cured.
    Any single threshold on the dosage line makes many mistakes, so support vector classifiers are only "semi-cool" here.

    The trick: add a y-axis with $y = \text{dosage}^2$ (dosage 0.5 → 0.25). In this 2D view a **straight line** separates the classes.
    That is a **support vector machine**:

    1. start with data in a low dimension,
    2. move the data into a higher dimension,
    3. find a support vector classifier there.

    Drag the **lift** slider to move the data up. Edit the dosages: drag them, click to change the class.
    """)
    return


@app.cell
def dosage(LabeledLine, mo):
    _start = [
        [0.5, 0],
        [1.0, 0],
        [1.5, 0],
        [2.0, 0],
        [4.0, 1],
        [4.5, 1],
        [5.0, 1],
        [5.5, 1],
        [6.0, 1],
        [8.0, 0],
        [8.5, 0],
        [9.0, 0],
        [9.5, 0],
    ]
    dosage = mo.ui.anywidget(
        LabeledLine(
            points=_start,
            start=_start,
            show_threshold=False,
            xmin=0.0,
            xmax=10.0,
            tick=1.0,
            xlabel="drug dosage  (red = not cured · green = cured)",
        )
    )
    lift = mo.ui.slider(
        0, 1, step=0.05, value=0, label="lift: y = lift × dosage²", show_value=True
    )
    mo.vstack([dosage, lift])
    return dosage, lift


@app.cell
def lift_chart(COLORS, SVC, alt, dosage, lift, mo, np, pd):
    _x = np.array([p[0] for p in dosage.value["points"]])
    _y = np.array([int(p[1] >= 0.5) for p in dosage.value["points"]])
    _h = lift.value * _x**2
    _df = pd.DataFrame(
        {"dosage": _x, "height": _h, "class": np.where(_y == 1, "cured", "not cured")}
    )
    _layers = [
        alt.Chart(_df)
        .mark_circle(size=150, opacity=1)
        .encode(
            x=alt.X("dosage:Q", scale=alt.Scale(domain=[0, 10])),
            y=alt.Y(
                "height:Q", title="lift × dosage²", scale=alt.Scale(domain=[-5, 100])
            ),
            color=alt.Color(
                "class:N",
                scale=alt.Scale(
                    domain=["not cured", "cured"], range=[COLORS["c0"], COLORS["c1"]]
                ),
            ),
        )
    ]
    _msg = "Lift the data to see if a straight line can separate it."
    if lift.value > 0 and len(set(_y)) == 2:
        _m = SVC(kernel="linear", C=1000).fit(np.c_[_x, _h], _y)
        _w, _b = _m.coef_[0], _m.intercept_[0]
        _gx = np.linspace(0, 10, 200)
        _line = pd.DataFrame(
            {
                "dosage": _gx,
                "height": -(_w[0] * _gx + _b) / _w[1] if abs(_w[1]) > 1e-9 else np.nan,
            }
        )
        _layers.append(
            alt.Chart(_line)
            .mark_line(color=COLORS["clf"], strokeWidth=3, clip=True)
            .encode(x="dosage:Q", y="height:Q")
        )
        _err = int((_m.predict(np.c_[_x, _h]) != _y).sum())
        _msg = f"Best straight line in the lifted space misclassifies **{_err}** of {len(_x)} dosages."
    mo.vstack(
        [alt.layer(*_layers).properties(width="container", height=300), mo.md(_msg)]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Kernels: the relationships, without the move (Part 2)

    Why $\text{dosage}^2$ and not $\text{dosage}^3$ or $\frac{\pi}{4}\sqrt{\text{dosage}}$? **Kernel functions** answer this systematically.
    The **polynomial kernel** computes the relationship between two observations $a$ and $b$:

    $$K(a, b) = (a \times b + r)^d$$

    $r$ is the coefficient and $d$ the degree. Expand it for $r = \tfrac12,\ d = 2$:

    $$(ab + \tfrac12)^2 = ab + a^2b^2 + \tfrac14 = (a,\ a^2,\ \tfrac12) \cdot (b,\ b^2,\ \tfrac12)$$

    That is a **dot product** of two points in a higher dimension: x = dosage, y = dosage², and a constant z we can ignore.
    With $r = 1$: $(ab + 1)^2 = (\sqrt2\,a,\ a^2,\ 1)\cdot(\sqrt2\,b,\ b^2,\ 1)$. Only the x-axis is stretched by $\sqrt2$.

    The **kernel trick**: to find a support vector classifier, only these pairwise dot products are needed. Plug the two numbers into the kernel, and you get the high-dimensional relationship
    **without ever moving the data**. Check it yourself:
    """)
    return


@app.cell
def kernel_inputs(mo):
    k_a = mo.ui.number(value=9, step=0.5, label="a")
    k_b = mo.ui.number(value=14, step=0.5, label="b")
    k_r = mo.ui.slider(0, 3, step=0.5, value=0.5, label="r", show_value=True)
    k_d = mo.ui.slider(1, 6, step=1, value=2, label="d", show_value=True)
    mo.hstack([k_a, k_b, k_r, k_d], justify="start")
    return k_a, k_b, k_d, k_r


@app.cell
def kernel_check(k_a, k_b, k_d, k_r, mo, np, pd):
    from math import comb

    def poly_features(v, r, d):
        """Explicit coordinates of (v*w + r)^d via the binomial theorem: sqrt(C(d,k) r^(d-k)) v^k for k = d..0."""
        return np.array(
            [np.sqrt(comb(d, k) * r ** (d - k)) * v**k for k in range(d, -1, -1)]
        )

    _a, _b, _r, _d = (
        float(k_a.value),
        float(k_b.value),
        float(k_r.value),
        int(k_d.value),
    )
    _fa, _fb = poly_features(_a, _r, _d), poly_features(_b, _r, _d)
    _kernel = (_a * _b + _r) ** _d
    _labels = [f"√(C({_d},{k})·r^{_d - k})·x^{k}" for k in range(_d, -1, -1)]
    _df = pd.DataFrame(
        {
            "coordinate": _labels,
            "a moved up": _fa,
            "b moved up": _fb,
            "product": _fa * _fb,
        }
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{_kernel:,.2f}",
                        label=f"kernel ({_a:g}·{_b:g} + {_r:g})^{_d}",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{(_fa * _fb).sum():,.2f}",
                        label=f"dot product in {_d + 1} dimensions",
                        bordered=True,
                    ),
                ],
                justify="start",
            ),
            mo.ui.table(_df.round(3), selection=None),
            mo.md(
                "The kernel needs **one multiplication, one addition and one power**. The dot product needs all the coordinates first. "
                "The default a = 9, b = 14 gives the video's **16,002.25**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A polynomial SVM on the dosages

    `scikit-learn` uses the same kernel as `SVC(kernel="poly", degree=d, coef0=r)`. Cross-validation chooses $r$ and $d$ in the video; here you choose them.
    The bar shows how the SVM classifies every dosage, and the points show the data from section 3.
    """)
    return


@app.cell
def poly_controls(mo):
    poly_d = mo.ui.slider(1, 5, step=1, value=2, label="degree d", show_value=True)
    poly_r = mo.ui.slider(0, 5, step=0.5, value=1, label="r (coef0)", show_value=True)
    poly_c = mo.ui.slider(
        steps=[0.01, 0.1, 1, 10, 100, 1000], value=100, label="C", show_value=True
    )
    mo.hstack([poly_d, poly_r, poly_c], justify="start")
    return poly_c, poly_d, poly_r


@app.cell
def poly_fit(COLORS, SVC, alt, dosage, mo, np, pd, poly_c, poly_d, poly_r):
    _x = np.array([p[0] for p in dosage.value["points"]])
    _y = np.array([int(p[1] >= 0.5) for p in dosage.value["points"]])
    mo.stop(len(set(_y)) < 2, mo.md("_Both classes need at least one dosage._"))
    _mu, _sd = _x.mean(), _x.std() or 1.0
    _m = SVC(
        kernel="poly", degree=poly_d.value, coef0=poly_r.value, gamma=1, C=poly_c.value
    ).fit(((_x - _mu) / _sd)[:, None], _y)
    _g = np.linspace(0, 10, 401)
    _pred = _m.predict(((_g - _mu) / _sd)[:, None])
    _band = pd.DataFrame(
        {
            "a": _g[:-1],
            "b": _g[1:],
            "class": np.where(_pred[:-1] == 1, "cured", "not cured"),
        }
    )
    _pts = pd.DataFrame(
        {"dosage": _x, "class": np.where(_y == 1, "cured", "not cured"), "row": 0.5}
    )
    _scale = alt.Scale(
        domain=["not cured", "cured"], range=[COLORS["c0"], COLORS["c1"]]
    )
    _chart = (
        alt.Chart(_band)
        .mark_rect(opacity=0.25)
        .encode(
            x=alt.X("a:Q", title="drug dosage", scale=alt.Scale(domain=[0, 10])),
            x2="b:Q",
            color=alt.Color("class:N", scale=_scale),
        )
        + alt.Chart(_pts)
        .mark_circle(size=160, opacity=1)
        .encode(
            x="dosage:Q",
            y=alt.Y("row:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("class:N", scale=_scale),
        )
    ).properties(width="container", height=90)
    _err = int((_m.predict(((_x - _mu) / _sd)[:, None]) != _y).sum())
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Training errors: **{_err}** · support vectors: **{len(_m.support_)}** (dosages are centered and scaled before fitting)."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. **d = 1**: the kernel is $(ab + r)^1$, so the data stays in 1D and one threshold is all the SVM can do.
    2. **d = 2**: dosage² is added and the middle band appears, just like the lift in section 3.
    3. Make the data harder (for example green, red, green, red bands) and find the smallest d that still separates it.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. The radial (RBF) kernel: infinite dimensions (Part 3)

    $$K(a, b) = e^{-\gamma (a - b)^2}$$

    $(a-b)^2$ is the squared distance, so the RBF kernel behaves like a **weighted nearest neighbour** model: close observations have a lot of influence on a new point,
    far observations have almost none. $\gamma$ (picked by cross-validation) scales how fast the influence fades.

    The video's numbers: a close pair (distance 1.5, for example 2.5 and 4) gives **0.11** with $\gamma = 1$ and **0.01** with $\gamma = 2$; a far pair gives practically **0**.
    """)
    return


@app.cell
def rbf_controls(mo):
    rbf_gamma = mo.ui.slider(
        steps=[0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10], value=1, label="γ", show_value=True
    )
    rbf_a = mo.ui.slider(
        0, 10, step=0.5, value=2.5, label="a (the observation)", show_value=True
    )
    rbf_b = mo.ui.slider(
        0, 10, step=0.5, value=4, label="b (the new point)", show_value=True
    )
    mo.hstack([rbf_gamma, rbf_a, rbf_b], justify="start")
    return rbf_a, rbf_b, rbf_gamma


@app.cell
def rbf_curve(COLORS, alt, mo, np, pd, rbf_a, rbf_b, rbf_gamma):
    _g = np.linspace(0, 10, 401)
    _curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "b": _g,
                    "K": np.exp(-gm * (_g - rbf_a.value) ** 2),
                    "γ": f"γ = {gm:g}",
                    "current": gm == rbf_gamma.value,
                }
            )
            for gm in sorted({0.25, 1, 4, rbf_gamma.value})
        ]
    )
    _k = float(np.exp(-rbf_gamma.value * (rbf_a.value - rbf_b.value) ** 2))
    _chart = (
        alt.Chart(_curves)
        .mark_line()
        .encode(
            x=alt.X("b:Q", title="position of the other point b"),
            y=alt.Y("K:Q", title="K(a, b) = influence"),
            detail="γ:N",
            color=alt.condition(
                alt.datum.current, alt.value(COLORS["clf"]), alt.value("#bbb")
            ),
            strokeWidth=alt.condition(alt.datum.current, alt.value(3), alt.value(1.5)),
            tooltip=["γ:N"],
        )
        + alt.Chart(pd.DataFrame({"b": [rbf_b.value], "K": [_k]}))
        .mark_circle(size=200, color=COLORS["sv"])
        .encode(x="b:Q", y="K:Q")
        + alt.Chart(pd.DataFrame({"a": [rbf_a.value]}))
        .mark_rule(color=COLORS["c1"], strokeDash=[5, 4])
        .encode(x="a:Q")
    ).properties(
        width="container",
        height=240,
        title="Influence of the observation a (dashed) on every point b; gray = other γ",
    )
    mo.vstack(
        [
            _chart,
            mo.stat(
                f"{_k:.3f}",
                label=f"K({rbf_a.value:g}, {rbf_b.value:g}) with γ = {rbf_gamma.value:g}",
                bordered=True,
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why "infinite dimensions"? A Taylor series

    Set $\gamma = \tfrac12$ and expand the square: $e^{-\frac12(a-b)^2} = e^{-\frac12(a^2+b^2)}\; e^{ab}$. The Taylor series of $e^x$ around 0 is $1 + x + \frac{x^2}{2!} + \frac{x^3}{3!} + \dots$, so

    $$e^{ab} = 1 + ab + \frac{(ab)^2}{2!} + \frac{(ab)^3}{3!} + \dots = \left(1,\ a,\ \tfrac{a^2}{\sqrt{2!}},\ \tfrac{a^3}{\sqrt{3!}},\ \dots\right)\cdot\left(1,\ b,\ \tfrac{b^2}{\sqrt{2!}},\ \tfrac{b^3}{\sqrt{3!}},\ \dots\right)$$

    Every term is a polynomial kernel with $r = 0$. Adding them up adds one dimension per term, without end. With $s = \sqrt{e^{-\frac12(a^2+b^2)}}$ in front of each coordinate,
    the RBF kernel **is a dot product in infinitely many dimensions**. Move the slider to add dimensions and watch the dot product approach the kernel:
    """)
    return


@app.cell
def taylor_controls(mo):
    tay_n = mo.ui.slider(
        1,
        20,
        step=1,
        value=3,
        label="number of dimensions (Taylor terms)",
        show_value=True,
    )
    tay_a = mo.ui.slider(-3, 3, step=0.25, value=1.5, label="a", show_value=True)
    tay_b = mo.ui.slider(-3, 3, step=0.25, value=2.0, label="b", show_value=True)
    mo.hstack([tay_n, tay_a, tay_b], justify="start")
    return tay_a, tay_b, tay_n


@app.cell
def taylor_chart(COLORS, alt, mo, np, pd, tay_a, tay_b, tay_n):
    from math import factorial

    def rbf_features(v, n):
        """First n coordinates of the RBF (gamma = 1/2) feature vector: s * v^k / sqrt(k!)."""
        _s = np.exp(
            -0.25 * v**2
        )  # sqrt of e^{-v^2/2}; the other half comes from the other point
        return np.array([_s * v**k / np.sqrt(factorial(k)) for k in range(n)])

    _a, _b = tay_a.value, tay_b.value
    _true = float(np.exp(-0.5 * (_a - _b) ** 2))
    _partial = [
        float((rbf_features(_a, n) * rbf_features(_b, n)).sum()) for n in range(1, 21)
    ]
    _df = pd.DataFrame({"dimensions": np.arange(1, 21), "dot product": _partial})
    _chart = (
        alt.Chart(_df)
        .mark_line(point=True, color=COLORS["clf"])
        .encode(
            x="dimensions:Q",
            y=alt.Y("dot product:Q", title="dot product of the first n coordinates"),
        )
        + alt.Chart(pd.DataFrame({"y": [_true]}))
        .mark_rule(color=COLORS["sv"], strokeDash=[6, 4], strokeWidth=2)
        .encode(y="y:Q")
        + alt.Chart(pd.DataFrame({"x": [tay_n.value]}))
        .mark_rule(color=COLORS["margin"])
        .encode(x="x:Q")
    ).properties(
        width="container",
        height=240,
        title="Orange dashed = RBF kernel value e^{-½(a−b)²}",
    )
    mo.vstack(
        [
            _chart,
            mo.hstack(
                [
                    mo.stat(
                        f"{_partial[tay_n.value - 1]:.5f}",
                        label=f"dot product, {tay_n.value} dimensions",
                        bordered=True,
                    ),
                    mo.stat(
                        f"{_true:.5f}", label="RBF kernel (one formula)", bordered=True
                    ),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Sandbox: every kernel in 2D

    Same points as in section 2, now with a kernel of your choice. The **ring** and **XOR** presets are the interesting ones.
    """)
    return


@app.cell
def sandbox_controls(mo):
    sb_kernel = mo.ui.dropdown(["linear", "poly", "rbf"], value="rbf", label="kernel")
    sb_c = mo.ui.slider(
        steps=[0.01, 0.1, 1, 10, 100, 1000], value=1, label="C", show_value=True
    )
    sb_gamma = mo.ui.slider(
        steps=[0.05, 0.1, 0.3, 1, 3, 10, 30],
        value=1,
        label="γ (rbf, poly)",
        show_value=True,
    )
    sb_d = mo.ui.slider(1, 5, step=1, value=2, label="degree d (poly)", show_value=True)
    sb_r = mo.ui.slider(0, 3, step=0.5, value=1, label="r (poly)", show_value=True)
    return sb_c, sb_d, sb_gamma, sb_kernel, sb_r


@app.cell
def sandbox(COLORS, PRESETS, Points2D, mo):
    sandbox = mo.ui.anywidget(Points2D(points=PRESETS["ring"], presets=PRESETS))
    return (sandbox,)


@app.cell
def sandbox_fit(
    COLORS,
    SVC,
    ZONES,
    alt,
    mo,
    np,
    pd,
    sandbox,
    sb_c,
    sb_d,
    sb_gamma,
    sb_kernel,
    sb_r,
    surface,
):
    _P = np.array(sandbox.value["points"])
    _ok = len(_P) > 1 and len(set(_P[:, 2].astype(int))) == 2
    _controls = mo.hstack(
        [sb_kernel, sb_c, sb_gamma, sb_d, sb_r], justify="start", wrap=True
    )
    if _ok:
        _X, _y = _P[:, :2], _P[:, 2].astype(int)
        _m = SVC(
            kernel=sb_kernel.value,
            C=sb_c.value,
            gamma=sb_gamma.value,
            degree=sb_d.value,
            coef0=sb_r.value,
        ).fit(_X, _y)
        _acc = float((_m.predict(_X) == _y).mean())
        _sv = pd.DataFrame(_X[_m.support_], columns=["x", "y"])
        _pts = pd.DataFrame(
            {"x": _X[:, 0], "y": _X[:, 1], "class": np.where(_y == 1, "1", "0")}
        )
        _out = (
            alt.Chart(surface(_m, (-3, 3), (-3, 3)))
            .mark_rect()
            .encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[-3, 3])),
                x2="x2:Q",
                y=alt.Y("y:Q", scale=alt.Scale(domain=[-3, 3])),
                y2="y2:Q",
                color=alt.Color(
                    "zone:N",
                    scale=alt.Scale(**ZONES),
                    legend=alt.Legend(orient="bottom", columns=2),
                ),
            )
            + alt.Chart(_sv)
            .mark_point(size=260, color=COLORS["sv"], strokeWidth=3)
            .encode(x="x:Q", y="y:Q")
            + alt.Chart(_pts)
            .mark_circle(size=80, opacity=1)
            .encode(
                x="x:Q",
                y="y:Q",
                color=alt.Color(
                    "class:N",
                    scale=alt.Scale(
                        domain=["0", "1"], range=[COLORS["c0"], COLORS["c1"]]
                    ),
                    legend=None,
                ),
            )
        ).properties(
            width=380,
            height=380,
            title=f"{sb_kernel.value} · train accuracy {_acc:.0%} · {len(_sv)} support vectors",
        )
    else:
        _out = mo.md("_Add points of both classes._")
    mo.vstack([_controls, mo.hstack([sandbox, _out], justify="start", align="start")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. **ring** with **linear**: hopeless. With **poly, d = 2** the ring is solved (x², y² are exactly what a circle needs). With **rbf** too.
    2. **rbf, γ = 30**: every point gets its own little island. That is overfitting: each observation only influences its very close neighbours.
       **γ = 0.05**: influence reaches far and the boundary becomes almost straight.
    3. **XOR** with **poly d = 2**: the x·y term in (a·b + r)² solves it.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. SVMs in Python, start to finish

    The video predicts credit card default with the UCI data. This notebook uses `scikit-learn`'s built-in **breast cancer** data instead (569 patients, 30 measurements, malignant or benign), so it runs without a download.
    The steps are the same as in the video:

    | step in the video | here |
    |---|---|
    | find and remove missing values (68 of 30,000 rows) | there are none; checked below |
    | downsample to 1,000 per class (SVMs are slow on big data) | not needed with 569 rows |
    | one-hot encode the categories | all 30 columns are numeric |
    | split, then **center and scale** (RBF assumes it) | `train_test_split(random_state=42)`, `StandardScaler` fitted on the training data |
    | preliminary `SVC()` → confusion matrix | below |
    | `GridSearchCV` over C and γ (5-fold) | the video's grid: C ∈ {0.5, 1, 10, 100}, γ ∈ {scale, 1, 0.1, 0.01, 0.001, 0.0001} |
    | PCA to 2 dimensions, draw the decision surface | below |

    The video's conclusion: SVMs are good **out of the box**, and the grid search improved its result only a little.
    """)
    return


@app.cell
def bc_data(np, pd):
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    _d = load_breast_cancer(as_frame=True)
    bc_X, bc_y = _d.data, _d.target  # 0 = malignant, 1 = benign
    bc_names = list(_d.target_names)
    bc_Xtr, bc_Xte, bc_ytr, bc_yte = train_test_split(bc_X, bc_y, random_state=42)
    _sc = StandardScaler().fit(bc_Xtr)
    bc_Xtr_s, bc_Xte_s = _sc.transform(bc_Xtr), _sc.transform(bc_Xte)
    bc_missing = int(bc_X.isna().sum().sum())
    return (
        GridSearchCV,
        PCA,
        bc_X,
        bc_Xte_s,
        bc_Xtr_s,
        bc_missing,
        bc_names,
        bc_y,
        bc_yte,
        bc_ytr,
    )


@app.cell
def confusion(alt, pd):
    def confusion_chart(y_true, y_pred, names, title):
        """Confusion matrix as an altair heatmap with counts and row percentages."""
        _ct = pd.crosstab(
            pd.Series(y_true, name="actual"), pd.Series(y_pred, name="predicted")
        ).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        _rows = [
            {
                "actual": names[a],
                "predicted": names[p],
                "n": int(_ct.loc[a, p]),
                "share": _ct.loc[a, p] / max(_ct.loc[a].sum(), 1),
            }
            for a in (0, 1)
            for p in (0, 1)
        ]
        _df = pd.DataFrame(_rows)
        _df["label"] = [f"{r.n} ({r.share:.0%})" for r in _df.itertuples()]
        _b = alt.Chart(_df).encode(
            x=alt.X("predicted:N", sort=names), y=alt.Y("actual:N", sort=names)
        )
        return (
            _b.mark_rect().encode(
                color=alt.Color(
                    "share:Q", scale=alt.Scale(scheme="purples"), legend=None
                )
            )
            + _b.mark_text(fontSize=15).encode(text="label:N")
        ).properties(width=260, height=170, title=title)

    return (confusion_chart,)


@app.cell
def bc_prelim(
    SVC,
    bc_X,
    bc_Xte_s,
    bc_Xtr_s,
    bc_missing,
    bc_names,
    bc_y,
    bc_yte,
    bc_ytr,
    confusion_chart,
    mo,
):
    bc_svc0 = SVC(random_state=42).fit(bc_Xtr_s, bc_ytr)
    mo.vstack(
        [
            mo.md(
                f"{len(bc_X)} patients · {bc_X.shape[1]} columns · **{bc_missing}** missing values · "
                f"{(bc_y == 0).mean():.0%} malignant. Preliminary `SVC()` with default C = 1, γ = 'scale', RBF kernel:"
            ),
            confusion_chart(
                bc_yte,
                bc_svc0.predict(bc_Xte_s),
                bc_names,
                "Preliminary SVC (test set)",
            ),
        ]
    )
    return


@app.cell
def bc_grid(
    GridSearchCV,
    SVC,
    alt,
    bc_Xte_s,
    bc_Xtr_s,
    bc_names,
    bc_yte,
    bc_ytr,
    confusion_chart,
    mo,
    pd,
):
    bc_search = GridSearchCV(
        SVC(kernel="rbf", random_state=42),
        {"C": [0.5, 1, 10, 100], "gamma": ["scale", 1, 0.1, 0.01, 0.001, 0.0001]},
        cv=5,
        scoring="accuracy",
    ).fit(bc_Xtr_s, bc_ytr)
    _res = pd.DataFrame(bc_search.cv_results_["params"])
    _res["gamma"] = _res["gamma"].astype(str)
    _res["CV accuracy"] = bc_search.cv_results_["mean_test_score"]
    _heat = alt.Chart(_res).encode(
        x=alt.X("gamma:N", sort=["scale", "1", "0.1", "0.01", "0.001", "0.0001"]),
        y=alt.Y("C:O", sort="descending"),
    )
    _heatmap = (
        _heat.mark_rect().encode(
            color=alt.Color(
                "CV accuracy:Q", scale=alt.Scale(scheme="purples", domain=[0.6, 1])
            )
        )
        + _heat.mark_text().encode(text=alt.Text("CV accuracy:Q", format=".3f"))
    ).properties(width=330, height=170, title="GridSearchCV: 5-fold accuracy")
    mo.vstack(
        [
            mo.md(
                f"Best parameters: **{bc_search.best_params_}** (CV accuracy {bc_search.best_score_:.3f})."
            ),
            mo.hstack(
                [
                    _heatmap,
                    confusion_chart(
                        bc_yte,
                        bc_search.predict(bc_Xte_s),
                        bc_names,
                        "Tuned SVC (test set)",
                    ),
                ],
                justify="start",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Drawing the decision surface with PCA

    30 dimensions cannot be drawn, so the video compresses them to the first two **principal components** and fits a new SVM on just those two.
    The scree plot shows how much of the variation the two components keep. In the video PC2 was barely taller than PC3, so the picture was "kind of a mess".
    """)
    return


@app.cell
def pca_controls(mo):
    pca_c = mo.ui.slider(
        steps=[0.01, 0.1, 1, 10, 100, 1000], value=1, label="C", show_value=True
    )
    pca_gamma = mo.ui.slider(
        steps=[0.01, 0.1, 0.3, 1, 3, 10], value=0.3, label="γ", show_value=True
    )
    mo.hstack([pca_c, pca_gamma], justify="start")
    return pca_c, pca_gamma


@app.cell
def pca_surface(
    COLORS,
    PCA,
    SVC,
    ZONES,
    alt,
    bc_Xte_s,
    bc_Xtr_s,
    bc_names,
    bc_yte,
    bc_ytr,
    mo,
    np,
    pd,
    pca_c,
    pca_gamma,
    surface,
):
    _pca = PCA().fit(bc_Xtr_s)
    _scree = pd.DataFrame(
        {
            "PC": np.arange(1, 11),
            "% variance": 100 * _pca.explained_variance_ratio_[:10],
        }
    )
    _screechart = (
        alt.Chart(_scree)
        .mark_bar(color=COLORS["clf"])
        .encode(x="PC:O", y="% variance:Q")
        .properties(width=220, height=300, title="Scree plot")
    )
    _Ztr = _pca.transform(bc_Xtr_s)[:, :2]
    _Zte = _pca.transform(bc_Xte_s)[:, :2]
    _lim = (float(np.floor(_Ztr.min())), float(np.ceil(_Ztr.max())))
    _m = SVC(kernel="rbf", C=pca_c.value, gamma=pca_gamma.value).fit(_Ztr, bc_ytr)
    _pts = pd.DataFrame(
        {"PC1": _Ztr[:, 0], "PC2": _Ztr[:, 1], "class": [bc_names[i] for i in bc_ytr]}
    )
    _surf = surface(_m, _lim, _lim, n=60).replace(
        {"zone": {"class 0": "class 0", "class 1": "class 1"}}
    )
    _chart = (
        alt.Chart(_surf)
        .mark_rect()
        .encode(
            x=alt.X("x:Q", title="PC1", scale=alt.Scale(domain=list(_lim))),
            x2="x2:Q",
            y=alt.Y("y:Q", title="PC2", scale=alt.Scale(domain=list(_lim))),
            y2="y2:Q",
            color=alt.Color(
                "zone:N",
                scale=alt.Scale(**ZONES),
                title="class 0 = malignant, 1 = benign",
                legend=alt.Legend(orient="bottom", columns=2),
            ),
        )
        + alt.Chart(_pts)
        .mark_circle(size=30, opacity=0.9)
        .encode(
            x="PC1:Q",
            y="PC2:Q",
            color=alt.Color(
                "class:N",
                scale=alt.Scale(domain=bc_names, range=[COLORS["c0"], COLORS["c1"]]),
                legend=None,
            ),
        )
    ).properties(width=400, height=400, title="RBF SVM on PC1 and PC2 (training data)")
    _acc = float((_m.predict(_Zte) == bc_yte.values).mean())
    mo.vstack(
        [
            mo.hstack([_screechart, _chart], justify="start", align="start"),
            mo.md(
                f"PC1 + PC2 keep **{100 * _pca.explained_variance_ratio_[:2].sum():.0f}%** of the variation. "
                f"Test accuracy with only these two dimensions: **{_acc:.0%}**."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Compare the preliminary and the tuned confusion matrix: like in the video, tuning changes only a few patients. SVMs are good out of the box.
    2. In the PCA plot, set **γ = 10**: small islands around single patients appear (overfitting). **γ = 0.01**: an almost straight boundary.
    3. Unlike the credit card data in the video, PC1 here is very tall, so the 2D picture is a fair summary of this data.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 8. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": (
            "The maximal margin classifier puts the threshold…",
            [
                "next to the larger cluster",
                "halfway between the edge observations",
                "at the mean of all data",
            ],
            "halfway between the edge observations",
        ),
        "q2": (
            "Why do we use soft margins?",
            [
                "maximal margins are very sensitive to outliers",
                "they are faster",
                "they need no cross-validation",
            ],
            "maximal margins are very sensitive to outliers",
        ),
        "q3": (
            "Which observations are support vectors?",
            [
                "all observations",
                "the ones on the edge of and inside the soft margin",
                "only the misclassified ones",
            ],
            "the ones on the edge of and inside the soft margin",
        ),
        "q4": (
            "With 3 measurements, the support vector classifier is a…",
            ["line", "plane", "point"],
            "plane",
        ),
        "q5": (
            "(9 × 14 + ½)² equals…",
            ["16,002.25", "15,876", "126.5"],
            "16,002.25",
        ),
        "q6": (
            "The kernel trick means…",
            [
                "the data is transformed to the higher dimension first",
                "the high-dimensional relationships are computed without transforming the data",
                "only linear kernels can be used",
            ],
            "the high-dimensional relationships are computed without transforming the data",
        ),
        "q7": (
            "In the RBF kernel, a larger γ makes the influence of an observation…",
            ["reach farther", "fade faster with distance", "stay the same"],
            "fade faster with distance",
        ),
        "q8": (
            "The RBF kernel works in how many dimensions?",
            ["2", "d", "infinitely many"],
            "infinitely many",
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

    | idea | what it is | knob |
    |---|---|---|
    | threshold / margin | where to split; shortest distance from the data to the split | – |
    | maximal margin classifier | threshold halfway between the edge observations; sensitive to outliers | – |
    | soft margin / support vector classifier | allow misclassifications; support vectors sit on and inside the margin | C (cross-validation) |
    | line → plane → hyperplane | the classifier in 2, 3, 4+ dimensions | – |
    | support vector machine | move data to a higher dimension, then find a support vector classifier there | kernel |
    | polynomial kernel | $(ab + r)^d$ = dot product in d + 1 dimensions | r, d |
    | RBF kernel | $e^{-\gamma(a-b)^2}$ = weighted nearest neighbours = dot product in infinite dimensions | γ |
    | kernel trick | compute the high-dimensional relationships without transforming the data | – |

    **In practice:** remove or impute missing values, downsample big data, one-hot encode, **center and scale**, start with the default RBF `SVC()`, tune C and γ with `GridSearchCV`.
    """)
    return


if __name__ == "__main__":
    app.run()
