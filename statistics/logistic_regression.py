# /// script
# dependencies = [
#     "altair",
#     "anywidget",
#     "marimo",
#     "numpy",
#     "pandas",
#     "scipy",
#     "statsmodels",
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
    from scipy import stats

    return alt, anywidget, mo, np, pd, stats, traitlets


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md("# Logistic regression, from odds to deviance: an explorable lesson"),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/videoseries?list=PLblh5JKOoLUKxzEP5HA2d-Li7IJkHfXSe" title="StatQuest logistic regression playlist" frameborder="0" allowfullscreen></iframe>'
            ),
            mo.md("""Based on the **StatQuest logistic regression playlist** by Josh Starmer (9 videos): *Logistic Regression*, *Odds and Log(Odds)*, *Odds Ratios*,
    *Details Pt 1: Coefficients*, *Pt 2: Maximum Likelihood*, *Pt 3: R-squared and p-value*, *Saturated Models and Deviance*, *Deviance Residuals* and *Logistic Regression in R* (redone here in Python).

    Logistic regression predicts **true / false** with an S-shaped curve of probabilities. The trick behind it: on the **log(odds)** scale the S-curve is a **straight line**,
    so everything from linear models (coefficients, design matrices, tests) carries over. The line is fitted with **maximum likelihood**, and its quality is judged with
    **McFadden's R²**, **likelihood-ratio tests** and **deviance**. The same `log(odds)` scale drives the classification trees in `machine_learning/gradient_boosting.py`.

    **Color language used throughout:** <span style="color:#d1495b">**red = obese / true / 1**</span> ·
    <span style="color:#2E86AB">**blue = not obese / false / 0**</span> ·
    <span style="color:#6c5b7b">**purple = the fitted line / squiggle**</span> ·
    <span style="color:#F18F01">**orange = likelihoods and test statistics**</span>"""),
        ]
    )
    return


@app.cell
def core(np):
    COLORS = {
        "one": "#d1495b",
        "zero": "#2E86AB",
        "fit": "#6c5b7b",
        "stat": "#F18F01",
        "ghost": "#999999",
    }

    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def fit_logistic(X, y, iters=50):
        """Maximum likelihood by Newton's method (the same 'Fisher scoring' R's glm reports). Returns beta, standard errors, log-likelihood."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        beta = np.zeros(X.shape[1])
        for _ in range(iters):
            _p = sigmoid(X @ beta)
            _H = X.T @ (X * (_p * (1 - _p))[:, None])
            _step = np.linalg.lstsq(_H, X.T @ (y - _p), rcond=None)[0]
            beta = beta + _step
            if np.max(np.abs(_step)) < 1e-10:
                break
        _p = np.clip(sigmoid(X @ beta), 1e-12, 1 - 1e-12)
        _H = X.T @ (X * (_p * (1 - _p))[:, None])
        se = np.sqrt(np.diag(np.linalg.pinv(_H)))
        ll = float(np.sum(y * np.log(_p) + (1 - y) * np.log(1 - _p)))
        return beta, se, ll

    def loglik(p, y):
        _p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
        return float(np.sum(y * np.log(_p) + (1 - y) * np.log(1 - _p)))

    return COLORS, fit_logistic, loglik, sigmoid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Odds and log(odds)

    **Odds** are the ratio of something happening to it not happening. A team that wins 5 games and loses 3 has odds of $5/3 = 1.7$.
    From probabilities: $p(\text{win}) = 5/8$, $p(\text{lose}) = 3/8$, and $\frac{5/8}{3/8} = 1.7$: odds $= \frac{p}{1-p}$. Odds are **not** probabilities.

    Odds are lopsided: a bad team's odds are squeezed between **0 and 1**, a good team's run from **1 to infinity**. The **log** makes them symmetric:
    odds 1:6 and 6:1 become $\log(1/6) = -1.79$ and $\log(6) = +1.79$. The log of the odds is also called the **logit**. Move the record:
    """)
    return


@app.cell
def odds_controls(mo):
    wins = mo.ui.slider(1, 40, value=5, label="games won", show_value=True)
    losses = mo.ui.slider(1, 40, value=3, label="games lost", show_value=True)
    mo.hstack([wins, losses], justify="start")
    return losses, wins


@app.cell
def odds_view(COLORS, alt, losses, mo, np, pd, wins):
    _p = wins.value / (wins.value + losses.value)
    _odds = wins.value / losses.value
    _g = np.linspace(0.01, 0.99, 197)

    def _panel(name, curve, point, ref, domain):
        return (
            alt.Chart(pd.DataFrame({"p": _g, "value": curve}))
            .mark_line(color=COLORS["fit"], strokeWidth=3, clip=True)
            .encode(
                x=alt.X("p:Q", title="probability of winning"),
                y=alt.Y("value:Q", title=name, scale=alt.Scale(domain=domain)),
            )
            + alt.Chart(pd.DataFrame({"p": [_p], "value": [point]}))
            .mark_circle(size=200, color=COLORS["stat"])
            .encode(x="p:Q", y="value:Q")
            + alt.Chart(pd.DataFrame({"value": [ref]}))
            .mark_rule(strokeDash=[4, 4], color=COLORS["ghost"])
            .encode(y="value:Q")
        ).properties(width=300, height=220, title=name)

    _chart = alt.hconcat(
        _panel("odds = p / (1 − p)", _g / (1 - _g), _odds, 1.0, [0, 40]),
        _panel("log(odds)", np.log(_g / (1 - _g)), np.log(_odds), 0.0, [-5, 5]),
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_p:.3f}", label="probability p", bordered=True),
                    mo.stat(f"{_odds:.3f}", label="odds", bordered=True),
                    mo.stat(f"{np.log(_odds):+.3f}", label="log(odds)", bordered=True),
                    mo.stat(
                        f"{np.log(1 / _odds):+.3f}",
                        label="log(odds) of the opponent",
                        bordered=True,
                    ),
                ],
                justify="start",
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. 5 wins, 3 losses: odds **1.7**. Swap them: odds 0.6. On the odds scale they look unequal; on the log scale they are ±0.51.
    2. 1 win and 32 losses: odds 0.031, squeezed near 0. 32 wins and 3 losses: 10.7, far away. The log scale treats both sides fairly.
    3. Pick random pairs that add up to 100 (the video's experiment): the histogram of their log(odds) looks roughly **normal**. That is why the Wald test below works.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Odds ratios: effect size and significance

    An **odds ratio** compares two odds. The video's example: does a **mutated gene** go with **cancer**? Edit the counts:
    """)
    return


@app.cell
def or_controls(mo):
    t_a = mo.ui.number(value=23, start=0, step=1, label="mutated · cancer")
    t_b = mo.ui.number(value=117, start=0, step=1, label="mutated · no cancer")
    t_c = mo.ui.number(value=6, start=0, step=1, label="normal · cancer")
    t_d = mo.ui.number(value=210, start=0, step=1, label="normal · no cancer")
    mo.hstack([t_a, t_b, t_c, t_d], justify="start", wrap=True)
    return t_a, t_b, t_c, t_d


@app.cell
def or_tests(mo, np, stats, t_a, t_b, t_c, t_d):
    _t = np.array([[t_a.value, t_b.value], [t_c.value, t_d.value]], float)
    mo.stop(
        (_t == 0).any(),
        mo.md("_All four counts must be above 0 for the log(odds ratio)._"),
    )
    _or = (_t[0, 0] / _t[0, 1]) / (_t[1, 0] / _t[1, 1])
    _lor = np.log(_or)
    _se = float(np.sqrt((1 / _t).sum()))
    _z = _lor / _se
    _p_wald = 2 * stats.norm.sf(abs(_z))
    _p_fisher = stats.fisher_exact(_t)[1]
    _p_chi_c = stats.chi2_contingency(_t, correction=True)[1]
    _p_chi = stats.chi2_contingency(_t, correction=False)[1]
    _exp = stats.chi2_contingency(_t)[3]
    _ci = np.exp([_lor - 1.96 * _se, _lor + 1.96 * _se])
    mo.vstack(
        [
            mo.md(
                f"""
    | | cancer | no cancer | odds of cancer |
    |---|---|---|---|
    | mutated gene | {int(_t[0, 0])} (expected {_exp[0, 0]:.1f}) | {int(_t[0, 1])} (expected {_exp[0, 1]:.1f}) | {_t[0, 0] / _t[0, 1]:.3f} |
    | normal gene | {int(_t[1, 0])} (expected {_exp[1, 0]:.1f}) | {int(_t[1, 1])} (expected {_exp[1, 1]:.1f}) | {_t[1, 0] / _t[1, 1]:.3f} |

    **Odds ratio** = {_t[0, 0] / _t[0, 1]:.3f} / {_t[1, 0] / _t[1, 1]:.3f} = **{_or:.2f}**, **log(odds ratio)** = **{_lor:.2f}**. Like R², it measures the **size** of the effect.
    """
            ),
            mo.md(
                f"""
    | test | how | p-value |
    |---|---|---|
    | Fisher's exact test | exact probability of tables this extreme (the video's M&M analogy) | **{_p_fisher:.2g}** |
    | chi-square, with continuity correction | observed vs expected counts | **{_p_chi_c:.2g}** |
    | chi-square, no correction | same | **{_p_chi:.2g}** |
    | Wald test | z = log(OR) / SE, SE = √(1/a + 1/b + 1/c + 1/d) = **{_se:.3f}** → z = **{_z:.2f}** | **{_p_wald:.2g}** |

    Wald 95% confidence interval for the odds ratio: **{_ci[0]:.2f} to {_ci[1]:.2f}**. The video's advice: people often mix tests (Fisher for the p-value, Wald for the interval); using Wald for both keeps them consistent.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Where the Wald standard error comes from

    The video simulates a world where the gene and cancer are **unrelated** (cancer with probability 0.08, mutation with 0.39, 300 to 400 people per study),
    computes the log(odds ratio) of each fake study, and finds they are **normally distributed around 0** with a standard deviation close to the formula's SE.
    It also checks how often each test wrongly says p < 0.05: it should be about 5%.
    """)
    return


@app.cell
def sim_button(mo):
    sim_run = mo.ui.run_button(label="Simulate 5,000 studies with no real effect")
    sim_run
    return (sim_run,)


@app.cell
def null_sim(COLORS, alt, mo, np, pd, sim_run, stats):
    mo.stop(not sim_run.value, mo.md("_Press the button (a few seconds)._"))
    _rng = np.random.default_rng(0)
    _rows = []
    for _ in range(5000):
        _n = _rng.integers(300, 401)
        _cancer = _rng.random(_n) < 0.08
        _mut = _rng.random(_n) < 0.39
        _t = np.array(
            [
                [np.sum(_mut & _cancer), np.sum(_mut & ~_cancer)],
                [np.sum(~_mut & _cancer), np.sum(~_mut & ~_cancer)],
            ],
            float,
        )
        if (_t == 0).any():
            continue
        _lor = np.log((_t[0, 0] / _t[0, 1]) / (_t[1, 0] / _t[1, 1]))
        _se = np.sqrt((1 / _t).sum())
        _rows.append(
            {
                "log(OR)": _lor,
                "Wald": 2 * stats.norm.sf(abs(_lor / _se)) < 0.05,
                "Fisher": stats.fisher_exact(_t)[1] < 0.05,
                "chi-square (corrected)": stats.chi2_contingency(_t, correction=True)[1]
                < 0.05,
                "chi-square (uncorrected)": stats.chi2_contingency(
                    _t, correction=False
                )[1]
                < 0.05,
            }
        )
    _df = pd.DataFrame(_rows)
    _sd = float(_df["log(OR)"].std())
    _g = np.linspace(-2, 2, 200)
    _hist = (
        alt.Chart(_df)
        .mark_bar(color=COLORS["fit"], opacity=0.6)
        .encode(
            x=alt.X("log(OR):Q", bin=alt.Bin(step=0.1)),
            y=alt.Y("count():Q", title="studies"),
        )
        + alt.Chart(
            pd.DataFrame({"x": _g, "y": stats.norm.pdf(_g, 0, _sd) * len(_df) * 0.1})
        )
        .mark_line(color=COLORS["stat"], strokeWidth=3)
        .encode(x="x:Q", y="y:Q")
    ).properties(
        width="container",
        height=220,
        title=f"log(odds ratio) of {len(_df):,} null studies · SD = {_sd:.2f} (the video: 0.43)",
    )
    _rates = _df.drop(columns="log(OR)").mean()
    mo.vstack(
        [
            _hist,
            mo.md(
                "Share of null studies with p < 0.05: "
                + " · ".join(f"{k}: **{v:.1%}**" for k, v in _rates.items())
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The squiggle is a straight line in disguise

    Logistic regression is a **generalized linear model**. Its y-axis is transformed from probability to **log(odds)**:
    $\log\frac{p}{1-p}$ maps 0.5 → 0, 0.731 → 1, 0.88 → 2, 0.95 → 3, and the data points at p = 1 and p = 0 go to **+∞ and −∞**.
    On that axis the squiggle is a **straight line**: $\log(\text{odds}) = \beta_0 + \beta_1 \times \text{weight}$.

    **Maximum likelihood:** project each mouse onto the line to get its log(odds), turn that into a probability with $p = \frac{e^{\log(\text{odds})}}{1 + e^{\log(\text{odds})}}$,
    and take $p$ for obese mice and $1 - p$ for the others: that is each mouse's **likelihood**. Multiply them all (or add their logs).
    Rotate and shift the line until the **log-likelihood** is as large as possible.

    **Drag the two purple handles** to move the line (bottom panel, log(odds) scale); the top panel shows the same model as a squiggle.
    **Click a mouse** to flip it between obese and not obese. Press **fit** to watch Newton's method find the maximum.
    """)
    return


@app.cell
def logit_widget_class(anywidget, traitlets):
    class LogitLine(anywidget.AnyWidget):
        """Drag a straight line on the log(odds) axis; see the squiggle, each point's likelihood and the log-likelihood."""

        _esm = r"""
    function render({ model, el }) {
      const W = 680, PAD = 50, TOP1 = 34, H1 = 190, TOP2 = 270, H2 = 200, H = TOP2 + H2 + 40, LO = -6, HI = 6;
      const NS = "http://www.w3.org/2000/svg";
      const bar = document.createElement("div"); el.appendChild(bar);
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none" });
      el.appendChild(svg);
      const mk = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); svg.appendChild(e); return e; };
      const toSvg = (evt) => { const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const XMIN = () => model.get("xmin"), XMAX = () => model.get("xmax");
      const sx = v => PAD + (v - XMIN()) / (XMAX() - XMIN()) * (W - 2 * PAD), ix = p => XMIN() + (p - PAD) / (W - 2 * PAD) * (XMAX() - XMIN());
      const syp = p => TOP1 + H1 - p * H1, syl = v => TOP2 + H2 / 2 - v / (HI - LO) * H2, iyl = y => (TOP2 + H2 / 2 - y) / H2 * (HI - LO);
      const sig = z => 1 / (1 + Math.exp(-z));
      const xa = () => XMIN() + 0.2 * (XMAX() - XMIN()), xb = () => XMIN() + 0.8 * (XMAX() - XMIN());
      let drag = null, timer = null;
      const btn = (t, fn) => { const b = document.createElement("button"); b.textContent = t; b.style.marginRight = "6px"; b.onclick = fn; bar.appendChild(b); };
      const ll = () => model.get("points").reduce((s, [x, y]) => { const p = Math.min(1 - 1e-12, Math.max(1e-12, sig(model.get("b0") + model.get("b1") * x))); return s + (y ? Math.log(p) : Math.log(1 - p)); }, 0);
      function newton() {
        let b0 = model.get("b0"), b1 = model.get("b1");
        let g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
        model.get("points").forEach(([x, y]) => { const p = sig(b0 + b1 * x), w = p * (1 - p); g0 += y - p; g1 += (y - p) * x; h00 += w; h01 += w * x; h11 += w * x * x; });
        const det = h00 * h11 - h01 * h01; if (Math.abs(det) < 1e-12) return false;
        const d0 = (h11 * g0 - h01 * g1) / det, d1 = (h00 * g1 - h01 * g0) / det;
        b0 += d0; b1 += d1; if (!isFinite(b0) || Math.abs(b1) > 60) return false;
        model.set("b0", b0); model.set("b1", b1); draw(); return Math.abs(d0) + Math.abs(d1) > 1e-6;
      }
      btn("fit by maximum likelihood", () => { clearInterval(timer); let k = 0;
        timer = setInterval(() => { const more = newton(); k++; if (!more || k > 25) { clearInterval(timer); model.save_changes(); } }, 350); });
      btn("flat line (overall probability)", () => { const ps = model.get("points"), m = ps.filter(p => p[1]).length / ps.length;
        model.set("b0", Math.log(Math.max(1e-6, m) / Math.max(1e-6, 1 - m))); model.set("b1", 0); model.save_changes(); draw(); });
      const presets = model.get("presets");
      Object.keys(presets).forEach(k => btn(k, () => { clearInterval(timer); model.set("points", presets[k]); model.save_changes(); draw(); }));
      function draw() {
        const pts = model.get("points"), b0 = model.get("b0"), b1 = model.get("b1");
        svg.innerHTML = "";
        mk("text", { x: 6, y: TOP1 - 14, "font-size": 12, fill: "currentColor" }).textContent = "probability of obesity (the squiggle)";
        mk("text", { x: 6, y: TOP2 - 14, "font-size": 12, fill: "currentColor" }).textContent = "log(odds) of obesity (a straight line); obese mice sit at +∞, the others at −∞";
        [0, 0.5, 1].forEach(v => { mk("line", { x1: PAD, x2: W - PAD, y1: syp(v), y2: syp(v), stroke: "rgba(128,128,128,0.25)" });
          mk("text", { x: PAD - 6, y: syp(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }).textContent = v; });
        [-4, -2, 0, 2, 4].forEach(v => { mk("line", { x1: PAD, x2: W - PAD, y1: syl(v), y2: syl(v), stroke: "rgba(128,128,128,0.25)" });
          mk("text", { x: PAD - 6, y: syl(v) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }).textContent = v; });
        mk("text", { x: PAD - 6, y: TOP2 + 4, "text-anchor": "end", "font-size": 12, fill: "#d1495b" }).textContent = "+∞";
        mk("text", { x: PAD - 6, y: TOP2 + H2, "text-anchor": "end", "font-size": 12, fill: "#2E86AB" }).textContent = "−∞";
        for (let v = Math.ceil(XMIN()); v <= XMAX(); v++) mk("text", { x: sx(v), y: H - 22, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }).textContent = v;
        mk("text", { x: W / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, fill: "currentColor" }).textContent = "weight";
        const N = 120, xs = Array.from({ length: N }, (_, k) => XMIN() + k * (XMAX() - XMIN()) / (N - 1));
        mk("polyline", { points: xs.map(x => `${sx(x)},${syp(sig(b0 + b1 * x))}`).join(" "), fill: "none", stroke: "#6c5b7b", "stroke-width": 3 });
        const yl = x => Math.max(LO, Math.min(HI, b0 + b1 * x));
        mk("line", { x1: sx(XMIN()), x2: sx(XMAX()), y1: syl(yl(XMIN())), y2: syl(yl(XMAX())), stroke: "#6c5b7b", "stroke-width": 3 });
        pts.forEach(([x, y], i) => {
          const lo = b0 + b1 * x, p = sig(lo), lik = y ? p : 1 - p, col = y ? "#d1495b" : "#2E86AB";
          mk("line", { x1: sx(x), x2: sx(x), y1: syp(y), y2: syp(p), stroke: "#F18F01", "stroke-width": 2, opacity: 0.7 });
          mk("circle", { cx: sx(x), cy: syp(p), r: 4, fill: "#6c5b7b" });
          mk("text", { x: sx(x) + 5, y: syp(y) + (y ? 16 : -10), "font-size": 10, fill: "#F18F01" }).textContent = lik.toFixed(2);
          const c = mk("circle", { cx: sx(x), cy: syp(y), r: 8, fill: col, stroke: "#fff", "stroke-width": 2 }); c.style.cursor = "pointer";
          c.addEventListener("click", () => { const a = model.get("points").map(q => [...q]); a[i][1] = 1 - a[i][1]; model.set("points", a); model.save_changes(); draw(); });
          mk("line", { x1: sx(x), x2: sx(x), y1: y ? TOP2 : TOP2 + H2, y2: syl(Math.max(LO, Math.min(HI, lo))), stroke: col, "stroke-dasharray": "3,3", opacity: 0.5 });
          mk("circle", { cx: sx(x), cy: syl(Math.max(LO, Math.min(HI, lo))), r: 4, fill: col });
          mk("polygon", { points: y ? `${sx(x)},${TOP2 - 2} ${sx(x) - 5},${TOP2 + 8} ${sx(x) + 5},${TOP2 + 8}` : `${sx(x)},${TOP2 + H2 + 2} ${sx(x) - 5},${TOP2 + H2 - 8} ${sx(x) + 5},${TOP2 + H2 - 8}`, fill: col });
        });
        [["a", xa()], ["b", xb()]].forEach(([k, x]) => { const h = mk("circle", { cx: sx(x), cy: syl(yl(x)), r: 11, fill: "#6c5b7b", stroke: "#fff", "stroke-width": 3 });
          h.style.cursor = "ns-resize"; h.addEventListener("pointerdown", e => { drag = k; svg.setPointerCapture(e.pointerId); }); });
        mk("text", { x: W - PAD, y: TOP1 - 14, "text-anchor": "end", "font-size": 13, fill: "#F18F01" }).textContent = `log(odds) = ${b0.toFixed(2)} + ${b1.toFixed(2)} × weight · log-likelihood = ${ll().toFixed(2)}`;
      }
      svg.addEventListener("pointermove", e => {
        if (!drag) return; const v = Math.max(LO, Math.min(HI, iyl(toSvg(e).y)));
        let ya = model.get("b0") + model.get("b1") * xa(), yb = model.get("b0") + model.get("b1") * xb();
        if (drag === "a") ya = v; else yb = v;
        const b1 = (yb - ya) / (xb() - xa()); model.set("b1", b1); model.set("b0", ya - b1 * xa()); draw();
      });
      const stop = () => { if (drag) { drag = null; model.save_changes(); } };
      svg.addEventListener("pointerup", stop); svg.addEventListener("pointerleave", stop);
      model.on("change:points", draw); draw();
      return () => clearInterval(timer);
    }
    export default { render };
    """
        points = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
        presets = traitlets.Dict().tag(sync=True)
        b0 = traitlets.Float(-3.0).tag(sync=True)
        b1 = traitlets.Float(1.5).tag(sync=True)
        xmin = traitlets.Float(0.0).tag(sync=True)
        xmax = traitlets.Float(5.0).tag(sync=True)

    return (LogitLine,)


@app.cell
def mice(LogitLine, mo):
    MICE = {
        "the video's mice": [
            [0.6, 0],
            [0.9, 0],
            [1.6, 0],
            [3.1, 0],
            [2.0, 1],
            [2.9, 1],
            [3.3, 1],
            [3.6, 1],
            [4.2, 1],
        ],
        "useless predictor": [
            [0.6, 1],
            [1.0, 0],
            [1.6, 0],
            [2.0, 1],
            [2.6, 0],
            [3.0, 1],
            [3.5, 0],
            [3.9, 1],
            [4.4, 1],
        ],
        "perfect predictor": [
            [0.6, 0],
            [0.9, 0],
            [1.4, 0],
            [1.9, 0],
            [3.0, 1],
            [3.3, 1],
            [3.6, 1],
            [3.9, 1],
            [4.2, 1],
        ],
    }
    mice = mo.ui.anywidget(
        LogitLine(points=MICE["the video's mice"], presets=MICE, b0=-3.0, b1=1.5)
    )
    mice
    return (mice,)


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. Drag the handles and watch the log-likelihood (top right). Every orange number is one mouse's likelihood: $p$ for red mice, $1 - p$ for blue mice.
    2. Press **fit by maximum likelihood**: Newton's method rotates and shifts the line in a few steps and stops at the largest log-likelihood.
    3. Click the heavy blue mouse to make it obese, then refit: the line gets steeper. Load **perfect predictor** and fit: the slope keeps growing (the video's 22.42), because a steeper squiggle always fits separated data better.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Coefficients, standard errors and Wald tests

    The fitted model for the mice in the widget, in the format R's `summary(glm(...))` prints. The coefficients are on the **log(odds) scale**:
    the slope says how much the log(odds) of obesity grows per unit of weight. Each coefficient's **Wald test** is $z = \text{estimate} / \text{SE}$, compared with a normal distribution.
    With only a handful of mice, even a clear trend is often not significant (the video: z below 2 for its slope).
    """)
    return


@app.cell
def coef_table(fit_logistic, mice, mo, np, pd, stats):
    _P = np.array(mice.value["points"])
    _X = np.c_[np.ones(len(_P)), _P[:, 0]]
    _y = _P[:, 1]
    _beta, _se, mice_ll = fit_logistic(_X, _y)
    _z = _beta / _se
    _tbl = pd.DataFrame(
        {
            "estimate": _beta,
            "std. error": _se,
            "z value": _z,
            "Pr(>|z|)": 2 * stats.norm.sf(np.abs(_z)),
        },
        index=["(intercept)", "weight"],
    )
    _sep = abs(_beta[1]) > 15
    mo.vstack(
        [
            mo.ui.table(_tbl.round(4).reset_index(names="coefficient"), selection=None),
            mo.md(
                f"Log-likelihood at the maximum: **{mice_ll:.2f}**."
                + (
                    " ⚠️ The classes are perfectly separated: the estimates run off toward infinity and the standard errors are meaningless."
                    if _sep
                    else ""
                )
            ),
        ]
    )
    return (mice_ll,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A discrete predictor: the design matrix

    Like a t-test, a 0/1 predictor gets a **design matrix**: a column of 1s (the intercept, here the log(odds) for the **normal gene**) and a column that is 1 only for **mutated** mice.

    $$\log(\text{odds of obesity}) = \underbrace{\log(\text{odds}_\text{normal})}_{\beta_0} \times 1 + \underbrace{\log\!\left(\frac{\text{odds}_\text{mutated}}{\text{odds}_\text{normal}}\right)}_{\beta_1} \times \text{mutated}$$

    So $\beta_1$ is a **log(odds ratio)**: section 2 and this section are the same idea.
    """)
    return


@app.cell
def gene_controls(mo):
    g_n1 = mo.ui.slider(1, 15, value=2, label="normal gene: obese", show_value=True)
    g_n0 = mo.ui.slider(1, 15, value=9, label="normal gene: not obese", show_value=True)
    g_m1 = mo.ui.slider(1, 15, value=7, label="mutated gene: obese", show_value=True)
    g_m0 = mo.ui.slider(
        1, 15, value=3, label="mutated gene: not obese", show_value=True
    )
    mo.hstack([mo.vstack([g_n1, g_n0]), mo.vstack([g_m1, g_m0])], justify="start")
    return g_m0, g_m1, g_n0, g_n1


@app.cell
def gene_fit(fit_logistic, g_m0, g_m1, g_n0, g_n1, mo, np, pd, stats):
    _mut = np.r_[np.zeros(g_n1.value + g_n0.value), np.ones(g_m1.value + g_m0.value)]
    _y = np.r_[
        np.ones(g_n1.value),
        np.zeros(g_n0.value),
        np.ones(g_m1.value),
        np.zeros(g_m0.value),
    ]
    _beta, _se, _ = fit_logistic(np.c_[np.ones(len(_y)), _mut], _y)
    _z = _beta / _se
    _tbl = pd.DataFrame(
        {
            "estimate": _beta,
            "by hand": [
                np.log(g_n1.value / g_n0.value),
                np.log(g_m1.value / g_m0.value) - np.log(g_n1.value / g_n0.value),
            ],
            "std. error": _se,
            "z value": _z,
            "Pr(>|z|)": 2 * stats.norm.sf(np.abs(_z)),
        },
        index=["intercept = log(odds normal)", "mutated = log(odds ratio)"],
    )
    mo.vstack(
        [
            mo.ui.table(_tbl.round(4).reset_index(names="coefficient"), selection=None),
            mo.md(
                f"By hand: intercept = log({g_n1.value}/{g_n0.value}), mutated = log({g_m1.value}/{g_m0.value}) − log({g_n1.value}/{g_n0.value}). "
                "With the video's counts: **−1.5** and **2.35**; the intercept is not significant, the gene effect is (p < 0.05)."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. McFadden's R² and the p-value

    Linear regression's $R^2 = \frac{SS(\text{mean}) - SS(\text{fit})}{SS(\text{mean})}$ needs residuals, which do not exist on the log(odds) scale.
    **McFadden's pseudo R²** uses log-likelihoods instead (there are more than 10 pseudo R²s; this is the one the video uses):

    - $LL(\text{fit})$: the best fitted line.
    - $LL(\text{overall probability})$: a flat line at the share of obese mice, ignoring weight.

    $$R^2 = \frac{LL(\text{overall}) - LL(\text{fit})}{LL(\text{overall})}, \qquad \text{p-value: } 2\,[LL(\text{fit}) - LL(\text{overall})] \sim \chi^2_{\,\text{df}}$$

    df = parameters in the fit (2) − parameters in the overall model (1) = 1. The numbers below follow the mice in the widget above, so try the three presets.
    """)
    return


@app.cell
def r2_view(COLORS, alt, loglik, mice, mice_ll, mo, np, pd, stats):
    _P = np.array(mice.value["points"])
    _y = _P[:, 1]
    _pbar = _y.mean()
    _ll0 = loglik(np.full(len(_y), _pbar), _y)
    _r2 = (_ll0 - mice_ll) / _ll0 if _ll0 < 0 else float("nan")
    _stat = 2 * (mice_ll - _ll0)
    _p = stats.chi2.sf(_stat, 1)
    _g = np.linspace(0.01, max(12, _stat + 2), 300)
    _chart = (
        alt.Chart(pd.DataFrame({"x": _g, "density": stats.chi2.pdf(_g, 1)}))
        .mark_area(color=COLORS["ghost"], opacity=0.3)
        .encode(
            x=alt.X("x:Q", title="2 × (LL(fit) − LL(overall))"),
            y=alt.Y("density:Q", scale=alt.Scale(domain=[0, 1])),
        )
        + alt.Chart(
            pd.DataFrame(
                {"x": _g[_g >= _stat], "density": stats.chi2.pdf(_g[_g >= _stat], 1)}
            )
        )
        .mark_area(color=COLORS["stat"], opacity=0.7)
        .encode(x="x:Q", y="density:Q")
        + alt.Chart(pd.DataFrame({"x": [_stat]}))
        .mark_rule(color=COLORS["stat"], strokeWidth=3)
        .encode(x="x:Q")
    ).properties(
        width="container",
        height=180,
        title="Chi-square distribution, 1 degree of freedom (orange area = p-value)",
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{mice_ll:.2f}", label="LL(fit)", bordered=True),
                    mo.stat(
                        f"{_ll0:.2f}",
                        label=f"LL(overall), p = {_pbar:.2f}",
                        bordered=True,
                    ),
                    mo.stat(f"{_r2:.2f}", label="McFadden R²", bordered=True),
                    mo.stat(f"{_stat:.2f}", label="χ² statistic", bordered=True),
                    mo.stat(f"{_p:.3g}", label="p-value", bordered=True),
                ],
                justify="start",
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md("""
    **Try this**

    1. **The video's mice**: the video gets LL(fit) = −3.77, LL(overall) = −6.18, R² = **0.39**, χ² = 4.82, p = **0.03**. The reconstructed mice here give similar values.
    2. **useless predictor**: the fitted slope is almost 0, so LL(fit) ≈ LL(overall) and **R² ≈ 0**.
    3. **perfect predictor**: LL(fit) → 0 (every likelihood → 1), so **R² → 1**.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Saturated models and deviance

    Three models span the range of possible fits:

    - the **null model**: one parameter (the overall probability, or one mean),
    - the **proposed model**: the one you fit,
    - the **saturated model**: one parameter per data point, so it fits every point perfectly.

    In general, $R^2 = \frac{LL(\text{null}) - LL(\text{proposed})}{LL(\text{null}) - LL(\text{saturated})}$, and the **deviances** are likelihood-ratio statistics:

    $$\text{residual deviance} = 2\,[LL(\text{sat}) - LL(\text{proposed})], \qquad \text{null deviance} = 2\,[LL(\text{sat}) - LL(\text{null})]$$

    Null deviance − residual deviance $= 2\,[LL(\text{proposed}) - LL(\text{null})]$: the χ² statistic from section 5.

    **Why the saturated term matters:** with continuous data, likelihoods are **densities** and can exceed 1, so log-likelihoods can be **positive** and McFadden's
    formula without $LL(\text{sat})$ can give nonsense (the video: R² = 1.36). Try it with six mouse weights, modelled with normal distributions of known SD:
    """)
    return


@app.cell
def sat_controls(mo):
    sat_sd = mo.ui.slider(
        0.1,
        2.0,
        step=0.05,
        value=0.3,
        label="known SD of the normal distributions",
        show_value=True,
    )
    sat_sd
    return (sat_sd,)


@app.cell
def sat_demo(mo, np, sat_sd, stats):
    _w = np.array([2.1, 2.5, 2.9, 3.6, 4.0, 4.5])
    _grp = np.array([0, 0, 0, 1, 1, 1])
    _sd = sat_sd.value
    _ll_null = float(stats.norm.logpdf(_w, _w.mean(), _sd).sum())
    _means = np.array([_w[_grp == g].mean() for g in (0, 1)])[_grp]
    _ll_prop = float(stats.norm.logpdf(_w, _means, _sd).sum())
    _ll_sat = float(stats.norm.logpdf(_w, _w, _sd).sum())
    _naive = (_ll_null - _ll_prop) / _ll_null
    _r2 = (_ll_null - _ll_prop) / (_ll_null - _ll_sat)
    _resdev, _nulldev = 2 * (_ll_sat - _ll_prop), 2 * (_ll_sat - _ll_null)
    mo.md(
        f"""
    Weights {", ".join(f"{v:g}" for v in _w)}; the proposed model gives each group of three its own mean.

    | model | parameters | log-likelihood |
    |---|---|---|
    | null (one mean) | 1 | {_ll_null:.2f} |
    | proposed (two means) | 2 | {_ll_prop:.2f} |
    | saturated (one mean per mouse) | 6 | {_ll_sat:.2f} |

    | quantity | value |
    |---|---|
    | R² **without** LL(sat): (LL(null) − LL(prop)) / LL(null) | **{_naive:.2f}** {"⚠️ outside 0 to 1" if not 0 <= _naive <= 1 else ""} |
    | R² **with** LL(sat) | **{_r2:.2f}** |
    | residual deviance, df = 6 − 2 = 4 | {_resdev:.2f} (p = {stats.chi2.sf(_resdev, 4):.3g}) |
    | null deviance, df = 6 − 1 = 5 | {_nulldev:.2f} (p = {stats.chi2.sf(_nulldev, 5):.3g}) |
    | null − residual deviance, df = 1 | {_nulldev - _resdev:.2f} (p = {stats.chi2.sf(_nulldev - _resdev, 1):.3g}) |

    Make the SD small and the log-likelihoods become positive: the naive R² breaks, the one with LL(sat) does not.
    For **logistic regression**, the saturated model gives every point likelihood 1, so $LL(\\text{{sat}}) = 0$, the deviances are just $-2 \\times LL$, and McFadden's formula is fine.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Deviance residuals

    The residual deviance is a **sum over the data points**, one term $2\,[LL_i(\text{sat}) - LL_i(\text{proposed})]$ per point.
    A **deviance residual** is the square root of one term, with a **+** sign for points above the squiggle (obese) and **−** for points below.
    Squared and added up, they give the residual deviance, just like least-squares residuals give the sum of squares. Large ones flag possible **outliers or mislabelled samples**.
    Click a mouse in the widget of section 3 to mislabel it and watch its residual.
    """)
    return


@app.cell
def dev_resid(COLORS, alt, fit_logistic, mice, mo, np, pd, sigmoid):
    _P = np.array(mice.value["points"])
    _X = np.c_[np.ones(len(_P)), _P[:, 0]]
    _y = _P[:, 1]
    _beta, _, _ll = fit_logistic(_X, _y)
    _p = np.clip(sigmoid(_X @ _beta), 1e-12, 1 - 1e-12)
    _r = np.sign(_y - _p) * np.sqrt(-2 * (_y * np.log(_p) + (1 - _y) * np.log(1 - _p)))
    _df = pd.DataFrame(
        {
            "mouse": np.arange(1, len(_y) + 1),
            "deviance residual": _r,
            "class": np.where(_y == 1, "obese", "not obese"),
            "weight": _P[:, 0],
        }
    )
    _chart = (
        alt.Chart(_df)
        .mark_bar(size=14)
        .encode(
            x=alt.X("mouse:O"),
            y=alt.Y("deviance residual:Q"),
            color=alt.Color(
                "class:N",
                scale=alt.Scale(
                    domain=["obese", "not obese"], range=[COLORS["one"], COLORS["zero"]]
                ),
            ),
            tooltip=[
                "mouse",
                "weight",
                "class",
                alt.Tooltip("deviance residual:Q", format=".2f"),
            ],
        )
        + alt.Chart(pd.DataFrame({"y": [-2, 2]}))
        .mark_rule(strokeDash=[4, 4], color=COLORS["ghost"])
        .encode(y="y:Q")
    ).properties(width="container", height=200)
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Σ residual² = **{np.sum(_r**2):.2f}** = residual deviance −2·LL(fit) = **{-2 * _ll:.2f}**. Dashed lines at ±2 mark unusually large residuals."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Logistic regression on real data (the R video, in Python)

    The R video uses the UCI **Cleveland heart disease** data: name the columns, turn '?' into missing values and drop the **6** incomplete rows (303 → **297**),
    make the categorical columns factors, and code `hd` as healthy (0) / unhealthy (1). Here `statsmodels` plays the role of R's `glm(..., family = "binomial")`.
    """)
    return


@app.cell
def heart(mo, np, pd):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    _cols = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "hd",
    ]
    heart_raw = pd.read_csv(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        header=None,
        names=_cols,
        na_values="?",
    )
    heart = heart_raw.dropna().copy()
    heart["hd"] = (heart["hd"] > 0).astype(int)
    heart["sex"] = np.where(heart["sex"] == 1, "M", "F")
    m_sex = smf.glm("hd ~ C(sex)", heart, family=sm.families.Binomial()).fit()
    _f = "hd ~ age + C(sex) + C(cp) + trestbps + chol + C(fbs) + C(restecg) + thalach + C(exang) + oldpeak + C(slope) + C(ca) + C(thal)"
    m_full = smf.glm(_f, heart, family=sm.families.Binomial()).fit()
    mo.md(
        f"{len(heart_raw)} rows → {len(heart)} after dropping missing values. Restecg level 1 has only **{int((heart['restecg'] == 1).sum())}** patients, as the video notices with `xtabs`."
    )
    return heart, m_full, m_sex


@app.cell
def heart_models(fit_logistic, heart, m_full, m_sex, mo, np, pd, stats):
    def _summary(m):
        return (
            pd.DataFrame(
                {
                    "estimate": m.params,
                    "std. error": m.bse,
                    "z value": m.tvalues,
                    "Pr(>|z|)": m.pvalues,
                }
            )
            .round(4)
            .reset_index(names="coefficient")
        )

    _b, _, _ = fit_logistic(
        np.c_[np.ones(len(heart)), (heart["sex"] == "M").astype(float)],
        heart["hd"].to_numpy(),
    )
    _ll0, _ll = -m_full.null_deviance / 2, -m_full.deviance / 2
    _r2 = (_ll0 - _ll) / _ll0
    _df = len(m_full.params) - 1
    _p = stats.chi2.sf(2 * (_ll - _ll0), _df)
    _int, _sexm = m_sex.params.iloc[0], m_sex.params.iloc[1]
    mo.vstack(
        [
            mo.md("### `hd ~ sex`"),
            mo.ui.table(_summary(m_sex), selection=None),
            mo.md(
                f"""
    The video's R output: intercept **−1.0438**, sexM **1.2737**. This notebook's own Newton fit gives {_b[0]:.4f} and {_b[1]:.4f}.

    - intercept = log(odds) of heart disease for **females**: odds {np.exp(_int):.3f}, probability **{1 / (1 + np.exp(-_int)):.2f}**
    - sexM = **log(odds ratio)** male vs female: odds ratio e^{_sexm:.4f} = **{np.exp(_sexm):.2f}**; a male's probability is **{1 / (1 + np.exp(-(_int + _sexm))):.2f}**
    - null deviance {m_sex.null_deviance:.1f}, residual deviance {m_sex.deviance:.1f}, AIC {m_sex.aic:.1f}
    """
            ),
            mo.md("### `hd ~ .` (all variables)"),
            mo.ui.table(_summary(m_full), selection=None, page_size=8),
            mo.md(
                f"Residual deviance **{m_full.deviance:.1f}** (sex-only: {m_sex.deviance:.1f}), AIC **{m_full.aic:.1f}**. "
                f"McFadden R² = (LL(null) − LL(proposed)) / LL(null) with LL = −deviance / 2: **{_r2:.2f}** (the video: 0.55). "
                f"χ² = {2 * (_ll - _ll0):.1f} on {_df} df, p = **{_p:.2g}**."
            ),
        ]
    )
    return


@app.cell
def heart_plot(COLORS, alt, heart, m_full, mo, pd):
    _df = pd.DataFrame(
        {
            "probability": m_full.fittedvalues.to_numpy(),
            "heart disease": heart["hd"].map({0: "healthy", 1: "unhealthy"}).to_numpy(),
        }
    )
    _df = _df.sort_values("probability").reset_index(drop=True)
    _df["rank"] = _df.index + 1
    _chart = (
        alt.Chart(_df)
        .mark_circle(size=40, opacity=0.8)
        .encode(
            x=alt.X("rank:Q", title="patients ranked by predicted probability"),
            y=alt.Y("probability:Q", title="predicted probability of heart disease"),
            color=alt.Color(
                "heart disease:N",
                scale=alt.Scale(
                    domain=["healthy", "unhealthy"],
                    range=[COLORS["zero"], COLORS["one"]],
                ),
            ),
            tooltip=[
                "rank",
                alt.Tooltip("probability:Q", format=".2f"),
                "heart disease",
            ],
        )
        .properties(
            width="container",
            height=260,
            title="The video's final plot: most unhealthy patients get high probabilities",
        )
    )
    _acc = float(
        ((_df["probability"] > 0.5) == (_df["heart disease"] == "unhealthy")).mean()
    )
    mo.vstack(
        [
            _chart,
            mo.md(
                f"Training accuracy at a 0.5 cut-off: **{_acc:.0%}**. The video's next step would be cross-validation, to check the model on patients it has not seen."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 9. Quiz
    """)
    return


@app.cell
def quiz(mo):
    quiz_questions = {
        "q1": ("5 wins and 3 losses: the odds are…", ["0.625", "1.7", "0.6"], "1.7"),
        "q2": (
            "Why take the log of the odds?",
            [
                "to make it symmetric around 0",
                "to make it positive",
                "to make it a probability",
            ],
            "to make it symmetric around 0",
        ),
        "q3": (
            "The log(odds ratio) of 23/117 vs 6/210 is about…",
            ["6.88", "1.93", "0.47"],
            "1.93",
        ),
        "q4": (
            "On the log(odds) axis, logistic regression is…",
            ["an S-shaped curve", "a straight line", "a step function"],
            "a straight line",
        ),
        "q5": (
            "The line is fitted by…",
            ["least squares", "maximum likelihood", "the median"],
            "maximum likelihood",
        ),
        "q6": (
            "A not-obese mouse's likelihood is…",
            ["p", "1 − p", "log(odds)"],
            "1 − p",
        ),
        "q7": (
            "McFadden's R² compares LL(fit) with…",
            ["LL of the overall probability (flat line)", "the sum of squares", "zero"],
            "LL of the overall probability (flat line)",
        ),
        "q8": ("For logistic regression, LL(saturated) is…", ["0", "1", "−∞"], "0"),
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

    | idea | formula | meaning |
    |---|---|---|
    | odds | $p / (1 - p)$ | happening vs not happening |
    | log(odds), logit | $\log\frac{p}{1-p}$ | symmetric around 0; roughly normal |
    | odds ratio | $\frac{a/b}{c/d}$, SE of its log $= \sqrt{1/a + 1/b + 1/c + 1/d}$ | effect size; Fisher, χ² or Wald test |
    | model | $\log(\text{odds}) = \beta_0 + \beta_1 x$, $p = \frac{e^{\log(\text{odds})}}{1 + e^{\log(\text{odds})}}$ | a straight line on the log(odds) scale |
    | coefficients | slope = change in log(odds); 0/1 predictor = log(odds ratio) | Wald z = estimate / SE |
    | fitting | maximize $\sum \log(p_i)$ (1s) $+ \sum \log(1 - p_i)$ (0s) | maximum likelihood |
    | McFadden R² | $\frac{LL(\text{overall}) - LL(\text{fit})}{LL(\text{overall})}$ | effect size of the whole model |
    | p-value | $2\,[LL(\text{fit}) - LL(\text{overall})] \sim \chi^2$, df = difference in parameters | likelihood-ratio test |
    | deviance | residual $= 2[LL(\text{sat}) - LL(\text{fit})]$, null $= 2[LL(\text{sat}) - LL(\text{null})]$; $LL(\text{sat}) = 0$ here | deviance residuals: signed √ of each point's share |
    """)
    return


if __name__ == "__main__":
    app.run()
