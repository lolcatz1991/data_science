import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import functools

    import altair as alt
    import anywidget
    import marimo as mo
    import numpy as np
    import pandas as pd
    import traitlets
    from scipy.linalg import cho_factor, cho_solve, solve_triangular
    from scipy.stats import norm
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return (
        SVC,
        StandardScaler,
        alt,
        anywidget,
        cho_factor,
        cho_solve,
        cross_val_score,
        functools,
        load_breast_cancer,
        make_pipeline,
        mo,
        norm,
        np,
        pd,
        solve_triangular,
        traitlets,
    )


@app.cell(hide_code=True)
def title(mo):
    mo.vstack(
        [
            mo.md(r"""
    # Bayesian optimization: sausage plots, and where to look next
    *An interactive companion to Computerphile's **"Using Bayesian Approaches & Sausage Plots to Improve Machine Learning"**,
    with Professor Mike Osborne (University of Oxford).*

    Machine learning *connects the dots*. Bayesian machine learning also says **how sure it is** between and away from
    the dots, which gives the "sausage plot". Bayesian optimization then uses that uncertainty to make a **decision**:
    *where should the next expensive experiment go?* It balances **exploitation** (dig near the best result) against
    **exploration** (gamble on the unknown).
    """),
            mo.Html(
                '<iframe width="560" height="315" src="https://www.youtube.com/embed/NuBd2HKkJK4" title="Bayesian Approaches & Sausage Plots" frameborder="0" allow="accelerometer; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>'
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def colors(mo):
    mo.md(r"""
    ### Colour language (the same as the whiteboard in the video)
    | colour | meaning |
    |---|---|
    | **✕ dark crosses** | observations (expensive evaluations) |
    | <span style="color:#1f77b4">**blue**</span> | the *true* function, normally hidden |
    | <span style="color:#d62728">**red**</span> | best guess (posterior mean μ(x)) |
    | <span style="color:#ff7f0e">**orange**</span> | envelope of uncertainty μ ± 2σ, and plausible sample functions |
    | <span style="color:#2ca02c">**green**</span> | acquisition function: how valuable the next evaluation at x is |
    | <span style="color:#6c5b7b">**purple**</span> | your own choices |
    """)
    return


@app.cell
def bo_core(cho_factor, cho_solve, norm, np, solve_triangular):
    # Shared maths: a Gaussian process surrogate, acquisition functions and the BO loop.
    GRID = np.linspace(0, 10, 401)
    COL = {
        "truth": "#1f77b4",
        "mean": "#d62728",
        "band": "#ff7f0e",
        "acq": "#2ca02c",
        "obs": "#444444",
        "user": "#6c5b7b",
        "ghost": "#999999",
    }

    def kernel(a, b, ell, sf=1.0):
        """Squared-exponential (RBF) kernel: nearby x values have similar f(x)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        return sf**2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell**2)

    def gp_posterior(X, y, Xs, ell, sf=1.0, noise=1e-3):
        """Posterior mean and standard deviation of a GP (prior mean = mean of y)."""
        X, y, Xs = np.asarray(X, float), np.asarray(y, float), np.asarray(Xs, float)
        if len(X) == 0:
            return np.zeros_like(Xs), np.full_like(Xs, sf)
        m = y.mean()
        K = kernel(X, X, ell, sf) + (noise**2 + 1e-9) * np.eye(len(X))
        cf = cho_factor(K, lower=True)
        Ks = kernel(X, Xs, ell, sf)
        mu = m + Ks.T @ cho_solve(cf, y - m)
        v = solve_triangular(cf[0], Ks, lower=True)
        var = np.clip(sf**2 - (v**2).sum(0), 1e-12, None)
        return mu, np.sqrt(var)

    def acquisition(name, mu, sd, best, param):
        """Acquisition for *minimization*. Larger = more valuable to evaluate next."""
        sd = np.maximum(sd, 1e-9)
        if name == "EI":  # expected improvement over the best value so far
            imp = best - mu - param
            z = imp / sd
            return np.maximum(imp * norm.cdf(z) + sd * norm.pdf(z), 0.0)
        if name == "PI":  # probability of improving by at least `param`
            return norm.cdf((best - mu - param) / sd)
        if (
            name == "LCB"
        ):  # optimism: lower confidence bound μ − κσ (shifted so min = 0)
            s = -(mu - param * sd)
            return s - s.min()
        raise ValueError(name)

    def run_bo(
        f, x0, n_iter, acq="EI", param=0.01, ell=1.0, sf=1.0, noise=1e-3, grid=GRID
    ):
        """Run Bayesian optimization. Returns one state per iteration (model before choosing x_next)."""
        X = [float(x) for x in x0]
        y = [float(f(x)) for x in X]
        states = []
        for t in range(n_iter + 1):
            mu, sd = gp_posterior(X, y, grid, ell, sf, noise)
            a = acquisition(acq, mu, sd, min(y), param)
            x_next = float(grid[np.argmax(a)])
            states.append(
                {
                    "X": np.array(X),
                    "y": np.array(y),
                    "mu": mu,
                    "sd": sd,
                    "acq": a,
                    "x_next": x_next,
                }
            )
            if t < n_iter:
                X.append(x_next)
                y.append(float(f(x_next)))
        return states

    def random_search_gap(f, n_evals, f_min, lo=0.0, hi=10.0, seeds=300):
        """Average (best found − true minimum) after k random evaluations, k = 1..n_evals."""
        rng = np.random.default_rng(0)
        vals = f(rng.uniform(lo, hi, size=(seeds, n_evals)))
        return np.minimum.accumulate(vals, axis=1).mean(0) - f_min

    def _bump(x, c, w):
        return np.exp(-0.5 * ((np.asarray(x) - c) / w) ** 2)

    OBJECTIVES = {
        "Two basins (video-style)": lambda x: (
            0.6 * np.sin(0.9 * np.asarray(x))
            - 1.2 * _bump(x, 3.2, 0.7)
            - 2.2 * _bump(x, 8.6, 0.45)
            + 0.2
        ),
        "Smooth bowl": lambda x: 0.08 * (np.asarray(x) - 6.3) ** 2 - 1.2,
        "Wiggly (many local minima)": lambda x: (
            0.5 * np.sin(3.2 * np.asarray(x)) + 0.04 * (np.asarray(x) - 4) ** 2 - 0.8
        ),
        "Needle in a haystack": lambda x: (
            0.3 * np.sin(0.8 * np.asarray(x)) - 2.2 * _bump(x, 7.3, 0.12)
        ),
    }
    VIDEO_X0 = [1.0, 3.8, 6.0]
    return (
        COL,
        GRID,
        OBJECTIVES,
        VIDEO_X0,
        acquisition,
        gp_posterior,
        random_search_gap,
        run_bo,
    )


@app.cell
def charts(COL, alt, pd):
    def sausage_chart(
        grid,
        mu,
        sd,
        X,
        y,
        truth=None,
        width=640,
        height=240,
        title="",
        ghost=None,
        ydomain=(-3, 3),
    ):
        """Layered sausage plot: envelope (orange), mean (red), truth (blue), observations (crosses)."""
        df = pd.DataFrame({"x": grid, "mu": mu, "lo": mu - 2 * sd, "hi": mu + 2 * sd})
        if truth is not None:
            df["truth"] = truth
        if ghost is not None:
            df["ghost"] = ghost
        base = alt.Chart(df).encode(x=alt.X("x:Q", title="x"))
        sc = alt.Scale(domain=list(ydomain), clamp=True)
        layers = [
            base.mark_area(color=COL["band"], opacity=0.3).encode(
                y=alt.Y("lo:Q", scale=sc, title="f(x)"), y2="hi:Q"
            ),
        ]
        if ghost is not None:
            layers.append(
                base.mark_line(color=COL["ghost"], strokeDash=[4, 4]).encode(
                    y=alt.Y("ghost:Q", scale=sc)
                )
            )
        if truth is not None:
            layers.append(
                base.mark_line(color=COL["truth"], strokeWidth=2).encode(
                    y=alt.Y("truth:Q", scale=sc)
                )
            )
        layers.append(
            base.mark_line(color=COL["mean"], strokeWidth=2.5).encode(
                y=alt.Y("mu:Q", scale=sc)
            )
        )
        obs = pd.DataFrame({"x": X, "y": y, "order": range(1, len(X) + 1)})
        layers.append(
            alt.Chart(obs)
            .mark_point(
                shape="cross", size=150, color=COL["obs"], filled=True, angle=45
            )
            .encode(x="x:Q", y=alt.Y("y:Q", scale=sc), tooltip=["order", "x", "y"])
        )
        return alt.layer(*layers).properties(width=width, height=height, title=title)

    def acq_chart(grid, a, x_next, width=640, height=110, title="acquisition function"):
        """Green acquisition curve with its maximum marked."""
        df = pd.DataFrame({"x": grid, "a": a})
        line = (
            alt.Chart(df)
            .mark_area(color=COL["acq"], opacity=0.35, line={"color": COL["acq"]})
            .encode(x=alt.X("x:Q", title="x"), y=alt.Y("a:Q", title="value"))
        )
        rule = (
            alt.Chart(pd.DataFrame({"x": [x_next]}))
            .mark_rule(color=COL["acq"], strokeWidth=2, strokeDash=[6, 3])
            .encode(x="x:Q")
        )
        return (line + rule).properties(width=width, height=height, title=title)

    return acq_chart, sausage_chart


@app.cell(hide_code=True)
def s1_intro(mo):
    mo.md(r"""
    ## 1 · Connecting the dots, and saying how sure you are

    > *"One of the most intuitive ways to view machine learning is as a means of connecting dots."*

    Most methods stop at the **line of best fit** (red). The Bayesian approach also draws
    **envelopes of uncertainty** (orange) around it. These are the *sausage plots*. Close to the crosses the sausage
    is thin: we are confident. Between and away from the crosses it gets fat, because *many different functions agree with
    what we have seen*. Each orange sample line is **one plausible function**.

    The model used here is a **Gaussian process** with prior mean = mean of the observations and an RBF kernel
    $k(x,x') = \sigma_f^2 \exp\!\big(-\tfrac{(x-x')^2}{2\ell^2}\big)$. The length-scale $\ell$ says how far an observation's
    influence reaches. For a deeper look, see `probabilistic_models/gaussian_processes.py`.

    **Use the canvas:** click to add a cross · drag a cross · double-click a cross to remove it.
    """)
    return


@app.cell
def widgets(anywidget, traitlets):
    # Shared JS: tiny Gaussian-process implementation + SVG helpers (runs at 60 fps while you drag).
    GP_JS = r"""
    const NS = "http://www.w3.org/2000/svg";
    function chol(A) {
      const n = A.length, L = A.map(r => r.map(() => 0));
      for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
        let s = A[i][j];
        for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
      }
      return L;
    }
    function fwd(L, b) { const n = b.length, x = new Array(n);
      for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * x[k]; x[i] = s / L[i][i]; } return x; }
    function bwd(L, b) { const n = b.length, x = new Array(n);
      for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; } return x; }
    function gpPost(X, Y, Xs, ell, sf, sn, wantCov) {
      const kf = (a, b) => sf * sf * Math.exp(-0.5 * ((a - b) / ell) ** 2);
      const n = Math.min(X.length, Y.length);
      const m = n ? Y.slice(0, n).reduce((a, b) => a + b, 0) / n : 0;
      let V = Xs.map(() => []), mu = Xs.map(() => m);
      if (n) {
        const K = []; for (let i = 0; i < n; i++) { K.push([]); for (let j = 0; j < n; j++) K[i].push(kf(X[i], X[j]) + (i === j ? sn * sn + 1e-9 : 0)); }
        const L = chol(K), alpha = bwd(L, fwd(L, Y.slice(0, n).map(v => v - m)));
        V = Xs.map(xs => fwd(L, X.slice(0, n).map(xi => kf(xi, xs))));
        mu = Xs.map((xs, j) => { let s = m; for (let i = 0; i < n; i++) s += kf(X[i], xs) * alpha[i]; return s; });
      }
      const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
      const sd = Xs.map((xs, j) => Math.sqrt(Math.max(sf * sf - dot(V[j], V[j]), 1e-12)));
      let cov = null;
      if (wantCov) cov = Xs.map((a, i) => Xs.map((b, j) => kf(a, b) - dot(V[i], V[j]) + (i === j ? 1e-4 * sf * sf : 0)));
      return { mu, sd, cov };
    }
    function interp(x, G, Vv) { const t = (x - G[0]) / (G[1] - G[0]);
      const i = Math.max(0, Math.min(G.length - 2, Math.floor(t))), f = t - i; return Vv[i] * (1 - f) + Vv[i + 1] * f; }
    function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
    function makeFrame(el, W, H, P, XMIN, XMAX, YMIN, YMAX) {
      const svg = document.createElementNS(NS, "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      Object.assign(svg.style, { width: "100%", maxWidth: W + "px", userSelect: "none", touchAction: "none", cursor: "crosshair" });
      el.appendChild(svg);
      const mk = (tag, attrs, parent = svg) => { const e = document.createElementNS(NS, tag);
        for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
      const sx = v => P.l + (v - XMIN) / (XMAX - XMIN) * (W - P.l - P.r);
      const sy = v => P.t + (YMAX - v) / (YMAX - YMIN) * (H - P.t - P.b);
      const ix = p => XMIN + (p - P.l) / (W - P.l - P.r) * (XMAX - XMIN);
      const iy = p => YMAX - (p - P.t) / (H - P.t - P.b) * (YMAX - YMIN);
      const toSvg = e => { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); };
      const cid = "clip" + Math.random().toString(36).slice(2);
      const line = (xs, ys) => xs.map((x, i) => (i ? "L" : "M") + sx(x).toFixed(1) + "," + sy(ys[i]).toFixed(1)).join("");
      function axes() {
        svg.innerHTML = "";
        const cp = mk("clipPath", { id: cid }, mk("defs", {}));
        mk("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b }, cp);
        mk("rect", { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, fill: "transparent", stroke: "#8884" });
        for (let x = Math.ceil(XMIN); x <= XMAX; x++) { mk("line", { x1: sx(x), x2: sx(x), y1: P.t, y2: H - P.b, stroke: "#8882" });
          const t = mk("text", { x: sx(x), y: H - P.b + 16, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }); t.textContent = x; }
        for (let y = Math.ceil(YMIN); y <= YMAX; y++) { mk("line", { x1: P.l, x2: W - P.r, y1: sy(y), y2: sy(y), stroke: "#8882" });
          const t = mk("text", { x: P.l - 6, y: sy(y) + 4, "text-anchor": "end", "font-size": 11, fill: "currentColor" }); t.textContent = y; }
        return mk("g", { "clip-path": `url(#${cid})` });
      }
      const cross = (g, x, y, color, r = 7) => { mk("path", { d: `M${sx(x) - r},${sy(y) - r}L${sx(x) + r},${sy(y) + r}M${sx(x) - r},${sy(y) + r}L${sx(x) + r},${sy(y) - r}`,
        stroke: color, "stroke-width": 3.5, "stroke-linecap": "round" }, g); };
      return { svg, mk, sx, sy, ix, iy, toSvg, line, axes, cross };
    }
    function makeBar(el) {
      const bar = document.createElement("div");
      bar.style.cssText = "display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:4px 0 6px 0;font:13px system-ui,sans-serif";
      el.appendChild(bar);
      const btn = (t, fn) => { const b = document.createElement("button"); b.textContent = t; b.onclick = fn;
        b.style.cssText = "padding:3px 10px;border-radius:6px;border:1px solid #8888;background:transparent;color:inherit;cursor:pointer"; bar.appendChild(b); return b; };
      return { bar, btn };
    }
    """

    class SausageCanvas(anywidget.AnyWidget):
        _esm = (
            GP_JS
            + r"""
    function render({ model, el }) {
      const W = 680, H = 320, XMIN = 0, XMAX = 10, YMIN = -3, YMAX = 3;
      const { bar, btn } = makeBar(el);
      const GX = Array.from({ length: 121 }, (_, i) => i / 12);
      const TG = model.get("truth").map((_, i, a) => i * 10 / (a.length - 1));
      const setPts = (xs, ys) => { model.set("ys", ys); model.set("xs", xs); model.save_changes(); };
      btn("Video's 3 crosses", () => { const xs = [1.0, 3.8, 6.0]; setPts(xs, xs.map(x => interp(x, TG, model.get("truth")))); });
      btn("Snap crosses onto the blue curve", () => { const xs = model.get("xs"); setPts([...xs], xs.map(x => interp(x, TG, model.get("truth")))); });
      btn("Clear", () => setPts([], []));
      const ctl = (label, key, min, max, step) => {
        const w = document.createElement("label"); w.style.cssText = "display:flex;gap:4px;align-items:center";
        const r = document.createElement("input"); Object.assign(r, { type: "range", min, max, step }); r.value = model.get(key);
        const out = document.createElement("b"); out.textContent = model.get(key);
        r.oninput = () => { const v = step >= 1 ? parseInt(r.value) : parseFloat(r.value); model.set(key, v); out.textContent = v; };
        r.onchange = () => model.save_changes();
        w.append(label, r, out); bar.appendChild(w);
      };
      ctl("length-scale ℓ", "ell", 0.2, 4, 0.1);
      ctl("sample functions", "n_samples", 0, 6, 1);
      const cb = document.createElement("label"); const ci = document.createElement("input"); ci.type = "checkbox";
      ci.checked = model.get("show_truth"); ci.onchange = () => { model.set("show_truth", ci.checked); model.save_changes(); };
      cb.append(ci, " show true function"); bar.appendChild(cb);

      const F = makeFrame(el, W, H, { l: 36, r: 12, t: 12, b: 26 }, XMIN, XMAX, YMIN, YMAX);
      const rng = mulberry(7), Z = Array.from({ length: 6 }, () => GX.map(() => {
        const u = Math.max(rng(), 1e-9), v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }));
      function draw() {
        const xs = model.get("xs"), ys = model.get("ys"), n = Math.min(xs.length, ys.length);
        const ns = model.get("n_samples");
        const g = F.axes();
        const { mu, sd, cov } = gpPost(xs.slice(0, n), ys.slice(0, n), GX, model.get("ell"), 1.0, 1e-3, ns > 0);
        const up = mu.map((m, i) => m + 2 * sd[i]), lo = mu.map((m, i) => m - 2 * sd[i]);
        F.mk("path", { d: F.line(GX, up) + F.line([...GX].reverse(), [...lo].reverse()).replace("M", "L") + "Z", fill: "#ff7f0e", opacity: 0.28 }, g);
        if (ns > 0) { const L = chol(cov);
          for (let s = 0; s < ns; s++) { const f = GX.map((_, i) => { let v = mu[i]; for (let k = 0; k <= i; k++) v += L[i][k] * Z[s][k]; return v; });
            F.mk("path", { d: F.line(GX, f), fill: "none", stroke: "#ff7f0e", "stroke-width": 1.4, opacity: 0.9 }, g); } }
        if (model.get("show_truth")) F.mk("path", { d: F.line(TG, model.get("truth")), fill: "none", stroke: "#1f77b4", "stroke-width": 2.5 }, g);
        F.mk("path", { d: F.line(GX, mu), fill: "none", stroke: "#d62728", "stroke-width": 3 }, g);
        for (let i = 0; i < n; i++) F.cross(g, xs[i], ys[i], "currentColor");
      }
      let drag = -1;
      const hitTest = p => { const xs = model.get("xs"), ys = model.get("ys"); let hit = -1;
        xs.forEach((v, i) => { if (Math.hypot(F.sx(v) - p.x, F.sy(ys[i]) - p.y) < 11) hit = i; }); return hit; };
      F.svg.addEventListener("pointerdown", e => {
        const p = F.toSvg(e), x = F.ix(p.x), y = F.iy(p.y);
        if (x < XMIN || x > XMAX || y < YMIN || y > YMAX) return;
        let hit = hitTest(p);
        if (hit < 0) { const xs = model.get("xs"); model.set("ys", [...model.get("ys"), y]); model.set("xs", [...xs, x]); hit = xs.length; }
        drag = hit; F.svg.setPointerCapture(e.pointerId);
      });
      F.svg.addEventListener("pointermove", e => {
        if (drag < 0) return; const p = F.toSvg(e);
        const xs = [...model.get("xs")], ys = [...model.get("ys")];
        xs[drag] = Math.max(XMIN, Math.min(XMAX, F.ix(p.x))); ys[drag] = Math.max(YMIN, Math.min(YMAX, F.iy(p.y)));
        model.set("ys", ys); model.set("xs", xs);
      });
      const stop = () => { if (drag >= 0) { drag = -1; model.save_changes(); } };
      F.svg.addEventListener("pointerup", stop); F.svg.addEventListener("pointerleave", stop);
      F.svg.addEventListener("dblclick", e => { const hit = hitTest(F.toSvg(e)); if (hit < 0) return;
        const xs = [...model.get("xs")], ys = [...model.get("ys")]; xs.splice(hit, 1); ys.splice(hit, 1);
        model.set("ys", ys); model.set("xs", xs); model.save_changes(); });
      for (const k of ["xs", "ys", "ell", "n_samples", "show_truth"]) model.on("change:" + k, draw);
      draw();
    }
    export default { render };
    """
        )
        xs = traitlets.List(traitlets.Float()).tag(sync=True)
        ys = traitlets.List(traitlets.Float()).tag(sync=True)
        ell = traitlets.Float(1.0).tag(sync=True)
        n_samples = traitlets.Int(3).tag(sync=True)
        show_truth = traitlets.Bool(False).tag(sync=True)
        truth = traitlets.List(traitlets.Float()).tag(sync=True)

    class BOGame(anywidget.AnyWidget):
        _esm = (
            GP_JS
            + r"""
    function render({ model, el }) {
      const W = 680, H = 300, XMIN = 0, XMAX = 10, YMIN = -3, YMAX = 3;
      const { bar, btn } = makeBar(el);
      const status = document.createElement("span"); status.style.fontWeight = "600";
      btn("Reveal the true curve", () => { model.set("revealed", true); model.save_changes(); });
      btn("Start over", () => { model.set("evals", [5.0]); model.set("revealed", false); model.save_changes(); });
      bar.appendChild(status);
      const F = makeFrame(el, W, H, { l: 36, r: 12, t: 12, b: 26 }, XMIN, XMAX, YMIN, YMAX);
      const GX = Array.from({ length: 121 }, (_, i) => i / 12);
      const hid = () => model.get("hidden"), HG = () => hid().map((_, i, a) => i * 10 / (a.length - 1));
      const f = x => interp(x, HG(), hid());
      function draw() {
        const ev = model.get("evals"), left = model.get("budget") - ev.length, done = left <= 0 || model.get("revealed");
        const g = F.axes();
        const ys = ev.map(f), { mu, sd } = gpPost(ev, ys, GX, model.get("ell"), 1.0, 1e-3, false);
        const up = mu.map((m, i) => m + 2 * sd[i]), lo = mu.map((m, i) => m - 2 * sd[i]);
        F.mk("path", { d: F.line(GX, up) + F.line([...GX].reverse(), [...lo].reverse()).replace("M", "L") + "Z", fill: "#ff7f0e", opacity: 0.28 }, g);
        if (done) F.mk("path", { d: F.line(HG(), hid()), fill: "none", stroke: "#1f77b4", "stroke-width": 2.5 }, g);
        F.mk("path", { d: F.line(GX, mu), fill: "none", stroke: "#d62728", "stroke-width": 3 }, g);
        const best = ys.indexOf(Math.min(...ys));
        ev.forEach((x, i) => { F.cross(g, x, ys[i], i === best ? "#6c5b7b" : "currentColor", i === best ? 9 : 7);
          const t = F.mk("text", { x: F.sx(x), y: F.sy(ys[i]) - 12, "text-anchor": "middle", "font-size": 11, fill: "currentColor" }, g); t.textContent = i; });
        status.textContent = done ? `Done. Best value found: ${Math.min(...ys).toFixed(3)}` : `Click anywhere above an x to evaluate f(x). Evaluations left: ${left}`;
        F.svg.style.cursor = done ? "default" : "crosshair";
      }
      F.svg.addEventListener("click", e => {
        const ev = model.get("evals"); if (ev.length >= model.get("budget") || model.get("revealed")) return;
        const x = F.ix(F.toSvg(e).x); if (x < XMIN || x > XMAX) return;
        model.set("evals", [...ev, Math.round(x * 100) / 100]); model.save_changes();
      });
      for (const k of ["evals", "revealed", "hidden", "budget"]) model.on("change:" + k, draw);
      draw();
    }
    export default { render };
    """
        )
        hidden = traitlets.List(traitlets.Float()).tag(sync=True)
        evals = traitlets.List(traitlets.Float([5.0])).tag(sync=True)
        budget = traitlets.Int(8).tag(sync=True)
        revealed = traitlets.Bool(False).tag(sync=True)
        ell = traitlets.Float(0.8).tag(sync=True)

    return BOGame, SausageCanvas


@app.cell
def s1_canvas(OBJECTIVES, SausageCanvas, mo, np):
    canvas = mo.ui.anywidget(
        SausageCanvas(
            xs=[1.0, 3.8, 6.0],
            ys=[
                float(OBJECTIVES["Two basins (video-style)"](_x))
                for _x in (1.0, 3.8, 6.0)
            ],
            truth=[
                float(_v)
                for _v in OBJECTIVES["Two basins (video-style)"](
                    np.linspace(0, 10, 121)
                )
            ],
        )
    )
    canvas
    return (canvas,)


@app.cell
def s1_readout(COL, GRID, alt, canvas, gp_posterior, mo, np, pd):
    _xs, _ys = np.array(canvas.value["xs"]), np.array(canvas.value["ys"])
    _n = min(len(_xs), len(_ys))
    _mu, _sd = gp_posterior(_xs[:_n], _ys[:_n], GRID, canvas.value["ell"])
    _sd_obs = (
        gp_posterior(_xs[:_n], _ys[:_n], _xs[:_n], canvas.value["ell"])[1]
        if _n
        else np.array([np.nan])
    )
    _width = pd.DataFrame({"x": GRID, "width": 4 * _sd})
    _chart = (
        alt.Chart(_width)
        .mark_area(color=COL["band"], opacity=0.5)
        .encode(x="x:Q", y=alt.Y("width:Q", title="sausage width 4σ"))
        + alt.Chart(pd.DataFrame({"x": _xs[:_n]}))
        .mark_rule(color=COL["obs"])
        .encode(x="x:Q")
    ).properties(
        width="container",
        height=110,
        title="How fat is the sausage? (computed in Python; vertical lines = crosses)",
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_n}", label="observations"),
                    mo.stat(f"{np.nanmax(_sd_obs):.3f}", label="largest σ at a cross"),
                    mo.stat(f"{_sd.max():.2f}", label="largest σ anywhere"),
                    mo.stat(
                        f"x = {GRID[_sd.argmax()]:.2f}", label="most uncertain place"
                    ),
                ]
            ),
            _chart,
        ]
    )
    return


@app.cell(hide_code=True)
def s1_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Drag one cross far up or down. The red line follows it, but the sausage *at* the cross stays thin. The model trusts its data.
    2. Move the ℓ slider from 0.3 to 3. With a short ℓ the sausage bulges between the crosses (functions can wiggle).
       With a long ℓ it stays thin (only smooth functions are plausible).
    3. Tick **show true function**. Is the blue curve inside the orange envelope? Where is it most likely to escape?
    4. Click *Clear*. With no data the sausage is the prior: the same width everywhere.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s2_intro(mo):
    mo.md(r"""
    ## 2 · Your turn: exploitation vs exploration

    > *"The Bayesian optimization problem is: we're interested in finding the lowest possible point on this function.
    > Where should I evaluate next?"*

    Each evaluation is **expensive** (a quantum-device experiment, a battery test, a batch of cookies). You get **8
    evaluations** (one is free at x = 5) to find the **minimum** of a hidden function. Each time, you must choose:

    * **Exploit**: *"double down on the low function values we've already located"* and dig a little to the left or right.
    * **Explore**: *"voyage into the unknown"* where the sausage is fat. A low value is not likely there, *but there is some chance*.

    After the game, the same budget goes to a Bayesian optimizer, for comparison.
    """)
    return


@app.cell
def s2_seed(mo):
    new_game = mo.ui.button(
        value=0, on_click=lambda v: v + 1, label="🎲 New mystery function"
    )
    new_game
    return (new_game,)


@app.cell
def s2_game(BOGame, mo, new_game, np):
    def mystery(seed):
        """A random bumpy function on [0, 10] sampled on 201 points."""
        _rng = np.random.default_rng(seed + 11)
        _x = np.linspace(0, 10, 201)
        _f = 0.5 * np.sin(_rng.uniform(0.5, 1.5) * _x + _rng.uniform(0, 6))
        for _ in range(3):
            _f -= _rng.uniform(0.6, 2.0) * np.exp(
                -0.5 * ((_x - _rng.uniform(0.3, 9.7)) / _rng.uniform(0.25, 1.0)) ** 2
            )
        return _x, _f + 0.3

    game_x, game_f = mystery(new_game.value)
    game = mo.ui.anywidget(
        BOGame(hidden=[float(_v) for _v in game_f], evals=[5.0], budget=8)
    )
    game
    return game, game_f, game_x


@app.cell
def s2_result(COL, alt, game, game_f, game_x, mo, np, pd, run_bo):
    _ev = game.value["evals"]
    mo.stop(
        len(_ev) < game.value["budget"] and not game.value["revealed"],
        mo.md(
            "_Use all your evaluations (or reveal the curve) to see how the Bayesian optimizer does with the same budget._"
        ),
    )
    _f = lambda x: np.interp(x, game_x, game_f)
    _bo = run_bo(_f, [5.0], game.value["budget"] - 1, acq="EI", param=0.01, ell=0.8)[-1]
    _you, _them, _true = (
        float(_f(np.array(_ev)).min()),
        float(_bo["y"].min()),
        float(game_f.min()),
    )
    _pts = pd.concat(
        [
            pd.DataFrame(
                {
                    "x": _ev,
                    "y": _f(np.array(_ev)),
                    "who": "you",
                    "order": range(len(_ev)),
                }
            ),
            pd.DataFrame(
                {
                    "x": _bo["X"],
                    "y": _bo["y"],
                    "who": "Bayesian optimization (EI)",
                    "order": range(len(_bo["X"])),
                }
            ),
        ]
    )
    _curve = (
        alt.Chart(pd.DataFrame({"x": game_x, "y": game_f}))
        .mark_line(color=COL["truth"])
        .encode(x="x:Q", y="y:Q")
    )
    _dots = (
        alt.Chart(_pts)
        .mark_text(fontWeight="bold", fontSize=13)
        .encode(
            x="x:Q",
            y="y:Q",
            text="order:N",
            color=alt.Color(
                "who:N",
                scale=alt.Scale(
                    domain=["you", "Bayesian optimization (EI)"],
                    range=[COL["user"], COL["acq"]],
                ),
            ),
        )
    )
    _verdict = (
        "🏆 You beat (or tied) the optimizer!"
        if _you <= _them + 1e-9
        else "🤖 The optimizer found a lower value this time."
    )
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_you:.3f}", label="your best"),
                    mo.stat(f"{_them:.3f}", label="BO best (same budget)"),
                    mo.stat(f"{_true:.3f}", label="true minimum"),
                ]
            ),
            mo.md(
                f"**{_verdict}** The numbers show the order of the evaluations. Look at how the optimizer alternates between digging and gambling."
            ),
            (_curve + _dots).properties(width="container", height=260),
        ]
    )
    return


@app.cell(hide_code=True)
def s3_intro(mo):
    mo.md(r"""
    ## 3 · Acquisition functions: turning the sausage into a decision

    > *"We define exactly what our goal is … and that goal defines what's known as an **acquisition function**,
    > saying how good or bad any other observation is."*

    The green curve scores every candidate x with the posterior mean μ(x) and uncertainty σ(x). Its **maximum** is the next
    evaluation. Three classic choices (for minimization, best value so far $y^\*$):

    | name | formula | exploration knob |
    |---|---|---|
    | **Expected Improvement (EI)** | $\mathbb{E}[\max(y^\* - \xi - f(x), 0)] = (y^\*-\xi-\mu)\,\Phi(z) + \sigma\,\varphi(z)$, $z=\frac{y^\*-\xi-\mu}{\sigma}$ | ξ |
    | **Probability of Improvement (PI)** | $\Phi\big(\frac{y^\*-\xi-\mu}{\sigma}\big)$ | ξ |
    | **Lower Confidence Bound (LCB)** | maximize $-(\mu - \kappa\sigma)$ ("optimism in the face of uncertainty") | κ |

    The video sketches this curve: *high just left and right of the best cross, zero at the crosses, then growing again
    out where the uncertainty is large.*

    **Predict first:** these are the video's three crosses. Where would *you* evaluate next? Lock in a guess, then reveal.
    """)
    return


@app.cell
def s3_controls(mo):
    s3_guess = mo.ui.slider(
        0, 10, step=0.1, value=5.0, label="your guess for the next x", show_value=True
    )
    s3_reveal = mo.ui.switch(label="reveal the acquisition function")
    s3_acq = mo.ui.dropdown(["EI", "PI", "LCB"], value="EI", label="acquisition")
    s3_xi = mo.ui.slider(
        0, 1, step=0.01, value=0.01, label="ξ (EI / PI)", show_value=True
    )
    s3_kappa = mo.ui.slider(0, 5, step=0.1, value=2.0, label="κ (LCB)", show_value=True)
    mo.vstack(
        [
            mo.hstack([s3_guess, s3_reveal], justify="start"),
            mo.hstack([s3_acq, s3_xi, s3_kappa], justify="start"),
        ]
    )
    return s3_acq, s3_guess, s3_kappa, s3_reveal, s3_xi


@app.cell
def s3_plot(
    COL,
    GRID,
    OBJECTIVES,
    VIDEO_X0,
    acq_chart,
    acquisition,
    alt,
    gp_posterior,
    mo,
    np,
    pd,
    s3_acq,
    s3_guess,
    s3_kappa,
    s3_reveal,
    s3_xi,
    sausage_chart,
):
    _f = OBJECTIVES["Two basins (video-style)"]
    _y = _f(np.array(VIDEO_X0))
    _mu, _sd = gp_posterior(VIDEO_X0, _y, GRID, ell=1.0)
    _top = sausage_chart(
        GRID, _mu, _sd, VIDEO_X0, _y, title="the video's three crosses"
    )
    _guess = (
        alt.Chart(pd.DataFrame({"x": [s3_guess.value]}))
        .mark_rule(color=COL["user"], strokeWidth=3)
        .encode(x="x:Q")
    )
    mo.stop(
        not s3_reveal.value,
        mo.vstack(
            [
                _top + _guess,
                mo.md("_Purple line = your guess. Flip the switch to reveal._"),
            ]
        ),
    )

    _param = s3_kappa.value if s3_acq.value == "LCB" else s3_xi.value
    _a = acquisition(s3_acq.value, _mu, _sd, _y.min(), _param)
    _xn = float(GRID[_a.argmax()])
    _picks = {
        _n: float(
            GRID[
                acquisition(
                    _n,
                    _mu,
                    _sd,
                    _y.min(),
                    s3_kappa.value if _n == "LCB" else s3_xi.value,
                ).argmax()
            ]
        )
        for _n in ["EI", "PI", "LCB"]
    }
    _err = abs(s3_guess.value - _xn)
    mo.vstack(
        [
            alt.vconcat(
                _top + _guess,
                acq_chart(
                    GRID,
                    _a,
                    _xn,
                    title=f"{s3_acq.value}: next evaluation at x = {_xn:.2f}",
                ),
            ),
            mo.md(
                f"Your guess **{s3_guess.value:.1f}** is **{_err:.2f}** from the {s3_acq.value} choice {'🎯' if _err < 0.3 else ''}. "
                + " · ".join(f"{_k} picks **{_v:.2f}**" for _k, _v in _picks.items())
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def s3_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. With EI, see where the green curve is zero: *at the crosses*. Evaluating there again teaches nothing.
    2. Set **PI** with ξ = 0. It wants to step *right next to* the best cross: a tiny but nearly certain improvement (greedy).
       Raise ξ to 0.5 and see it move away.
    3. Set **LCB** and move κ from 0 to 5. κ = 0 is pure exploitation (go where μ is lowest).
       A large κ is pure exploration (go where σ is largest, out in the tails).
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s4_intro(mo):
    mo.md(r"""
    ## 4 · The loop: evaluate, update the sausage, repeat

    > *"I take another evaluation off to the right … update our model, update the model's uncertainty … and then update
    > the acquisition function describing where we should go next."*

    Step through a run on the video-style function (true curve in blue, normally hidden). The grey dashed line is the
    previous best guess (ghost), so you can see what each observation changed. The label says if a step **exploits**
    (within one length-scale of the best cross so far) or **explores**.
    """)
    return


@app.cell
def s4_controls(mo):
    s4_acq = mo.ui.dropdown(["EI", "PI", "LCB"], value="EI", label="acquisition")
    s4_step = mo.ui.slider(0, 12, step=1, value=0, label="iteration", show_value=True)
    mo.hstack([s4_acq, s4_step], justify="start")
    return s4_acq, s4_step


@app.cell
def s4_run(GRID, OBJECTIVES, VIDEO_X0, np, random_search_gap, run_bo, s4_acq):
    s4_f = OBJECTIVES["Two basins (video-style)"]
    s4_fmin = float(s4_f(GRID).min())
    s4_states = run_bo(
        s4_f,
        VIDEO_X0,
        12,
        acq=s4_acq.value,
        param={"EI": 0.01, "PI": 0.05, "LCB": 2.0}[s4_acq.value],
        ell=1.0,
    )
    _final_y = s4_states[-1]["y"]
    s4_bo_gap = np.minimum.accumulate(_final_y)[len(VIDEO_X0) - 1 :] - s4_fmin
    s4_rand_gap = random_search_gap(s4_f, len(_final_y), s4_fmin)[len(VIDEO_X0) - 1 :]
    return s4_bo_gap, s4_f, s4_rand_gap, s4_states


@app.cell
def s4_plot(
    COL,
    GRID,
    acq_chart,
    alt,
    mo,
    np,
    pd,
    s4_bo_gap,
    s4_f,
    s4_rand_gap,
    s4_states,
    s4_step,
    sausage_chart,
):
    _t = s4_step.value
    _s = s4_states[_t]
    _ghost = s4_states[_t - 1]["mu"] if _t > 0 else None
    _best_x = _s["X"][_s["y"].argmin()]
    _kind = (
        "🔍 exploit (dig near the best)"
        if abs(_s["x_next"] - _best_x) < 1.0
        else "🧭 explore (gamble on the unknown)"
    )
    _top = sausage_chart(
        GRID,
        _s["mu"],
        _s["sd"],
        _s["X"],
        _s["y"],
        truth=s4_f(GRID),
        ghost=_ghost,
        title=f"iteration {_t}: {len(_s['X'])} observations",
    )
    _gap = pd.concat(
        [
            pd.DataFrame(
                {
                    "k": np.arange(len(s4_bo_gap)),
                    "gap": s4_bo_gap,
                    "method": "Bayesian optimization",
                }
            ),
            pd.DataFrame(
                {
                    "k": np.arange(len(s4_rand_gap)),
                    "gap": s4_rand_gap,
                    "method": "random search (average)",
                }
            ),
        ]
    )
    _gchart = (
        alt.Chart(_gap)
        .mark_line(point=True)
        .encode(
            x=alt.X("k:Q", title="iteration"),
            y=alt.Y("gap:Q", title="best found − true min"),
            color=alt.Color(
                "method:N", scale=alt.Scale(range=[COL["acq"], COL["ghost"]])
            ),
        )
        + alt.Chart(pd.DataFrame({"k": [_t]}))
        .mark_rule(color=COL["user"])
        .encode(x="k:Q")
    ).properties(width=640, height=140, title="regret: how far from the true minimum?")
    mo.vstack(
        [
            mo.md(
                f"**Next evaluation: x = {_s['x_next']:.2f}**, {_kind}. Best so far: {_s['y'].min():.3f}"
            ),
            alt.vconcat(
                _top, acq_chart(GRID, _s["acq"], _s["x_next"]), _gchart
            ).resolve_scale(color="independent"),
        ]
    )
    return


@app.cell(hide_code=True)
def s4_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Step through with EI and read the label at each step. Count how often it explores vs exploits.
       Late in the run, the green curve moves *"out in these tails where there's still a lot of uncertainty"*.
    2. Find the step where it discovers the deeper basin near x ≈ 8.6. The regret curve drops at that step.
    3. Compare EI, PI and LCB. PI digs in the first basin near x ≈ 3 for several steps before it finds the deeper one.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def s5_intro(mo):
    mo.md(r"""
    ## 5 · Real world: tune a machine-learning model with very few experiments

    > *"Where these samples are very expensive … it makes sense to bring the computational machinery of Bayesian
    > optimization to bear to make sure you're getting as much juice out of each experiment as you can."*

    BO is the engine of **AutoML**: it chooses hyperparameters that people once chose by hand. Here the "experiment" is a
    5-fold cross-validation of an RBF support vector machine on the **breast cancer** dataset (569 patients). The knob is
    $\log_{10}\gamma$. If γ is too small, the model underfits. If γ is too large, the model memorizes the data.
    All three methods get the same budget:
    **grid search** (evenly spaced), **random search**, and **Bayesian optimization** (EI, starting at $\log_{10}\gamma=-2$).
    """)
    return


@app.cell
def s5_data(
    SVC,
    StandardScaler,
    cross_val_score,
    functools,
    load_breast_cancer,
    make_pipeline,
    np,
):
    _Xd, _yd = load_breast_cancer(return_X_y=True)

    @functools.lru_cache(maxsize=None)
    def _cv_error(lg):
        _model = make_pipeline(StandardScaler(), SVC(C=1.0, gamma=10.0**lg))
        return 1 - cross_val_score(_model, _Xd, _yd, cv=5).mean()

    def svm_error(lg):
        """Cross-validated error rate for log10(gamma) = lg (cached: each call is an 'experiment')."""
        return float(_cv_error(round(float(lg), 3)))

    TUNE_GRID = np.round(np.linspace(-5, 1, 241), 3)
    tune_truth = np.array([svm_error(_x) for _x in TUNE_GRID[::4]])
    return TUNE_GRID, svm_error, tune_truth


@app.cell
def s5_controls(mo):
    s5_budget = mo.ui.slider(
        3, 15, step=1, value=6, label="experiments per method", show_value=True
    )
    s5_reroll = mo.ui.button(
        value=0, on_click=lambda v: v + 1, label="🎲 re-roll random search"
    )
    mo.hstack([s5_budget, s5_reroll], justify="start")
    return s5_budget, s5_reroll


@app.cell
def s5_compare(
    COL, TUNE_GRID, alt, mo, np, pd, run_bo, s5_budget, s5_reroll, svm_error, tune_truth
):
    _n = s5_budget.value
    _grid_x = np.linspace(-5, 1, _n)
    _rand_x = np.random.default_rng(s5_reroll.value).uniform(-5, 1, _n)
    _bo = run_bo(
        svm_error,
        [-2.0],
        _n - 1,
        acq="EI",
        param=0.001,
        ell=1.0,
        sf=0.15,
        noise=0.01,
        grid=TUNE_GRID,
    )[-1]
    _rows = [
        ("grid search", _grid_x, [svm_error(_x) for _x in _grid_x]),
        ("random search", _rand_x, [svm_error(_x) for _x in _rand_x]),
        ("Bayesian optimization", _bo["X"], _bo["y"]),
    ]
    _pts = pd.concat(
        [
            pd.DataFrame(
                {"x": _x, "err": _e, "method": _m, "order": range(1, len(_x) + 1)}
            )
            for _m, _x, _e in _rows
        ]
    )
    _curve = (
        alt.Chart(pd.DataFrame({"x": TUNE_GRID[::4], "err": tune_truth}))
        .mark_line(color=COL["truth"])
        .encode(
            x=alt.X("x:Q", title="log10 γ"),
            y=alt.Y("err:Q", title="CV error rate", scale=alt.Scale(type="log")),
        )
    )
    _charts = [
        (
            _curve
            + alt.Chart(_pts[_pts.method == _m])
            .mark_text(fontWeight="bold", fontSize=13, color=_c)
            .encode(x="x:Q", y="err:Q", text="order:N")
        ).properties(width=640, height=130, title=_m)
        for _m, _c in [
            ("grid search", COL["ghost"]),
            ("random search", COL["user"]),
            ("Bayesian optimization", COL["acq"]),
        ]
    ]
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(
                        f"{100 * (1 - min(_e)):.2f} %", label=f"best accuracy · {_m}"
                    )
                    for _m, _x, _e in _rows
                ]
                + [
                    mo.stat(
                        f"{100 * (1 - tune_truth.min()):.2f} %",
                        label="best on a 61-point sweep",
                    )
                ]
            ),
            alt.vconcat(*_charts),
            mo.md(
                "_Numbers = order of experiments. Blue = the full sweep, normally far too expensive to run._"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def s5_try(mo):
    mo.callout(
        mo.md(r"""
    **Try this**
    1. Set the budget to 4. Grid search can only test 4 fixed values. Where does BO spend its 4?
    2. Re-roll random search a few times. Sometimes it gets lucky, but BO is *consistently* good.
    3. With a large budget, all three methods find a good γ. BO pays off when experiments are **scarce**.
       Examples from the video: tuning a quantum device, placing sensors, controlling batteries, a cookie recipe.
    """),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def sandbox_intro(mo):
    mo.md(r"""
    ## 🧪 Sandbox: try to break it

    All the controls together. Try the **needle in a haystack** with a long length-scale: the model is *confident* that
    the function is smooth, so it never looks for the needle. A Bayesian model is only as honest as its prior.
    """)
    return


@app.cell
def sandbox_controls(OBJECTIVES, mo):
    sb = mo.ui.dictionary(
        {
            "objective": mo.ui.dropdown(
                list(OBJECTIVES), value="Needle in a haystack", label="objective"
            ),
            "acq": mo.ui.dropdown(["EI", "PI", "LCB"], value="EI", label="acquisition"),
            "param": mo.ui.slider(
                0, 4, step=0.01, value=0.01, label="ξ or κ", show_value=True
            ),
            "ell": mo.ui.slider(
                0.1, 3, step=0.05, value=1.5, label="length-scale ℓ", show_value=True
            ),
            "budget": mo.ui.slider(
                1, 25, step=1, value=12, label="iterations", show_value=True
            ),
            "n0": mo.ui.slider(
                1, 5, step=1, value=2, label="random start points", show_value=True
            ),
        }
    )
    mo.vstack(
        [
            mo.hstack([sb["objective"], sb["acq"], sb["param"]], justify="start"),
            mo.hstack([sb["ell"], sb["budget"], sb["n0"]], justify="start"),
        ]
    )
    return (sb,)


@app.cell
def sandbox_plot(
    GRID,
    OBJECTIVES,
    acq_chart,
    alt,
    mo,
    np,
    random_search_gap,
    run_bo,
    sausage_chart,
    sb,
):
    _v = sb.value
    _f = OBJECTIVES[_v["objective"]]
    _fmin = float(_f(GRID).min())
    _x0 = np.random.default_rng(1).uniform(0, 10, _v["n0"])
    _s = run_bo(_f, _x0, _v["budget"], acq=_v["acq"], param=_v["param"], ell=_v["ell"])[
        -1
    ]
    _gap = float(_s["y"].min() - _fmin)
    _rgap = float(random_search_gap(_f, len(_s["y"]), _fmin)[-1])
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.stat(f"{_gap:.3f}", label="BO: best − true min"),
                    mo.stat(f"{_rgap:.3f}", label="random search (avg), same budget"),
                    mo.stat(f"{GRID[_f(GRID).argmin()]:.2f}", label="true argmin x"),
                ]
            ),
            alt.vconcat(
                sausage_chart(
                    GRID,
                    _s["mu"],
                    _s["sd"],
                    _s["X"],
                    _s["y"],
                    truth=_f(GRID),
                    title=f"after {len(_s['X'])} evaluations",
                ),
                acq_chart(GRID, _s["acq"], _s["x_next"]),
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def quiz_intro(mo):
    mo.md(r"""
    ## 📝 Quiz
    """)
    return


@app.cell
def quiz(mo):
    QUIZ = [
        (
            "In a sausage plot, where is the envelope thinnest?",
            [
                "far from all data",
                "at the observations",
                "at the minimum of the red line",
                "it is the same width everywhere",
            ],
            "at the observations",
        ),
        (
            "The acquisition function is large in a region far from all data, where the mean is mediocre. This rewards …",
            ["exploitation", "exploration", "overfitting", "nothing; it is a bug"],
            "exploration",
        ),
        (
            "LCB with κ = 0 behaves like …",
            [
                "pure exploration",
                "random search",
                "pure exploitation (go where μ is lowest)",
                "grid search",
            ],
            "pure exploitation (go where μ is lowest)",
        ),
        (
            "Bayesian optimization is most worth it when …",
            [
                "each evaluation is cheap and fast",
                "each evaluation is expensive",
                "the function has a closed-form gradient",
                "there are millions of parameters",
            ],
            "each evaluation is expensive",
        ),
        (
            "BO with a long length-scale never finds the needle in a haystack because …",
            [
                "EI is broken",
                "the model is confident that narrow dips cannot exist",
                "it ran out of memory",
                "the needle is outside the domain",
            ],
            "the model is confident that narrow dips cannot exist",
        ),
    ]
    quiz_answers = mo.ui.dictionary(
        {
            str(_i): mo.ui.dropdown(_opts, label=f"**Q{_i + 1}.** {_q}")
            for _i, (_q, _opts, _a) in enumerate(QUIZ)
        }
    )
    quiz_reveal = mo.ui.switch(label="check my answers")
    mo.vstack([*[quiz_answers[str(_i)] for _i in range(len(QUIZ))], quiz_reveal])
    return QUIZ, quiz_answers, quiz_reveal


@app.cell
def quiz_check(QUIZ, mo, quiz_answers, quiz_reveal):
    mo.stop(not quiz_reveal.value)
    _lines, _score = [], 0
    for _i, (_q, _opts, _a) in enumerate(QUIZ):
        _ok = quiz_answers.value[str(_i)] == _a
        _score += _ok
        _lines.append(f"- Q{_i + 1}: {'✅' if _ok else '❌ answer: *' + _a + '*'}")
    mo.md(f"### Score: {_score} / {len(QUIZ)}\n" + "\n".join(_lines))
    return


@app.cell(hide_code=True)
def recap(mo):
    mo.md(r"""
    ## Recap

    | idea | in one line | where you touched it |
    |---|---|---|
    | Sausage plot | best guess μ(x) **plus** an envelope μ ± 2σ: thin near data, fat away from it | §1 canvas |
    | Plausible functions | many functions agree with the data; the envelope is where they live | §1 sample functions |
    | Exploitation vs exploration | dig near the best result vs gamble where the uncertainty is large | §2 game |
    | Acquisition function | turns (μ, σ) into "how valuable is an evaluation at x"; next x = its argmax | §3 |
    | EI / PI / LCB | different ways to balance the two goals, each with a knob (ξ, κ) | §3, §4 |
    | The loop | evaluate → update the model → update the acquisition → repeat | §4 stepper |
    | When to use it | expensive, few-shot experiments: AutoML, quantum devices, sensors, batteries, cookies | §5 SVM tuning |
    | Limits | a wrong prior (e.g. too long ℓ) gives confident but wrong decisions | 🧪 sandbox |
    """)
    return


if __name__ == "__main__":
    app.run()
