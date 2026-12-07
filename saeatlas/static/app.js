// Feature Atlas front end: list, search, detail view and steering form.
const $ = (s, el = document) => el.querySelector(s);
const state = { offset: 0, limit: 60, total: 0, active: null };

const root = document.documentElement;
const saved = localStorage.getItem("theme");
if (saved) root.dataset.theme = saved;
$("#theme").onclick = () => {
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("theme", root.dataset.theme);
};

const pct = (x) => (x * 100).toFixed(x < 0.001 ? 3 : 2) + "%";
const show = (t) => JSON.stringify(t).slice(1, -1);

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  return r.json();
}

async function loadMeta() {
  const m = await getJSON("/api/meta");
  const kind = m.kind ? `${m.kind}${m.kind === "relu" ? "" : " k=" + m.k}` : "";
  $("#meta").textContent =
    `${m.model} layer ${m.layer} residual · ${kind} · ${m.alive.toLocaleString()} / ` +
    `${m.n_features.toLocaleString()} live features · ${m.n_tokens.toLocaleString()} held-out tokens`;
}

async function loadList(reset = true) {
  if (reset) { state.offset = 0; $("#features").innerHTML = ""; }
  const p = new URLSearchParams({ sort: $("#sort").value, q: $("#q").value, offset: state.offset, limit: state.limit });
  const r = await getJSON("/api/features?" + p);
  state.total = r.total;
  state.offset += r.items.length;
  const maxD = Math.max(...r.items.map((f) => f.density), 1e-9);
  for (const f of r.items) {
    const li = document.createElement("li");
    li.dataset.id = f.id;
    li.innerHTML =
      `<span class="fid">#${f.id}</span> <span class="ftok"></span> ` +
      `<span class="sub">${pct(f.density)}</span><div class="bar-mini"><span></span></div>`;
    $(".ftok", li).textContent = show(f.top_token);
    $(".bar-mini span", li).style.width = Math.max(2, (100 * f.density) / maxD) + "%";
    li.onclick = () => openFeature(f.id);
    $("#features").appendChild(li);
  }
  $("#count").textContent = `${state.total.toLocaleString()} features`;
  $("#more").hidden = state.offset >= state.total;
  if (reset && r.items.length && state.active === null) openFeature(r.items[0].id);
}

function chip(t) { const s = document.createElement("span"); s.textContent = show(t); return s; }

async function openFeature(id) {
  state.active = id;
  document.querySelectorAll("#features li").forEach((li) => li.classList.toggle("active", +li.dataset.id === id));
  const f = await getJSON(`/api/features/${id}`);
  const node = $("#detail-tpl").content.cloneNode(true);
  const k = (n) => node.querySelector(`[data-k="${n}"]`);
  k("id").textContent = "#" + f.id;
  k("density").textContent = pct(f.density);
  k("max_act").textContent = f.max_act.toFixed(2);
  k("conc").textContent = (f.token_concentration * 100).toFixed(0) + "%";
  f.logits_up.forEach((t) => k("up").appendChild(chip(t)));
  f.logits_down.forEach((t) => k("down").appendChild(chip(t)));
  for (const ex of f.examples) {
    const li = document.createElement("li");
    const a = document.createElement("span");
    a.className = "act";
    a.textContent = ex.max_act.toFixed(2);
    const text = document.createElement("span");
    ex.tokens.forEach((t, i) => {
      const s = document.createElement("span");
      s.className = "tok" + (i === ex.focus ? " focus" : "");
      s.textContent = t.replace(/\n/g, "\u21b5");
      const w = Math.min(1, Math.max(0, ex.acts[i] / (f.max_act || 1)));
      if (w > 0) s.style.background = `rgba(var(--hl), ${0.12 + 0.7 * w})`;
      s.title = `activation ${ex.acts[i].toFixed(2)}`;
      text.appendChild(s);
    });
    li.append(a, text);
    k("examples").appendChild(li);
  }
  const form = k("steer");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const out = $(".steer-out", form);
    out.textContent = "generating…";
    try {
      const r = await getJSON("/api/steer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ feature: id, prompt: form.prompt.value, alpha: +form.alpha.value }),
      });
      out.innerHTML = "";
      for (const [cls, label, txt] of [["", "α = 0", r.baseline], ["steered", `α = ${r.alpha}`, r.steered]]) {
        const d = document.createElement("div");
        d.className = cls;
        d.textContent = `${label}: ${r.prompt}${txt}`;
        out.appendChild(d);
      }
    } catch (err) { out.textContent = "Steering unavailable: " + err.message; }
  };
  $("#detail").replaceChildren(node);
}

let timer;
$("#q").oninput = () => { clearTimeout(timer); timer = setTimeout(() => loadList(true), 200); };
$("#sort").onchange = () => loadList(true);
$("#more").onclick = () => loadList(false);
loadMeta();
loadList(true);
