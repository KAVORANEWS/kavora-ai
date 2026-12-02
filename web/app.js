// Kavora AI — studio web app (GitHub Pages). Supabase = auth + data, transformers.js = the model runs in your browser.
const { createClient } = await import(KAI.supabaseJs);
const sb = createClient(KAI.supabaseUrl, KAI.supabaseKey, { auth: { persistSession: true } });

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 1) => (n == null ? "—" : n >= 1e9 ? (n / 1e9).toFixed(d) + "B" : n >= 1e6 ? (n / 1e6).toFixed(d) + "M" : n >= 1e3 ? (n / 1e3).toFixed(d) + "k" : (+n).toFixed?.(n % 1 ? 3 : 0) ?? n);
const ago = (t) => { const s = (Date.now() - new Date(t)) / 1000; return s < 60 ? "just now" : s < 3600 ? Math.floor(s / 60) + " min ago" : s < 86400 ? Math.floor(s / 3600) + " h ago" : Math.floor(s / 86400) + " d ago"; };
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 2600); }

const S = { user: null, page: "chat", chats: [], chatId: null, msgs: [], models: [], model: null, gen: null, busy: false, mode: "chat", runs: [], run: null, channel: null };

// ---------------------------------------------------------------- auth
async function boot() {
  const { data } = await sb.auth.getSession();
  if (!data.session) return showLogin();
  S.user = data.session.user;
  $("#login").classList.add("hidden"); $("#app").classList.remove("hidden");
  $("#who").textContent = S.user.email;
  await loadModels(); await loadChats();
  go(location.hash.slice(1) || "chat");
}
function showLogin() { $("#app").classList.add("hidden"); $("#login").classList.remove("hidden"); }
$("#loginForm").onsubmit = async (e) => {
  e.preventDefault(); $("#loginErr").textContent = "";
  const { error } = await sb.auth.signInWithPassword({ email: $("#email").value.trim(), password: $("#pw").value });
  if (error) return ($("#loginErr").textContent = error.message);
  boot();
};
$("#logout").onclick = async () => { await sb.auth.signOut(); location.hash = ""; showLogin(); };
document.querySelectorAll(".side nav a").forEach((a) => (a.onclick = () => go(a.dataset.page)));
window.addEventListener("hashchange", () => S.user && go(location.hash.slice(1) || "chat", true));

function go(page, fromHash) {
  if (!["chat", "train", "models", "teach"].includes(page)) page = "chat";
  S.page = page; if (!fromHash) location.hash = page;
  document.querySelectorAll(".side nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  if (S.channel && page !== "train") { sb.removeChannel(S.channel); S.channel = null; }
  ({ chat: renderChat, train: renderTrain, models: renderModels, teach: renderTeach })[page]();
}

// ---------------------------------------------------------------- models (in-browser inference)
async function loadModels() {
  let files = [];
  try { files = (await (await fetch("models/index.json", { cache: "no-cache" })).json()).models || []; } catch {}
  const { data: rows } = await sb.from("kai_models").select("*").order("created_at", { ascending: false });
  const byName = Object.fromEntries((rows || []).map((r) => [r.name, r]));
  S.models = files.map((f) => ({ ...f, db: byName[f.name] || null }));
  const def = S.models.find((m) => m.db?.is_default) || S.models.find((m) => !m.smoke) || S.models[0];
  S.model = S.model || def?.name || null;
}

async function ensureModel(onProgress) {
  if (S.gen && S.gen.name === S.model) return S.gen;
  const T = await import(KAI.transformers);
  T.env.allowRemoteModels = false; T.env.allowLocalModels = true;
  T.env.localModelPath = new URL("models/", location.href).href;
  const files = {};
  const progress_callback = (p) => {
    if (p.status === "progress" && p.total) { files[p.file] = [p.loaded, p.total]; const v = Object.values(files); onProgress?.(v.reduce((a, b) => a + b[0], 0) / v.reduce((a, b) => a + b[1], 0)); }
  };
  const tok = await T.AutoTokenizer.from_pretrained(S.model, { progress_callback });
  const model = await T.AutoModelForCausalLM.from_pretrained(S.model, { dtype: "q8", device: "wasm", progress_callback });
  const endId = tok.model.tokens_to_ids?.get?.("<|end|>") ?? tok.convert_tokens_to_ids?.("<|end|>");
  S.gen = { name: S.model, T, tok, model, eos: [model.config.eos_token_id, endId].filter((x) => x != null) };
  return S.gen;
}

function buildPrompt(history, mode) {
  if (mode === "complete") return history[history.length - 1].content;
  let p = "";
  for (const m of history.slice(-8)) p += `<|${m.role}|>\n${m.content}<|end|>\n`;
  return p + "<|assistant|>\n";
}

async function generate(history, onText, opts = {}) {
  const g = await ensureModel(opts.onProgress);
  let prompt = buildPrompt(history, S.mode);
  let ids = g.tok.encode(prompt);
  if (ids.length > 420) prompt = g.tok.decode(ids.slice(-420)), (ids = ids.slice(-420));
  const inputs = g.tok(prompt);
  let text = "";
  const streamer = new g.T.TextStreamer(g.tok, { skip_prompt: true, skip_special_tokens: true, callback_function: (t) => { text += t; onText(text); } });
  await g.model.generate({ ...inputs, max_new_tokens: opts.max || 200, do_sample: true, temperature: opts.temp ?? 0.8, top_k: 50, top_p: 0.95,
    repetition_penalty: 1.15, eos_token_id: g.eos, streamer });
  return text.trim();
}

// ---------------------------------------------------------------- chat
async function loadChats() {
  const { data } = await sb.from("kai_chats").select("*").order("updated_at", { ascending: false }).limit(100);
  S.chats = data || []; renderChatList();
}
function renderChatList() {
  $("#chatList").innerHTML = `<div class="item" data-new="1">＋ New chat</div>` +
    S.chats.map((c) => `<div class="item ${c.id === S.chatId ? "active" : ""}" data-id="${c.id}">${esc(c.title)}</div>`).join("");
  $("#chatList").querySelectorAll(".item").forEach((el) => (el.onclick = async () => {
    S.chatId = el.dataset.new ? null : el.dataset.id; S.msgs = [];
    if (S.chatId) { const { data } = await sb.from("kai_messages").select("*").eq("chat_id", S.chatId).order("id"); S.msgs = data || []; }
    if (S.page !== "chat") go("chat"); else renderChat(); renderChatList();
  }));
}

function renderChat() {
  const m = S.models.find((x) => x.name === S.model);
  $("#main").innerHTML = `<div class="chat">
    <div class="chat-top">
      <select id="modelSel">${S.models.map((x) => `<option value="${esc(x.name)}" ${x.name === S.model ? "selected" : ""}>${esc(x.label || x.name)}</option>`).join("") || "<option>no model yet</option>"}</select>
      <select id="modeSel"><option value="chat" ${S.mode === "chat" ? "selected" : ""}>💬 Chat</option><option value="complete" ${S.mode === "complete" ? "selected" : ""}>✍️ Continue text</option></select>
      <span class="grow muted small" id="modelInfo">${m ? `${fmt(m.params)} params · ${m.size_mb ?? "?"} MB · runs on your device` : ""}</span>
    </div>
    <div class="msgs" id="msgs"></div>
    <div class="composer"><div class="box">
      <textarea id="inp" rows="1" placeholder="Kavora AI එකට මොනවා හරි ලියන්න… (Enter = send, Shift+Enter = new line)"></textarea>
      <button class="btn primary" id="send">Send</button>
    </div></div></div>`;
  $("#modelSel").onchange = (e) => { S.model = e.target.value; renderChat(); };
  $("#modeSel").onchange = (e) => { S.mode = e.target.value; };
  const inp = $("#inp");
  inp.oninput = () => { inp.style.height = "auto"; inp.style.height = Math.min(200, inp.scrollHeight) + "px"; };
  inp.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
  $("#send").onclick = send;
  drawMsgs();
}

function drawMsgs() {
  const box = $("#msgs"); if (!box) return;
  const m = S.models.find((x) => x.name === S.model);
  if (!S.msgs.length) {
    box.innerHTML = `<div class="empty"><h2>ආයුබෝවන් 👋 Kavora AI</h2>
      <p>මේ model එක <b>100% අපේම</b> — මුල ඉඳන් train කරපු සිංහල + English model එකක්. ඔයාගේ browser එක ඇතුළේම දුවනවා, server එකක් නෑ.</p>
      ${m?.smoke ? `<p class="small" style="color:var(--warn)">⚠️ දැනට තියෙන්නේ pipeline test model එක (CPU එකේ විනාඩි 4ක් train කළ 1.5M params). ඇත්ත model එක Kaggle GPU training එකෙන් පස්සේ එනවා.</p>` : ""}
      <div class="chips">${["ශ්‍රී ලංකාව ගැන කියන්න", "එක දවසක් ", "Once upon a time", "The history of"].map((c) => `<button>${esc(c)}</button>`).join("")}</div></div>`;
    box.querySelectorAll(".chips button").forEach((b) => (b.onclick = () => { $("#inp").value = b.textContent; send(); }));
    return;
  }
  box.innerHTML = S.msgs.map((x, i) => `<div class="msg ${x.role}">
    <div class="av">${x.role === "assistant" ? "K" : "🙂"}</div>
    <div class="body"><div class="txt" id="t${i}">${esc(x.content)}${x._pending ? "▍" : ""}</div>
      ${x.role === "assistant" && x.id ? `<div class="tools">
        <button data-r="1" data-i="${i}" class="${x.rating === 1 ? "on" : ""}" title="හොඳයි">👍</button>
        <button data-r="-1" data-i="${i}" class="${x.rating === -1 ? "on" : ""}" title="හොඳ නෑ">👎</button>
        <button data-fix="${i}" title="හරි උත්තරේ කියලා දෙන්න">✏️ ${x.ideal ? "corrected" : "correct it"}</button>
        <button data-copy="${i}" title="Copy">📋</button></div>` : ""}
      ${x._load != null ? `<div class="loadbar"><i style="width:${Math.round(x._load * 100)}%"></i></div><div class="small muted">model එක load වෙනවා… (පළමු වතාවට විතරයි)</div>` : ""}
    </div></div>`).join("");
  box.querySelectorAll("[data-r]").forEach((b) => (b.onclick = () => rate(+b.dataset.i, +b.dataset.r)));
  box.querySelectorAll("[data-fix]").forEach((b) => (b.onclick = () => fix(+b.dataset.fix)));
  box.querySelectorAll("[data-copy]").forEach((b) => (b.onclick = () => { navigator.clipboard.writeText(S.msgs[+b.dataset.copy].content); toast("Copied"); }));
  box.scrollTop = box.scrollHeight;
}

async function send() {
  const text = $("#inp").value.trim(); if (!text || S.busy) return;
  if (!S.model) return toast("තාම model එකක් නෑ");
  S.busy = true; $("#send").disabled = true; $("#inp").value = "";
  if (!S.chatId) {
    const { data, error } = await sb.from("kai_chats").insert({ title: text.slice(0, 60), model: S.model }).select().single();
    if (error) { S.busy = false; $("#send").disabled = false; return toast(error.message); }
    S.chatId = data.id; S.chats.unshift(data); renderChatList();
  }
  const { data: um } = await sb.from("kai_messages").insert({ chat_id: S.chatId, role: "user", content: text }).select().single();
  S.msgs.push(um || { role: "user", content: text });
  const bot = { role: "assistant", content: "", _pending: true, _load: S.gen?.name === S.model ? null : 0 };
  S.msgs.push(bot); drawMsgs();
  const idx = S.msgs.length - 1;
  try {
    const out = await generate(S.msgs.slice(0, -1).filter((m) => !m._pending), (t) => {
      bot._load = null; bot.content = t; const el = $("#t" + idx); if (el) { el.textContent = t + "▍"; $("#msgs").scrollTop = 1e9; }
    }, { onProgress: (p) => { bot._load = p; drawMsgs(); } });
    bot.content = out || "…"; bot._pending = false; bot._load = null;
    const { data: am } = await sb.from("kai_messages").insert({ chat_id: S.chatId, role: "assistant", content: bot.content, model: S.model }).select().single();
    if (am) Object.assign(bot, am);
    sb.from("kai_chats").update({ model: S.model }).eq("id", S.chatId).then(() => {});
  } catch (e) {
    console.error(e); bot.content = "⚠️ " + (e.message || e); bot._pending = false; bot._load = null;
  }
  S.busy = false; $("#send").disabled = false; drawMsgs();
}

async function rate(i, r) {
  const m = S.msgs[i]; const v = m.rating === r ? null : r;
  await sb.from("kai_messages").update({ rating: v }).eq("id", m.id); m.rating = v; drawMsgs();
  if (v === 1) toast("👍 save කළා — chat training එකට use වෙනවා");
}
async function fix(i) {
  const m = S.msgs[i]; const ideal = prompt("හරි / හොඳ උත්තරේ මෙතන ලියන්න (Kavora AI මේකෙන් ඉගෙන ගන්නවා):", m.ideal || m.content);
  if (ideal == null) return;
  await sb.from("kai_messages").update({ ideal: ideal.trim() || null }).eq("id", m.id); m.ideal = ideal.trim() || null; drawMsgs(); toast("✏️ save කළා");
}

// ---------------------------------------------------------------- training dashboard
async function renderTrain() {
  const { data: runs } = await sb.from("kai_runs").select("*").order("updated_at", { ascending: false });
  S.runs = runs || []; S.run = S.runs.find((r) => r.id === S.run?.id) || S.runs[0] || null;
  const r = S.run;
  $("#main").innerHTML = `<div class="page">
    <h1>📈 Training</h1><p class="sub muted">Kaggle GPU (2× T4) එකේ train වෙන හැටි live. Loss අඩු වෙන තරමට model එක හොඳයි.</p>
    ${r ? `<div class="row" style="margin-bottom:14px"><select id="runSel" style="width:auto">${S.runs.map((x) => `<option value="${x.id}" ${x.id === r.id ? "selected" : ""}>${esc(x.name)}</option>`).join("")}</select>
      <span class="pill ${r.status}">${r.status}</span><span class="muted small">updated ${ago(r.updated_at)}</span></div>
    <div class="grid g4">
      <div class="card stat"><div class="k">Step</div><div class="v">${fmt(r.step, 0)}${r.config?.steps ? `<span class="muted small"> / ${fmt(r.config.steps, 0)}</span>` : ""}</div></div>
      <div class="card stat"><div class="k">Tokens seen</div><div class="v">${fmt(r.tokens)}</div></div>
      <div class="card stat"><div class="k">Loss (train)</div><div class="v">${r.last_loss?.toFixed(3) ?? "—"}</div></div>
      <div class="card stat"><div class="k">Best val · සිං / EN</div><div class="v">${r.best_val_si?.toFixed(2) ?? "—"} <span class="muted">/</span> ${r.best_val_en?.toFixed(2) ?? "—"}</div></div>
    </div>
    <div class="card" style="margin-top:14px"><div class="row" style="justify-content:space-between"><b>Loss curve</b>
      <div class="legend"><span><i style="background:#7c9cff"></i>train</span><span><i style="background:#37d9b5"></i>val සිංහල</span><span><i style="background:#ffb547"></i>val English</span></div></div>
      <svg id="chart" class="chart"></svg></div>
    <div class="grid g2" style="margin-top:14px">
      <div class="card"><b>Model එක ලියන දේ (samples)</b><div id="samples" class="small" style="margin-top:8px"></div></div>
      <div class="card"><b>Run details</b><table style="margin-top:6px">
        <tr><td class="muted">Model</td><td>${esc(r.model_size || "—")} · ${fmt(r.params)} params</td></tr>
        <tr><td class="muted">Speed</td><td>${r.tok_per_s ? fmt(r.tok_per_s) + " tokens/s" : "—"}</td></tr>
        <tr><td class="muted">Data</td><td>${r.data?.si ? `සිං ${fmt(r.data.si.train_tokens)} · EN ${fmt(r.data.en?.train_tokens)} tokens` : "—"}</td></tr>
        <tr><td class="muted">Notes</td><td>${esc(r.notes || "")}</td></tr></table></div>
    </div>` : `<div class="card"><b>තාම training runs නෑ.</b><p class="muted">Kaggle GPU training එක පටන් ගත්තම මෙතන live පේනවා.</p></div>`}
  </div>`;
  if (!r) return;
  $("#runSel").onchange = (e) => { S.run = S.runs.find((x) => x.id === e.target.value); renderTrain(); };
  await drawRun();
  if (S.channel) sb.removeChannel(S.channel);
  S.channel = sb.channel("kai-train").on("postgres_changes", { event: "INSERT", schema: "public", table: "kai_metrics", filter: `run_id=eq.${r.id}` }, () => {
    clearTimeout(S.redraw); S.redraw = setTimeout(() => S.page === "train" && renderTrain(), 1500);
  }).subscribe();
}

async function drawRun() {
  const r = S.run;
  const { data: m } = await sb.from("kai_metrics").select("step,loss,val_loss_si,val_loss_en").eq("run_id", r.id).order("step").limit(5000);
  const series = [
    { c: "#7c9cff", pts: (m || []).filter((x) => x.loss != null).map((x) => [x.step, x.loss]) },
    { c: "#37d9b5", pts: (m || []).filter((x) => x.val_loss_si != null).map((x) => [x.step, x.val_loss_si]) },
    { c: "#ffb547", pts: (m || []).filter((x) => x.val_loss_en != null).map((x) => [x.step, x.val_loss_en]) },
  ];
  chart($("#chart"), series);
  const { data: s } = await sb.from("kai_samples").select("*").eq("run_id", r.id).order("step", { ascending: false }).limit(5);
  $("#samples").innerHTML = (s || []).length ? `<div class="muted">step ${s[0].step}</div>` + s.map((x) => `<div class="sample"><span class="p">${esc(x.prompt.replace(/<\|[a-z]+\|>/g, "").trim())}</span><span class="o">${esc(x.output)}</span></div>`).join("") : `<p class="muted">තාම නෑ</p>`;
}

function chart(svg, series) {
  const W = svg.clientWidth || 800, H = svg.clientHeight || 280, P = { l: 40, r: 10, t: 10, b: 24 };
  const all = series.flatMap((s) => s.pts);
  if (!all.length) { svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle">no data yet</text>`; return; }
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs) || 1, y0 = Math.max(0, Math.min(...ys) - 0.2), y1 = Math.max(...ys) + 0.2;
  const X = (v) => P.l + ((v - x0) / (x1 - x0 || 1)) * (W - P.l - P.r), Y = (v) => H - P.b - ((v - y0) / (y1 - y0 || 1)) * (H - P.t - P.b);
  let g = "";
  for (let i = 0; i <= 4; i++) { const v = y0 + (i * (y1 - y0)) / 4; g += `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#252a37"/><text x="${P.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`; }
  for (let i = 0; i <= 4; i++) { const v = x0 + (i * (x1 - x0)) / 4; g += `<text x="${X(v)}" y="${H - 6}" text-anchor="middle">${fmt(Math.round(v), 0)}</text>`; }
  for (const s of series) if (s.pts.length) g += `<polyline fill="none" stroke="${s.c}" stroke-width="2" points="${s.pts.map((p) => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" ")}"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = g;
}

// ---------------------------------------------------------------- models page
async function renderModels() {
  await loadModels();
  $("#main").innerHTML = `<div class="page"><h1>🧠 Models</h1><p class="sub muted">Train කරපු model versions. Default එක Chat එකේ මුලින්ම load වෙනවා.</p>
    <div class="card"><table><tr><th>Model</th><th>Params</th><th>Size</th><th>Trained</th><th></th></tr>
    ${S.models.map((m) => `<tr><td><b>${esc(m.label || m.name)}</b>${m.db?.is_default ? ' <span class="pill done">default</span>' : ""}${m.smoke ? ' <span class="pill paused">test</span>' : ""}<div class="muted small">${esc(m.note || "")}</div></td>
      <td>${fmt(m.params)}</td><td>${m.size_mb ?? "?"} MB</td><td>${m.tokens ? fmt(m.tokens) + " tokens · step " + fmt(m.step, 0) : "—"}</td>
      <td><button class="btn small" data-def="${esc(m.name)}">Set default</button> <button class="btn small" data-use="${esc(m.name)}">Chat</button></td></tr>`).join("") || `<tr><td colspan="5" class="muted">තාම model නෑ</td></tr>`}
    </table></div></div>`;
  $("#main").querySelectorAll("[data-use]").forEach((b) => (b.onclick = () => { S.model = b.dataset.use; go("chat"); }));
  $("#main").querySelectorAll("[data-def]").forEach((b) => (b.onclick = async () => {
    const m = S.models.find((x) => x.name === b.dataset.def);
    await sb.from("kai_models").update({ is_default: false }).neq("name", m.name);
    const { error } = await sb.from("kai_models").upsert({ owner: S.user.id, name: m.name, path: "models/" + m.name, params: m.params, size_mb: m.size_mb, step: m.step, tokens: m.tokens, is_default: true }, { onConflict: "owner,name" });
    if (error) return toast(error.message);
    S.model = m.name; toast("Default: " + (m.label || m.name)); renderModels();
  }));
}

// ---------------------------------------------------------------- teach (fine-tuning data)
async function renderTeach() {
  const [{ data: rows, count }, { count: liked }, { count: fixed }] = await Promise.all([
    sb.from("kai_teach").select("*", { count: "exact" }).order("id", { ascending: false }).limit(50),
    sb.from("kai_messages").select("id", { count: "exact", head: true }).eq("rating", 1),
    sb.from("kai_messages").select("id", { count: "exact", head: true }).not("ideal", "is", null),
  ]);
  $("#main").innerHTML = `<div class="page"><h1>🎓 Teach Kavora AI</h1>
    <p class="sub muted">ප්‍රශ්න + හරි උත්තර මෙතන දාන්න. Pre-training එකෙන් පස්සේ මේවයින් model එකට <b>chat කරන්න</b> උගන්වනවා (fine-tuning).</p>
    <div class="grid g4" style="margin-bottom:14px">
      <div class="card stat"><div class="k">Teach pairs</div><div class="v">${count ?? 0}</div></div>
      <div class="card stat"><div class="k">👍 chat answers</div><div class="v">${liked ?? 0}</div></div>
      <div class="card stat"><div class="k">✏️ corrected</div><div class="v">${fixed ?? 0}</div></div>
      <div class="card stat"><div class="k">Total for training</div><div class="v">${(count || 0) + (liked || 0) + (fixed || 0)}</div></div>
    </div>
    <form id="teachForm" class="card grid" style="gap:10px">
      <textarea id="tq" rows="2" placeholder="ප්‍රශ්නය / Question — උදා: ශ්‍රී ලංකාවේ අගනුවර මොකක්ද?" required></textarea>
      <textarea id="ta" rows="3" placeholder="හරි උත්තරය / Answer — උදා: ශ්‍රී ලංකාවේ පරිපාලන අගනුවර ශ්‍රී ජයවර්ධනපුර කෝට්ටේ. වාණිජ අගනුවර කොළඹ." required></textarea>
      <div class="row"><select id="tl" style="width:auto"><option value="si">සිංහල</option><option value="en">English</option><option value="mix">Mixed</option></select><button class="btn primary">＋ Add</button></div>
    </form>
    <div class="card" style="margin-top:14px"><table><tr><th>Question</th><th>Answer</th><th></th></tr>
      ${(rows || []).map((r) => `<tr><td>${esc(r.prompt)}</td><td>${esc(r.answer)}</td><td><button class="btn small ghost" data-del="${r.id}">✕</button></td></tr>`).join("") || `<tr><td colspan="3" class="muted">තාම නෑ</td></tr>`}
    </table></div></div>`;
  $("#teachForm").onsubmit = async (e) => {
    e.preventDefault();
    const { error } = await sb.from("kai_teach").insert({ prompt: $("#tq").value.trim(), answer: $("#ta").value.trim(), lang: $("#tl").value });
    if (error) return toast(error.message); toast("✓ Added"); renderTeach();
  };
  $("#main").querySelectorAll("[data-del]").forEach((b) => (b.onclick = async () => { await sb.from("kai_teach").delete().eq("id", b.dataset.del); renderTeach(); }));
}

sb.auth.onAuthStateChange((ev) => { if (ev === "SIGNED_OUT") showLogin(); });
boot();
