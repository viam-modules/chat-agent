"use strict";
// chat-agent web app. All state lives in the chat components; this page only
// remembers which conversation is open (in the URL hash).

import * as VIAM from "@viamrobotics/sdk";
import "./style.css";
import { cmd, connect, resourceNames } from "./conn";

// chat-agent web app. It talks to the viam:chat-agent:agent components directly through
// the Viam TypeScript SDK (WebRTC via app.viam.com), calling their DoCommand
// session verbs. All conversation state lives in the chat components; this
// page only remembers which conversation is open (in the URL hash).

/* eslint-disable @typescript-eslint/no-explicit-any */
type Any = any;

const $ = (id: string): Any => document.getElementById(id);
const st: Any = { cfg: null, chat: "", sessions: [], id: "", session: null, seq: 0, gen: 0, busy: false, pendingModel: "" };

const enc = encodeURIComponent;
const sessCmd = (command: string, extra: Record<string, VIAM.JsonValue> = {}, id?: string) =>
  cmd(st.chat, { command, session_id: id || st.id, ...extra });

// Chat components come from the web app's config.json; hosted as a Viam
// application there is none, so the ?chats= URL parameter or a probe of the
// machine's generic components (any that answer the "models" verb) is used.
async function chatList(): Promise<{ title: string; names: string[] }> {
  const q = new URLSearchParams(location.search);
  if (q.get("chats")) return { title: "Chat", names: q.get("chats")!.split(",").filter(Boolean) };
  try {
    const r = await fetch("config.json", { cache: "no-store" });
    if (r.ok) {
      const j = await r.json();
      if (Array.isArray(j.chats) && j.chats.length) return { title: j.title || "Chat", names: j.chats };
    }
  } catch {
    // not served by the component
  }
  const names = (await resourceNames())
    .filter((n) => n.type === "component" && n.subtype === "generic")
    .map((n) => n.name);
  const found = await Promise.all(
    names.map(async (n) => {
      try {
        const r: Any = await cmd(n, { command: "models" }, 5000);
        return r && Array.isArray(r.models) ? n : "";
      } catch {
        return "";
      }
    })
  );
  return { title: "Chat", names: found.filter(Boolean) };
}

async function chatInfo(name: string): Promise<Any> {
  const ci: Any = { name, models: [], default: "" };
  try {
    const r: Any = await cmd(name, { command: "models" }, 10000);
    ci.models = (r.models || []).filter((m: Any) => typeof m === "string");
    ci.default = r.default || "";
    if (ci.default && !ci.models.includes(ci.default)) ci.models.unshift(ci.default);
  } catch (e: Any) {
    ci.error = e.message || String(e);
  }
  return ci;
}

// --- rendering --------------------------------------------------------------

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// A small Markdown subset: fenced code, inline code, bold, italics, links,
// bullet and numbered lists, paragraphs.
function md(src) {
  const out = [];
  const parts = String(src || "").split(/```/);
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      out.push("<pre><code>" + esc(part.replace(/^[^\n]*\n/, "")) + "</code></pre>");
      return;
    }
    for (const block of part.split(/\n{2,}/)) {
      const b = block.trim();
      if (!b) continue;
      const lines = b.split("\n");
      if (lines.every((l) => /^\s*[-*] /.test(l))) {
        out.push("<ul>" + lines.map((l) => "<li>" + inline(l.replace(/^\s*[-*] /, "")) + "</li>").join("") + "</ul>");
      } else if (lines.every((l) => /^\s*\d+[.)] /.test(l))) {
        out.push("<ol>" + lines.map((l) => "<li>" + inline(l.replace(/^\s*\d+[.)] /, "")) + "</li>").join("") + "</ol>");
      } else if (/^#{1,4} /.test(b) && lines.length === 1) {
        out.push("<p><strong>" + inline(b.replace(/^#+ /, "")) + "</strong></p>");
      } else {
        out.push("<p>" + lines.map(inline).join("<br>") + "</p>");
      }
    }
  });
  return out.join("");
}
function inline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
}

function el(tag: string, cls?: string, html?: string): Any {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}

function details(cls, label, body) {
  const d = el("details", cls);
  d.append(el("summary", "", label), el("pre", "", esc(body)));
  return d;
}

function prettyArgs(a) {
  try { return JSON.stringify(JSON.parse(a), null, 2); } catch { return String(a || ""); }
}

function renderLog(messages: Any[], partial?: string, reasoning?: string) {
  const log = $("log");
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  log.replaceChildren();
  const s = st.session;
  if (!messages.length && !partial) {
    log.append(el("div", "empty", "Ask a question to start a conversation."));
    return;
  }
  const results = {};
  for (const m of messages) if (m.role === "tool") results[m.tool_call_id] = m;
  messages.forEach((m, i) => {
    if (s && s.compacted_through && i === s.compacted_through) {
      log.append(details("summary", "Earlier messages are summarized. The model now sees this summary instead of them.", s.summary || ""));
    }
    if (m.role === "user") {
      const u = el("div", "msg user", esc(m.content));
      const b = el("button", "msgdel", "✕");
      b.type = "button";
      b.title = "Delete this message and its reply";
      b.onclick = () => deleteTurn(i);
      u.append(b);
      log.append(u);
    }
    else if (m.role === "assistant") {
      if (m.reasoning) log.append(details("reasoning", "Thinking", m.reasoning));
      if (m.content) log.append(el("div", "msg assistant", md(m.content)));
      for (const tc of m.tool_calls || []) {
        const r = results[tc.id];
        const label = "🔧 " + esc(tc.name) + (r ? "" : " (running…)");
        log.append(details("tool", label, prettyArgs(tc.args) + (r ? "\n\n→ " + r.content : "")));
      }
    }
  });
  if (reasoning) log.append(details("reasoning", "Thinking…", reasoning));
  if (partial) log.append(el("div", "msg assistant partial", md(partial)));
  if (s && s.status === "error" && s.error) log.append(el("div", "msg error", esc("Error: " + s.error)));
  if (atBottom || partial) log.scrollTop = log.scrollHeight;
}

function fmtK(n) { return n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + "k" : String(n); }

function renderContext(c) {
  const box = $("ctx");
  if (!c || !c.budget) { box.hidden = true; return; }
  box.hidden = false;
  const pct = Math.min(100, (100 * c.tokens) / c.budget);
  $("ctxfill").style.width = pct + "%";
  $("ctxfill").classList.toggle("high", c.tokens >= c.compact_at * 0.8);
  $("ctxtext").textContent = fmtK(c.tokens) + " / " + fmtK(c.budget) + " tokens";
  box.title = `Context window: about ${c.tokens} tokens of ${c.budget} available (window ${c.window}). ` +
    `Older turns are summarized at ${c.compact_at}.` + (c.compacted_through ? ` ${c.compacted_through} of ${c.messages} messages are summarized now.` : "");
}

function renderSessions() {
  const ul = $("sessions");
  const f = $("filter").value.toLowerCase();
  ul.replaceChildren();
  if (st.sessionsErr) {
    ul.append(el("li", "err", esc(`Can't reach ${st.chat}: ${st.sessionsErr}. Conversations are kept in Mongo and come back once it's running.`)));
  }
  for (const s of st.sessions) {
    const title = s.title || "Untitled";
    if (f && !title.toLowerCase().includes(f)) continue;
    const li = el("li", s.id === st.id ? "active" : "");
    const t = el("div", "t" + (s.status === "running" ? " running" : ""));
    t.textContent = title;
    const when = new Date(s.updated);
    li.append(t, el("div", "m", esc(when.toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) + " · " + s.model)));
    li.onclick = () => { document.body.classList.remove("menu"); openSession(s.id); };
    ul.append(li);
  }
}

function renderModels() {
  const ci = st.cfg.chats.find((c) => c.name === st.chat) || { models: [] };
  const sel = $("model");
  sel.replaceChildren();
  const cur = st.session ? st.session.model : (st.pendingModel || ci.default);
  const names = [...ci.models];
  if (cur && !names.includes(cur)) names.unshift(cur);
  for (const n of names) {
    const o = el("option", "", esc(n));
    o.value = n;
    sel.append(o);
  }
  sel.value = cur || "";
  sel.hidden = names.length === 0;
}

function setBusy(b) {
  st.busy = b;
  document.body.classList.toggle("busy", b);
  $("send").hidden = b;
  $("stop").hidden = !b;
}

// --- actions ----------------------------------------------------------------

async function loadSessions() {
  try {
    const r = await cmd(st.chat, { command: "list_sessions", limit: 200 });
    st.sessions = r.sessions || [];
    st.sessionsErr = "";
  } catch (e) {
    // Keep what we had: a chat component that is down or restarting must
    // not look like one with no conversations.
    st.sessionsErr = (e && e.message) || String(e);
    console.warn(e);
  }
  renderSessions();
}

async function refreshSession(partial?: string, reasoning?: string) {
  const r = await sessCmd("get_session", { messages: true });
  st.session = r.session;
  showTitle(r.session);
  renderLog(r.messages || [], partial, reasoning);
  renderContext(r.context);
  return r;
}

// deleteTurn removes one of the user's messages and everything the
// assistant did in reply (tool calls included) from the conversation's
// stored history.
async function deleteTurn(index: number) {
  if (st.busy || !st.id) return;
  if (!confirm("Delete this message and its reply? They are removed from the database.")) return;
  try {
    await sessCmd("delete_turn", { index });
    await refreshSession();
    loadSessions();
  } catch (e) {
    $("log").append(el("div", "msg error", esc("Could not delete: " + e.message)));
  }
}

function showTitle(s) {
  const t = $("stitle");
  t.textContent = (s && s.title) || "Untitled";
  t.title = s && s.title_source === "user" ? "Named by you" : "Named automatically";
}

// renameSession names the conversation. A name you give is kept for good;
// clearing it lets the model name the conversation again.
async function renameSession() {
  if (!st.id || !st.session) return;
  const cur = st.session.title_source === "user" ? st.session.title || "" : "";
  const name = prompt("Name this conversation (leave empty to let the model name it):", cur || st.session.title || "");
  if (name === null) return;
  try {
    const r = await sessCmd("set_title", { title: name.trim() });
    st.session = r.session;
    showTitle(r.session);
    loadSessions();
    if (!name.trim()) waitForTitle(st.gen);
  } catch (e) {
    $("log").append(el("div", "msg error", esc("Could not rename: " + e.message)));
  }
}

// waitForTitle watches for the model's title, which arrives just after a
// reply finishes, and shows it.
async function waitForTitle(gen: number) {
  if (!st.session || st.session.title_source === "user") return;
  const id = st.id;
  const deadline = Date.now() + 60000;
  while (gen === st.gen && Date.now() < deadline) {
    let r;
    try {
      r = await sessCmd("events", { after: st.seq, wait_ms: 20000 }, id);
    } catch {
      return;
    }
    if (gen !== st.gen) return;
    st.seq = Math.max(st.seq, r.last_seq || 0);
    const evs = r.events || [];
    const t = evs.find((ev) => ev.type === "title");
    if (t) {
      if (st.session) { st.session.title = t.data.title; st.session.title_source = t.data.source; }
      showTitle(st.session);
      loadSessions();
      return;
    }
    // Something else happened (a new message): the next poll takes over.
    if (evs.length || r.status === "running") return;
  }
}

async function openSession(id) {
  st.gen++;
  st.id = id;
  st.session = null;
  location.hash = enc(st.chat) + "/" + enc(id);
  renderSessions();
  setBusy(false);
  try {
    const r = await refreshSession();
    st.seq = r.session.event_seq || 0;
    renderModels();
    $("del").hidden = false;
    $("rename").hidden = false;
    if (r.session.status === "running") poll(st.gen);
  } catch (e) {
    $("log").replaceChildren(el("div", "msg error", esc(e.message)));
  }
}

function newConversation() {
  st.gen++;
  st.id = "";
  st.session = null;
  history.replaceState(null, "", location.pathname + "#" + enc(st.chat));
  $("stitle").textContent = "New conversation";
  $("stitle").title = "";
  $("del").hidden = true;
  $("rename").hidden = true;
  setBusy(false);
  renderLog([]);
  renderContext(null);
  renderModels();
  renderSessions();
  $("input").focus();
}

async function send(text) {
  if (!st.id) {
    // No title: the chat names the conversation (the start of the first
    // message until the model has replied).
    const r = await cmd(st.chat, { command: "create_session", model: $("model").value });
    st.gen++;
    st.id = r.session.id;
    st.session = r.session;
    st.seq = r.session.event_seq || 0;
    location.hash = enc(st.chat) + "/" + enc(st.id);
    $("stitle").textContent = text.replace(/\s+/g, " ").trim().slice(0, 80);
    $("del").hidden = false;
    $("rename").hidden = false;
  }
  setBusy(true);
  await sessCmd("send", { text });
  // Show the question right away; the next refresh replaces it.
  const log = $("log");
  if (log.querySelector(".empty")) log.replaceChildren();
  log.append(el("div", "msg user", esc(text)));
  log.scrollTop = log.scrollHeight;
  loadSessions();
  poll(st.gen, true);
}

// poll long-polls the session's events while a run is going, refreshing
// the transcript on each event and showing the reply as it streams.
async function poll(gen: number, justSent?: boolean) {
  const id = st.id;
  setBusy(true);
  let sawRun = !justSent;
  while (gen === st.gen) {
    let r;
    try {
      r = await sessCmd("events", { after: st.seq, wait_ms: 20000 }, id);
    } catch (e) {
      if (gen !== st.gen) return;
      await new Promise((ok) => setTimeout(ok, 2000));
      continue;
    }
    if (gen !== st.gen) return;
    for (const ev of r.events || []) {
      if (ev.type === "status" && ev.data && ev.data.status === "running") sawRun = true;
      if (ev.type === "user") sawRun = true;
    }
    if (r.status === "running") sawRun = true;
    const changed = (r.events || []).length > 0;
    st.seq = Math.max(st.seq, r.last_seq || 0);
    if (changed || r.partial || r.reasoning) {
      if (changed) await refreshSession(r.partial, r.reasoning).catch(() => {});
      else renderLogPartial(r.partial, r.reasoning);
    }
    if (sawRun && r.status !== "running") break;
  }
  if (gen !== st.gen) return;
  await refreshSession().catch(() => {});
  setBusy(false);
  loadSessions();
  waitForTitle(gen);
}

function renderLogPartial(partial?: string, reasoning?: string) {
  const log = $("log");
  log.querySelectorAll(".partial, details.reasoning.live").forEach((n) => n.remove());
  if (reasoning && !partial) {
    const d = details("reasoning live", "Thinking…", reasoning);
    log.append(d);
  }
  if (partial) log.append(el("div", "msg assistant partial", md(partial)));
  log.scrollTop = log.scrollHeight;
}

// --- wiring -----------------------------------------------------------------

$("form").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("input").value.trim();
  if (!text || st.busy) return;
  $("input").value = "";
  autosize();
  try {
    await send(text);
  } catch (err) {
    setBusy(false);
    $("log").append(el("div", "msg error", esc(err.message)));
  }
};
$("input").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("form").requestSubmit();
  }
};
function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = t.scrollHeight + 2 + "px";
}
$("input").oninput = autosize;
$("stop").onclick = () => st.id && sessCmd("cancel").catch(() => {});
$("new").onclick = () => { document.body.classList.remove("menu"); newConversation(); };
$("rename").onclick = renameSession;
$("stitle").ondblclick = renameSession;
$("menu").onclick = () => document.body.classList.toggle("menu");
$("filter").oninput = renderSessions;
$("model").onchange = async () => {
  const m = $("model").value;
  if (!st.id) { st.pendingModel = m; return; }
  try {
    await sessCmd("set_model", { model: m });
    await refreshSession();
    loadSessions();
  } catch (e) {
    $("log").append(el("div", "msg error", esc(e.message)));
    renderModels();
  }
};
$("del").onclick = async () => {
  if (!st.id || !confirm("Delete this conversation? Its history is removed from the database.")) return;
  await sessCmd("delete_session").catch((e: Any) => alert(e.message));
  await loadSessions();
  newConversation();
};
$("chat").onchange = async () => {
  st.chat = $("chat").value;
  st.pendingModel = "";
  st.sessions = [];
  await loadSessions();
  newConversation();
};

async function init() {
  $("log").replaceChildren(el("div", "empty", "Connecting to the machine…"));
  await connect();
  const list = await chatList();
  if (!list.names.length) throw new Error("no chat components found on this machine");
  st.cfg = { title: list.title, chats: await Promise.all(list.names.map(chatInfo)) };
  document.title = st.cfg.title;
  $("title").textContent = st.cfg.title;
  for (const c of st.cfg.chats) {
    const o = el("option", "", esc(c.name) + (c.error ? " (unavailable)" : ""));
    o.value = c.name;
    $("chat").append(o);
  }
  $("chat").hidden = st.cfg.chats.length < 2;
  const [hc, hid] = location.hash.slice(1).split("/").map(decodeURIComponent);
  st.chat = st.cfg.chats.some((c) => c.name === hc) ? hc : st.cfg.chats[0].name;
  $("chat").value = st.chat;
  await loadSessions();
  if (hid) openSession(hid);
  else newConversation();
}
init().catch((e: Any) => $("log").replaceChildren(el("div", "msg error", esc("Could not load: " + e.message))));
