// Preferences > Stream Deck and Status screen: the cards there, and the two editors (what is on each key of a deck,
// what sits where on a screen). What can be chosen comes from /api/hardware/catalogue, and every picture is drawn by
// the server's own code with example data, so a key here looks as it does on the deck. Loaded before app.js; uses its
// el / api / S / $ when called.
"use strict";

const HW = {cat: null, cards: {}};
const hwCatalogue = async () => HW.cat || (HW.cat = await api("/api/hardware/catalogue"));
const hwCopy = (x) => JSON.parse(JSON.stringify(x));
const hwPost = (path, body) => api("/api/hardware/" + path, body);
const hwBtn = (text, onclick, cls = "", title = "") => el("button", {class: "btn btn-sm " + cls, type: "button", text, onclick, title: title || null});

// ======== Preferences: the cards ==============================================================================
function hwRefresh(fresh) {
  return api("/api/hardware" + (fresh ? "?fresh=1" : "")).then((d) => {
    HW.status = d;
    for (const f of Object.values(HW.cards)) f(d);
  }).catch(() => {});
}
const hwLater = () => { hwRefresh(); setTimeout(hwRefresh, 1200); setTimeout(hwRefresh, 4000); };

// one editor at a time: a second one would save its older copy over the first one's changes
async function hwOpen(editor, d, key) {
  if (HW.open) return;
  HW.open = true;
  try { await editor(d, key); } catch (e) { HW.open = false; document.querySelector(".hw-back")?.remove(); throw e; }
}

// one device: its tick, how it's doing, what it shows and Customise
function hwDeviceRow(d, what, list, field, note) {
  const set = (ch) => hwPost("device", {what, key: d.key, ...ch}).then(hwLater).catch((e) => { stat.textContent = e.message; });
  const on = el("input", {type: "checkbox", onchange: () => set({on: on.checked})});
  on.checked = !!d.on;
  const good = d.on && (d.status === "Connected");
  const stat = el("div", {class: "field-hint deck-status" + (good ? " deck-on" : ""), text: d.on ? (good ? "On" : d.status) : "Off"});
  const pick = el("select", {onchange: () => set({[field]: pick.value})},
    el("optgroup", {label: "Fizgig's own"}, ...list.filter((s) => s.own).map((s) => el("option", {value: s.key, text: s.name, title: s.for}))),
    list.some((s) => !s.own) ? el("optgroup", {label: "Yours"}, ...list.filter((s) => !s.own).map((s) =>
      el("option", {value: s.key, text: s.name + (s.problem ? " (needs fixing)" : ""), title: s.problem || s.for}))) : null);
  pick.value = list.some((s) => s.key === d[field]) ? d[field] : (what === "decks" ? "" : list[0].key);
  const row = el("div", {class: "hw-device"},
    el("div", {class: "hw-device-head"}, el("label", {class: "checkbox-label"}, on, " " + d.name),
      note ? el("span", {class: "hw-size", text: note}) : null, stat));
  if (d.connected) row.append(el("div", {class: "field-row"}, el("span", {class: "field-label", text: "Shows:"}), pick,
    hwBtn("Customise…", () => hwOpen(what === "decks" ? hwDeckEditor : hwScreenEditor, d, pick.value).catch((e) => { stat.textContent = e.message; }), "btn-primary")));
  return {row, set};
}

function deckCard() {
  const box = el("div", {class: "hw-devices"});
  HW.cards.deck = (d) => {
    box.replaceChildren();
    if (!d.installed) box.append(el("div", {class: "field-hint", text: "The Stream Deck support isn't installed yet: run the updater."}));
    for (const k of d.decks) {
      const {row, set} = hwDeviceRow(k, "decks", d.setups, "setup", k.cols ? `${k.cols} × ${k.rows} keys` : "");
      if (k.connected) {
        const level = el("input", {type: "range", min: "10", max: "100", step: "5", class: "deck-level", value: k.brightness,
          onchange: () => set({brightness: Number(level.value)})});
        const dim = el("select", {onchange: () => set({dim: Number(dim.value)})}, ...[[5, "5 quiet minutes"], [10, "10 quiet minutes"],
          [30, "30 quiet minutes"], [60, "an hour"], [0, "never"]].map(([v, t]) => el("option", {value: v, text: t})));
        dim.value = String(k.dim);
        row.append(el("div", {class: "field-row"}, el("span", {class: "field-label", text: "Brightness:"}), level,
          el("span", {class: "field-label hw-inline", text: "Dims after:"}), dim));
        if (k.untried) row.append(el("div", {class: "field-hint", text: "Fizgig hasn't been tried on this model yet: if " +
          "its keys look wrong or don't answer, tell us on GitHub."}));
      }
      box.append(row);
    }
    if (d.installed && !d.decks.length) box.append(el("div", {class: "field-row"},
      el("span", {class: "field-hint", text: "No Stream Deck found. Plug one in, then"}), hwBtn("Look again", () => hwRefresh(true))));
    for (const [n, why] of Object.entries(d.errors || {})) box.append(el("div", {class: "field-hint hw-bad", text: `The driver ${n} couldn't be used: ${why}`}));
    for (const [n, why] of Object.entries(d.unreadable || {})) box.append(el("div", {class: "field-hint hw-bad", text: `${n} couldn't be read: ${why}`}));
  };
  hwRefresh(true);
  const qr = el("div", {class: "hw-qr"});
  const phone = hwBtn("Use a phone or tablet…", async () => {
    qr.replaceChildren();
    const open = hwBtn("Open it in a new window here", () => window.open("/deck", "_blank", "width=900,height=600"));
    if (!S.passwordOn) return qr.append(el("div", {class: "field-hint", text: "To open it on a phone or tablet, set a password " +
      "first (Web UI, above): Fizgig only answers other devices when it has one."}), open);
    try {
      const r = await api("/api/phone_link", {to: "deck"}), code = el("div", {class: "phone-qr hw-code"});
      code.innerHTML = qrSvg(r.url);
      qr.append(code, el("div", {}, el("div", {class: "field-hint", text: "Scan it with the phone or tablet: its screen becomes " +
        "a deck with your setup. The code works once and hides in 30 seconds."}), open));
      setTimeout(() => qr.contains(code) && qr.replaceChildren(), (r.seconds || 30) * 1000);
    } catch (e) { qr.append(el("div", {class: "field-hint", text: e.message}), open); }
  });
  return el("div", {class: "section-card"}, el("div", {class: "card-title"}, el("span", {text: "Stream Deck"})),
    el("div", {class: "card-desc", text: "Run Fizgig from a Stream Deck plugged into this computer: the run's progress and " +
      "buttons, its previews, keys for Fizgig's tabs and Studio's sliders. Customise puts anything on any key."}),
    el("div", {class: "card-content"}, box,
      el("div", {class: "field-hint", text: "Fizgig takes over the whole deck while it's ticked, and leaves it alone while " +
        "Elgato's own app is running. Hold the picture key to see the picture across the deck. Stop needs a hold, so a tap never ends a run."}),
      el("div", {class: "field-row"}, el("span", {class: "field-label", text: "No deck?"}), phone), qr));
}

function statusScreenCard() {
  const box = el("div", {class: "hw-devices"});
  HW.cards.screen = (d) => {
    box.replaceChildren();
    if (d.screens_unavailable) return box.append(el("div", {class: "field-hint", text: d.screens_unavailable}));
    for (const k of d.screens) {
      const {row} = hwDeviceRow(k, "screens", d.layouts, "layout", "");
      if (!k.layout && k.connected) row.querySelector("select").value = k.width >= k.height ? "status_wide" : "status_tall";
      box.append(row);
    }
  };
  return el("div", {class: "section-card"}, el("div", {class: "card-title"}, el("span", {text: "Status screen"})),
    el("div", {class: "card-desc", text: "A spare monitor shows the run by itself: its progress, loss, previews and the GPU, " +
      "with buttons to tap on a touchscreen (or click). Studio's sliders can go there too. Customise lays it out your way."}),
    el("div", {class: "card-content"}, box,
      el("div", {class: "field-hint", text: "Fizgig covers the whole of a ticked monitor; untick it to have it back. Hold a " +
        "picture to fill the screen with it."})));
}

// ======== shared by both editors ==============================================================================
// the window: a top bar (name, undo, redo, saved, ...), and three columns
function hwWindow(title, onclose) {
  const w = {save: async () => true, name: el("input", {type: "text", class: "hw-name", maxlength: "60", "aria-label": "Its name"}), said: el("span", {class: "hw-said", role: "status"}),
    undo: hwBtn("↶ Undo", null, "", "Ctrl+Z"), redo: hwBtn("↷ Redo", null, "", "Ctrl+Y"), tools: el("div", {class: "hw-tools"}),
    left: el("div", {class: "hw-left"}), mid: el("div", {class: "hw-mid"}), right: el("div", {class: "hw-right"})};
  w.close = async () => {
    if (w.closing) return;
    w.closing = true;
    const saved = await w.save();
    w.closing = false;
    if (!saved && !w.sure) { w.sure = true; return; }        // it says so; Done again leaves without the change
    document.removeEventListener("keydown", w.keydown); w.back.remove(); HW.open = false; onclose();
  };
  w.win = el("div", {class: "modal-window hw-window", role: "dialog", "aria-label": title, tabindex: "-1"},
    el("div", {class: "modal-header hw-head"}, el("span", {text: title}), w.name, w.undo, w.redo, w.said, w.tools,
      hwBtn("Done", () => w.close(), "btn-primary")),
    el("div", {class: "hw-body"}, w.left, w.mid, w.right));
  w.back = el("div", {class: "modal-backdrop active hw-back"}, w.win);
  document.body.append(w.back);
  w.win.focus();
  return w;
}

// what is being edited: undo / redo, and saving a moment after each change. An edit of Fizgig's own becomes the user's
// own copy, which the device then uses. D.dirty: there is a change the server doesn't have yet
function hwDoc(what, device, key, data, own, w, redraw) {
  const D = {key, data, own, past: [], next: [], busy: null, again: false, dirty: false};
  const show = () => {
    w.name.value = D.data.name;
    w.undo.disabled = !D.past.length; w.redo.disabled = !D.next.length;
  };
  const say = (t, bad) => { w.said.textContent = t; w.said.classList.toggle("hw-bad", !!bad); };
  const field = what === "deck" ? "setup" : "layout", group = what === "deck" ? "decks" : "screens";
  D.save = async () => {
    if (D.busy) { D.again = true; return D.busy; }
    if (!D.dirty) return;
    say("Saving…");
    D.busy = (async () => {
      D.dirty = false;
      try {
        const r = await hwPost("save", {what, key: D.own ? "" : D.key, data: D.data});
        if (r.key !== D.key || D.own) { D.key = r.key; D.own = false; D.unset = true; }
        if (D.unset) {                             // a new one: the device shows it, and it is in the lists from now on
          await hwPost("device", {what: group, key: device.key, [field]: r.key});
          D.unset = false;
          await hwRefresh();
          if (D.saved) D.saved();
        }
        say("Saved");
      } catch (e) { D.dirty = true; say("Not saved: " + e.message, true); }
      D.busy = null;
      if (D.again) { D.again = false; return D.save(); }
    })();
    return D.busy;
  };
  const later = debounce(() => D.save(), 350);
  w.save = async () => {                      // Done: true when the server has everything (8 s at most)
    await Promise.race([D.save(), new Promise((ok) => setTimeout(ok, 8000))]);
    if (!D.dirty && !D.busy) return true;
    say("Your last change isn't saved. Export keeps it as a file; Done again closes without it.", true);
    return false;
  };
  D.change = (fn, soft) => {                  // soft: typing in a box - one undo step for the lot
    if (!soft || D.soft !== soft) D.past = [...D.past.slice(-79), hwCopy(D.data)];
    D.soft = soft || null; D.next = [];
    if (D.own && D.data.name === D.ownName) D.data.name = D.copyName;
    D.dirty = true; w.sure = false;
    fn(D.data);
    show(); redraw(!!soft); later();
  };
  const step = (from, to) => {
    if (!from.length) return;
    to.push(hwCopy(D.data)); D.data = from.pop(); D.soft = null; w.sure = false;
    D.dirty = !(D.own && !D.past.length && !D.busy);       // back at Fizgig's own before a copy was made: nothing to keep
    if (D.dirty && D.wasOwn && D.data.name === D.ownName) D.data.name = D.copyName;      // the copy keeps a name of its own
    show(); redraw(); later();
  };
  D.ownName = data.name; D.copyName = what === "deck" ? "My deck" : "My screen";
  w.undo.addEventListener("click", () => step(D.past, D.next));
  w.redo.addEventListener("click", () => step(D.next, D.past));
  w.name.addEventListener("input", () => { const v = w.name.value; D.change((d) => { d.name = v; }, "name"); w.name.value = v; });
  D.undo = () => step(D.past, D.next); D.redo = () => step(D.next, D.past);
  D.open = (k, d, isOwn) => { Object.assign(D, {key: k, data: d, own: isOwn, wasOwn: isOwn, past: [], next: [], ownName: d.name, dirty: false, unset: false, soft: null}); show(); say(isOwn ? "Fizgig's own: a change makes your copy" : ""); };
  D.open(key, data, own);
  return D;
}

// Export, Import and Delete, the same in both
function hwFileTools(what, D, w, reopen) {
  const pick = el("input", {type: "file", accept: ".json,application/json", style: "display:none", onchange: async () => {
    const f = pick.files[0];
    pick.value = "";
    if (!f) return;
    try {
      if (f.size > 400000) throw new Error("That file is too big to be one of these.");
      const r = await hwPost("save", {what, key: "", data: JSON.parse(await f.text())});
      reopen(r.key);
    } catch (e) { w.said.textContent = e instanceof SyntaxError ? "That file isn't one of these." : e.message; w.said.classList.add("hw-bad"); }
  }});
  const del = hwBtn("Delete", async () => {
    if (del.dataset.sure !== "1") { del.dataset.sure = "1"; del.textContent = "Delete it?"; del.classList.add("btn-danger"); setTimeout(() => { del.dataset.sure = ""; del.textContent = "Delete"; del.classList.remove("btn-danger"); }, 3500); return; }
    D.dirty = false;                            // nothing of it is saved again
    await D.busy;
    await hwPost("delete", {what, key: D.key}).catch(() => {});
    reopen("");
  }, "", "Deletes this one from Fizgig: export it first to keep it");
  const out = [hwBtn("Export", () => {
    const a = el("a", {href: URL.createObjectURL(new Blob([JSON.stringify(D.data, null, 1)], {type: "application/json"})),
      download: (D.data.name || "setup").replace(/[^\w -]+/g, "").trim().replace(/ +/g, "_") + ".json"});
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }, "", "Save it as a file, to keep or share"), hwBtn("Import…", () => pick.click(), "", "Open a file someone shared"), pick, del];
  const sync = () => { del.style.display = D.own ? "none" : ""; };
  sync();
  return {nodes: out, sync};
}

// the settings of one key, dial or card: its options, its words, icon and colour
function hwEntryForm(cat, a, entry, change, o) {
  const box = el("div", {class: "hw-form"});
  const row = (label, ...x) => el("div", {class: "hw-row"}, el("span", {class: "hw-label", text: label}), ...x);
  for (const op of a.options || []) {
    if (op.kind === "number") {
      const i = el("input", {type: "number", min: op.min, max: op.max, value: entry[op.key] ?? op.default, oninput: () => {
        const v = Math.max(op.min, Math.min(op.max, Math.round(Number(i.value)) || op.min));
        change((e) => { e[op.key] = v; }, "n");
      }});
      box.append(row(op.label + ":", i));
    } else {
      const list = op.kind === "page" ? o.pages : op.choices;
      const s = el("select", {onchange: () => change((e) => { e[op.key] = s.value; })},
        op.kind === "page" && !list.some((p) => p[0] === entry[op.key]) ? el("option", {value: "", text: "Pick a page"}) : null,
        ...list.map(([v, t]) => el("option", {value: v, text: t})));
      s.value = entry[op.key] ?? op.default ?? "";
      box.append(row(op.label + ":", s));
    }
  }
  const words = o.words || "label", t = el("input", {type: "text", maxlength: "40", value: entry[words] || "", placeholder: o.card ? "Its own" : "Its own words",
    oninput: () => change((e) => { if (t.value) e[words] = t.value; else delete e[words]; }, words)});
  if (!o.noWords) box.append(row(o.card ? "Title:" : "Label:", t));
  if (!o.card && !o.dial) {
    const own = a.key === "tab" ? (cat.tabs.find((t) => t.key === entry.to) || {icon: a.icon}).icon : a.icon;
    const show = entry.icon || own, open = el("button", {type: "button", class: "hw-iconbtn", title: "Pick another icon"},
      el("img", {src: (cat.icons.find((x) => x.key === show) || cat.icons[0]).pic, alt: show}));
    const grid = el("div", {class: "hw-icons", hidden: true}, ...cat.icons.map((x) => el("button", {type: "button", title: x.key,
      class: x.key === show ? "on" : "", onclick: () => change((e) => { if (x.key === own) delete e.icon; else e.icon = x.key; })}, el("img", {src: x.pic, alt: x.key}))));
    open.addEventListener("click", () => { grid.hidden = !grid.hidden; });
    box.append(row("Icon:", open), grid);
  }
  const free = el("input", {type: "color", value: /^#/.test(entry.colour || "") ? entry.colour : a.colour || "#3b82f6", title: "Any colour",
    onchange: () => change((e) => { e.colour = free.value; })});
  if (!o.noColour) box.append(row("Colour:", el("div", {class: "hw-colours"},
    el("button", {type: "button", class: "hw-dot hw-dot-own" + (entry.colour ? "" : " on"), title: "Its own colour", text: "A", onclick: () => change((e) => { delete e.colour; })}),
    ...cat.colours.map((c) => el("button", {type: "button", class: "hw-dot" + (entry.colour === c.key ? " on" : ""), title: c.key,
      style: `background:${c.hex}`, onclick: () => change((e) => { e.colour = c.key; })})), free)));
  if (o.hold) {
    if (a.holds) box.append(el("div", {class: "field-hint", text: a.holds + "."}));
    else {
      const h = el("input", {type: "checkbox", onchange: () => change((e) => { if (h.checked) e.hold = true; else delete e.hold; })});
      h.checked = !!entry.hold;
      box.append(el("label", {class: "checkbox-label", title: "A tap does nothing; holding it for a moment does"}, h, " Needs a hold"));
    }
  }
  return box;
}

// the list to choose from, by group, with a search box. pick(action); each can be dragged onto a key as well
function hwPalette(list, groups, current, pick) {
  const find = el("input", {type: "text", class: "hw-find", placeholder: "Search", "aria-label": "Search", oninput: () => fill()});
  const box = el("div", {class: "hw-list"});
  const fill = () => {
    const q = find.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    box.replaceChildren();
    for (const g of groups) {
      const hits = list.filter((a) => a.group === g && q.every((x) => `${a.label} ${a.hint} ${a.group}`.toLowerCase().includes(x)));
      if (!hits.length) continue;
      box.append(el("div", {class: "hw-group", text: g}), ...hits.map((a) => el("button", {type: "button", title: a.hint, draggable: "true",
        class: "hw-item" + (a.key === current() ? " on" : ""), onclick: () => pick(a),
        ondragstart: (e) => { e.dataTransfer.setData("text/plain", "new:" + a.key); e.dataTransfer.effectAllowed = "copy"; }},
      a.pic ? el("img", {src: a.pic, alt: ""}) : null, el("span", {}, el("b", {text: a.label}), el("small", {text: a.hint})))));
    }
    if (!box.children.length) box.append(el("div", {class: "field-hint", text: "Nothing by that name."}));
  };
  fill();
  return {node: el("div", {class: "hw-palette"}, find, box), fill};
}

// ======== the deck editor ======================================================================================
async function hwDeckEditor(dev, startKey) {
  const cat = await hwCatalogue(), byKey = Object.fromEntries(cat.actions.map((a) => [a.key, a])), dialBy = Object.fromEntries(cat.dials.map((a) => [a.key, a]));
  const E = {page: 0, sel: "", dial: -1, clip: null, trying: null, seen: null, alive: true, drawn: 0};
  let D;
  const isOwn = (k) => !(HW.status.setups.find((s) => s.key === k) || {own: true}).own ? false : true;
  const w = hwWindow("Customise your deck", () => { E.alive = false; endTry(); hwLater(); });
  const load = async (k) => (await api(`/api/hardware/setup?key=${encodeURIComponent(k)}&cols=${dev.cols}&rows=${dev.rows}`)).setup;
  let first;
  try { first = await load(startKey); } catch (e) { startKey = ""; first = await load(""); }
  if (!E.alive) return;                                 // closed while it loaded
  const grid = () => D.data.grid, page = () => D.data.pages[E.page] || D.data.pages[0];
  const setKey = (pos, fn, soft) => D.change(() => { const ks = page().keys; const e = {...(ks[pos] || {})}; fn(e); if (e.do) ks[pos] = e; else delete ks[pos]; }, soft && soft + pos);

  // ---- the pages, on the left
  const drawLeft = () => {
    const d = D.data, p = page();
    const add = (copy) => D.change(() => {
      const ids = new Set(d.pages.map((x) => x.id));
      let n = d.pages.length + 1;
      while (ids.has("page" + n)) n++;
      const one = copy ? {...hwCopy(p), id: "page" + n, name: (p.name + " copy").slice(0, 24), tab: ""} :
        {id: "page" + n, name: "Page " + n, tab: "", keys: {"0,0": {do: "home"}}, dials: []};
      D.data.pages.splice(E.page + 1, 0, one); E.page += 1; E.sel = "";
    });
    const move = (by) => D.change(() => { const a = D.data.pages, [x] = a.splice(E.page, 1); E.page += by; a.splice(E.page, 0, x); });
    const list = el("div", {class: "hw-pages"}, ...d.pages.map((x, i) => el("button", {type: "button", class: "hw-page" + (i === E.page ? " on" : ""),
      onclick: () => { E.page = i; E.sel = ""; E.dial = -1; redraw(); }}, el("b", {text: x.name || x.id}),
      el("small", {text: i === 0 ? "The first page" : x.tab ? "Opens with " + (cat.tabs.find((t) => t.key === x.tab) || {label: x.tab}).label : ""}))));
    const name = el("input", {type: "text", maxlength: "24", value: p.name, oninput: () => { const v = name.value; D.change(() => { page().name = v; }, "pn" + p.id); }});
    const tab = el("select", {onchange: () => D.change(() => { page().tab = tab.value; })}, el("option", {value: "", text: "No tab"}),
      ...cat.tabs.map((t) => el("option", {value: t.key, text: t.label})));
    tab.value = p.tab || "";
    const follow = el("input", {type: "checkbox", onchange: () => D.change(() => { D.data.follow = follow.checked; })});
    follow.checked = d.follow !== false;
    const gone = hwBtn("Delete", () => D.change(() => { D.data.pages.splice(E.page, 1); E.page = Math.max(0, E.page - 1); E.sel = ""; }));
    gone.disabled = d.pages.length < 2;
    const up = hwBtn("▲", () => move(-1), "", "Move it up"), down = hwBtn("▼", () => move(1), "", "Move it down");
    up.disabled = E.page === 0; down.disabled = E.page >= d.pages.length - 1;
    // a page nothing leads to: say so, and offer a key for it on the first page
    const lost = E.page > 0 && !p.tab && !d.pages.some((x) => x !== p && Object.values(x.keys).some((k) => k.do === "page" && k.to === p.id));
    const [cols, rows] = grid(), gap = Array.from({length: cols * rows}, (_, k) => `${k % cols},${Math.floor(k / cols)}`).find((x) => !d.pages[0].keys[x]);
    w.left.replaceChildren(el("div", {class: "hw-h", text: "Pages"}), list, hwBtn("+ Add a page", () => add(false)),
      ...(lost ? [el("div", {class: "field-hint hw-lost", text: `No key opens ${p.name || "this page"} yet. Choose a tab below, or put an "Open a deck page" key on another page.`}),
        gap ? hwBtn(`Put a key for it on ${d.pages[0].name || "the first page"}`, () => D.change(() => { D.data.pages[0].keys[gap] = {do: "page", to: p.id}; })) : null] : []).filter(Boolean),
      el("div", {class: "hw-h", text: "This page"}), el("div", {class: "hw-row"}, el("span", {class: "hw-label", text: "Name:"}), name),
      el("div", {class: "hw-row"}, el("span", {class: "hw-label", text: "Opens with:"}), tab),
      el("div", {class: "hw-btns"}, up, down, hwBtn("Copy", () => add(true)), gone),
      el("label", {class: "checkbox-label hw-follow", title: "Change tab in Fizgig and the deck shows its page for that tab"}, follow, " Follow Fizgig's tabs"));
  };

  // ---- the deck, in the middle
  const deck = el("div", {class: "hw-deck"}), dials = el("div", {class: "hw-dials"}), hint = el("div", {class: "field-hint hw-tip"}), warn = el("div", {class: "hw-warn"});
  const paint = async () => {                               // the server draws the page; only the newest answer counts
    const n = ++E.drawn;
    let r;
    try { r = await hwPost("draw", {setup: D.data, page: page().id, cols: grid()[0], rows: grid()[1], px: 96}); } catch (e) { return; }
    if (n !== E.drawn || E.trying) return;
    deck.querySelectorAll(".hw-key").forEach((b) => {
      const pic = r.keys[b.dataset.k];
      b.style.backgroundImage = pic ? `url(${pic})` : "";
      b.classList.toggle("empty", !pic);
    });
  };
  const drawDeck = () => {
    const [cols, rows] = grid(), ks = page().keys, had = deck.contains(document.activeElement);
    deck.style.setProperty("--cols", cols); deck.style.setProperty("--rows", rows);
    const old = Object.fromEntries([...deck.querySelectorAll(".hw-key")].map((b) => [b.dataset.pos, b.style.backgroundImage]));
    deck.replaceChildren(...Array.from({length: cols * rows}, (_, k) => {
      const pos = `${k % cols},${Math.floor(k / cols)}`, e = ks[pos], a = e && byKey[e.do];
      const b = el("button", {type: "button", class: "hw-key" + (e ? "" : " empty") + (pos === E.sel ? " on" : ""), "data-k": k, "data-pos": pos,
        draggable: e ? "true" : null, title: a ? a.label : "Empty: click to choose what it does",
        "aria-label": `Column ${k % cols + 1}, row ${Math.floor(k / cols) + 1}: ${a ? a.label : "empty"}`,
        onclick: () => { E.sel = pos; E.dial = -1; redraw(); },
        ondragstart: (ev) => { ev.dataTransfer.setData("text/plain", "key:" + pos); ev.dataTransfer.effectAllowed = "copyMove"; },
        ondragover: (ev) => { ev.preventDefault(); b.classList.add("over"); }, ondragleave: () => b.classList.remove("over"),
        ondrop: (ev) => { ev.preventDefault(); drop(pos, ev.dataTransfer.getData("text/plain"), ev.ctrlKey); }});
      if (e && old[pos]) b.style.backgroundImage = old[pos];
      return b;
    }));
    if (had) deck.querySelector(".hw-key.on")?.focus();         // the keyboard stays where it was
    paint(); drawDials();
    const same = grid()[0] === dev.cols && grid()[1] === dev.rows;
    warn.replaceChildren(...(same ? [] : [el("span", {text: `This setup was made for ${grid()[0]} × ${grid()[1]} keys, and your deck has ${dev.cols} × ${dev.rows}. ` +
      (grid()[0] <= dev.cols && grid()[1] <= dev.rows ? "It fits, with keys left empty." : "Fizgig spreads it over more pages.")}),
      hwBtn("Make a version for my deck", async () => {
        const r = await hwPost("fit", {setup: D.data, cols: dev.cols, rows: dev.rows});
        r.setup.name = (D.data.name + " " + dev.cols + "x" + dev.rows).slice(0, 60);
        reopen((await hwPost("save", {what: "deck", key: "", data: r.setup})).key);
      })]));
  };
  // a page with no dials of its own has the first page's on the deck, so that is what shows here. Choosing one makes the
  // page its own set, the others kept
  const ownDials = () => (page().dials || []).some((e) => e && e.do);
  const dialSet = () => (ownDials() ? page().dials : D.data.pages[0].dials) || [];
  const drawDials = () => {
    const from = E.page > 0 && !ownDials() ? `The same as on ${D.data.pages[0].name || "the first page"}` : "";
    dials.replaceChildren(...Array.from({length: dev.dials ? Math.max(dev.dials, dialSet().length) : 0}, (_, i) => {
      const e = dialSet()[i], a = e && dialBy[e.do];
      return el("button", {type: "button", class: "hw-dial" + (i === E.dial ? " on" : ""), title: from, onclick: () => { E.dial = i; E.sel = ""; redraw(); }},
        el("i"), el("span", {text: a ? e.label || a.label : "Nothing"}));
    }));
  };
  const setDial = (fn, soft) => D.change(() => {
    const ds = page().dials = ownDials() ? page().dials : hwCopy(dialSet());
    while (ds.length <= E.dial) ds.push({});
    ds[E.dial] = fn(ds[E.dial] || {});
  }, soft && soft + "d" + E.dial);
  const drop = (pos, from, copy) => {
    if (from.startsWith("new:") && byKey[from.slice(4)]) { E.sel = pos; return assign(byKey[from.slice(4)], pos); }
    const src = from.startsWith("key:") ? from.slice(4) : "";
    if (!src || src === pos || !page().keys[src]) return;
    E.sel = pos;
    D.change(() => {
      const ks = page().keys, a = ks[src], b = ks[pos];
      ks[pos] = copy ? hwCopy(a) : a;
      if (!copy) { if (b) ks[src] = b; else delete ks[src]; }
    });
  };
  const defaults = (a) => {
    const e = {do: a.key};
    for (const o of a.options) if (o.kind === "page") e[o.key] = (D.data.pages.find((p, i) => i !== E.page) || D.data.pages[0]).id; else e[o.key] = o.default;
    return e;
  };
  const assign = (a, pos) => {
    const e = defaults(a), has = Object.values(page().keys);
    if (e.n && a.key !== "more_sliders") while (e.n < 24 && has.some((x) => x.do === a.key && (x.n || 1) === e.n)) e.n++;   // the next prompt / slider not on this page yet
    D.change(() => { page().keys[pos] = e; });
  };

  // ---- the picked key, on the right
  let pal = null;
  const drawRight = () => {
    if (E.dial >= 0) {
      const e = dialSet()[E.dial], a = e && dialBy[e.do];
      pal = hwPalette(cat.dials, ["Dials"], () => e && e.do, (x) => setDial(() => ({do: x.key, ...Object.fromEntries(x.options.map((o) => [o.key, o.default]))})));
      w.right.replaceChildren(...[el("div", {class: "hw-h"}, el("span", {text: `Dial ${E.dial + 1}`}), a ? hwBtn("Clear", () => setDial(() => ({}))) : null),
        E.page > 0 && !ownDials() ? el("div", {class: "field-hint", text: `This page has the same dials as ${D.data.pages[0].name || "the first page"} until you change one here.`}) : null,
        a ? el("div", {class: "field-hint", text: a.hint + "."}) : null,
        a ? hwEntryForm(cat, a, e, (fn, soft) => setDial((x) => { fn(x); return x; }, soft), {pages: [], dial: true}) : null, pal.node].filter(Boolean));
      return;
    }
    if (!E.sel) {
      w.right.replaceChildren(el("div", {class: "hw-h", text: "Pick a key"}), el("div", {class: "field-hint", text: "Click a key to choose what it does. " +
        "Drag one key onto another to swap them (with Ctrl: a copy)."}));
      return;
    }
    const pos = E.sel, e = page().keys[pos], a = e && byKey[e.do];
    pal = hwPalette(cat.actions, cat.groups, () => e && e.do, (x) => assign(x, pos));
    const pages = D.data.pages.map((p) => [p.id, p.name || p.id]);
    w.right.replaceChildren(...[el("div", {class: "hw-h"}, el("span", {text: a ? a.label : "An empty key"}),
      e ? hwBtn("Clear", () => setKey(pos, (x) => { delete x.do; })) : null),
    a ? el("div", {class: "field-hint", text: a.hint + "."}) : e ? el("div", {class: "field-hint hw-bad", text: `This Fizgig has nothing called "${e.do}". Pick something else.`}) : null,
    a ? hwEntryForm(cat, a, e, (fn, soft) => setKey(pos, fn, soft), {pages, hold: true}) : null,
    el("div", {class: "hw-h hw-h2", text: a ? "Or make it something else" : "What should it do?"}), pal.node].filter(Boolean));
  };

  const redraw = (soft) => {
    E.page = Math.max(0, Math.min(E.page, D.data.pages.length - 1));
    if (E.trying && !soft) return endTry();            // an edit, or another page picked: back to editing
    if (soft) { paint(); drawDials(); const b = w.left.querySelector(".hw-page.on b"); if (b) b.textContent = page().name; return; }   // typing: the boxes keep their cursor
    D.soft = null;                                     // something else picked: typing after it is an undo step of its own
    drawLeft(); drawDeck(); drawRight(); files.sync();
  };

  // ---- Try it: the setup on a pretend deck, run by the real deck code with a made-up run
  const endTry = () => {
    if (!E.trying) return;
    E.trying.stop(); E.trying = null;
    tryBtn.textContent = "Try it"; deck.classList.remove("trying");
    if (E.alive) redraw();
  };
  const startTry = async () => {
    const [cols, rows] = [dev.cols, dev.rows];
    if (E.starting) return;
    E.starting = true;
    let r;
    try { r = await hwPost("web", {op: "open", try: true, setup: D.data, page: page().id, cols, rows, px: 96}); } catch (e) { w.said.textContent = e.message; return; } finally { E.starting = false; }
    if (!E.alive) return void hwPost("web", {op: "close", sid: r.sid}).catch(() => {});
    E.sel = ""; E.dial = -1; drawRight();
    E.trying = hwWebDeck(deck, r.sid, cols, rows);
    deck.classList.add("trying");
    tryBtn.textContent = "Stop trying"; hint.textContent = "Press the keys: this is a made-up run, so nothing real happens.";
  };
  const tryBtn = hwBtn("Try it", () => (E.trying ? endTry() : startTry()), "", "Press the keys here with a made-up run: nothing real happens");

  const reopen = async (k) => {
    endTry();
    await D.save();
    if (D.dirty) return;                               // it couldn't be saved: it stays open, and says so
    await hwRefresh();
    const s = await load(k);
    await hwPost("device", {what: "decks", key: dev.key, setup: k});
    E.page = 0; E.sel = ""; E.dial = -1;
    D.open(k, s, isOwn(k)); redraw();
  };
  D = hwDoc("deck", dev, startKey, first, isOwn(startKey), w, redraw);
  const files = hwFileTools("deck", D, w, reopen);
  D.saved = () => files.sync();
  w.tools.append(tryBtn, ...files.nodes);
  w.mid.append(warn, deck, dials, hint);

  // the real deck: it shows the page being edited, and a press on it picks that key here
  (async () => {
    while (E.alive) {
      if (!E.trying) {
        const [c, r] = E.sel ? E.sel.split(",").map(Number) : [-1, 0], same = grid()[0] === dev.cols && grid()[1] === dev.rows;
        const live = await hwPost("editing", {device: dev.key, key: D.key, page: page().id, sel: same && E.sel ? c + r * dev.cols : -1}).catch(() => null);
        if (live && E.alive && !E.trying) {
          hint.textContent = live.decks && same ? "Your deck shows this page as you change it. Press a key on it to pick that key here." :
            "Click a key to choose what it does. Drag one onto another to swap them.";
          const [n, k] = live.pressed || [0, -1];
          if (E.seen !== null && n > E.seen && k >= 0 && same) { E.sel = `${k % dev.cols},${Math.floor(k / dev.cols)}`; E.dial = -1; redraw(); }
          E.seen = n;
        }
      }
      await new Promise((ok) => setTimeout(ok, 450));
    }
  })();
  w.keydown = (ev) => {
    const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(ev.target.tagName) && ev.target.type !== "checkbox";
    const mod = ev.ctrlKey || ev.metaKey, k = ev.key.toLowerCase();
    if (ev.key === "Escape") { ev.preventDefault(); return E.trying ? endTry() : typing ? ev.target.blur() : w.close(); }
    if (E.trying || typing) return;
    if (mod && k === "z") { ev.preventDefault(); return ev.shiftKey ? D.redo() : D.undo(); }
    if (mod && k === "y") { ev.preventDefault(); return D.redo(); }
    if (!E.sel) return;
    const cur = page().keys[E.sel], [c, r] = E.sel.split(",").map(Number), [cols, rows] = grid();
    if (mod && k === "c" && cur) { E.clip = hwCopy(cur); w.said.textContent = "Copied"; } else if (mod && k === "x" && cur) { E.clip = hwCopy(cur); setKey(E.sel, (x) => { delete x.do; }); } else if (mod && k === "v" && E.clip) { const x = hwCopy(E.clip); D.change(() => { page().keys[E.sel] = x; }); } else if ((ev.key === "Delete" || ev.key === "Backspace") && cur) { ev.preventDefault(); setKey(E.sel, (x) => { delete x.do; }); } else if (ev.key.startsWith("Arrow") && !mod) {
      ev.preventDefault();
      const [dx, dy] = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[ev.key];
      E.sel = `${(c + dx + cols) % cols},${(r + dy + rows) % rows}`; redraw();
      deck.querySelector(".hw-key.on")?.focus();
    }
  };
  document.addEventListener("keydown", w.keydown);
  redraw();
}

// a deck run by the server, drawn in `host` (the editor's Try it; static/deck.html has its own copy of the idea)
function hwWebDeck(host, sid, cols, rows) {
  let v = 0, on = true;
  host.style.setProperty("--cols", cols); host.style.setProperty("--rows", rows);
  host.replaceChildren(...Array.from({length: cols * rows}, (_, k) => {
    const b = el("button", {type: "button", class: "hw-key", "data-k": k, "aria-label": "Key " + (k + 1)});
    let beat = 0, last = Promise.resolve(), busy = 0;         // one after another; "held" keeps a held key down
    const send = (m) => { busy++; last = last.then(() => hwPost("web", {sid, k, ...m})).catch(() => {}).finally(() => busy--); };
    b.addEventListener("pointerdown", (e) => {
      if (beat) return;
      b.setPointerCapture(e.pointerId); send({op: "press", down: true});
      beat = setInterval(() => { if (!busy) send({op: "held"}); }, 150);
    });
    for (const n of ["pointerup", "pointercancel"]) b.addEventListener(n, () => { if (beat) { clearInterval(beat); beat = 0; send({op: "press", down: false}); } });
    return b;
  }));
  (async () => {
    while (on) {
      let r;
      try { r = await api(`/api/hardware/web?sid=${sid}&v=${v}`); } catch (e) { break; }
      if (!on) break;
      v = r.v;
      for (const [k, pic] of Object.entries(r.keys)) host.children[k].style.backgroundImage = `url(${pic})`;
    }
  })();
  return {stop: () => { on = false; hwPost("web", {op: "close", sid}).catch(() => {}); }};
}

// ======== the status screen's editor ============================================================================
async function hwScreenEditor(dev, startKey) {
  const cat = await hwCatalogue(), cards = cat.cards.map((c) => ({...c, group: "Cards", options: []})), keys = cat.actions.filter((a) => a.screen);
  const cardBy = Object.fromEntries(cards.map((c) => [c.key, c])), keyBy = Object.fromEntries(keys.map((a) => [a.key, a]));
  const E = {sel: -1, alive: true, drawn: 0};
  let D;
  const W = 1280, H = Math.round(1280 * dev.height / dev.width);
  const isOwn = (k) => (HW.status.layouts.find((s) => s.key === k) || {own: true}).own;
  const w = hwWindow("Customise your status screen", () => { E.alive = false; hwLater(); });
  const load = async (k) => (await api(`/api/hardware/layout?key=${encodeURIComponent(k)}&width=${dev.width}&height=${dev.height}`)).layout;
  let first;
  try { first = await load(startKey); } catch (e) { startKey = ""; first = await load(""); }
  if (!E.alive) return;                                 // closed while it loaded
  const items = () => D.data.controls, info = (c) => (c.do ? keyBy[c.do] : cardBy[c.control]);
  const free = (at, but) => at[0] >= 0 && at[1] >= 0 && at[2] > 0 && at[3] > 0 && at[0] + at[2] <= D.data.grid[0] && at[1] + at[3] <= D.data.grid[1] &&
    !items().some((c, i) => i !== but && c.at[0] < at[0] + at[2] && at[0] < c.at[0] + c.at[2] && c.at[1] < at[1] + at[3] && at[1] < c.at[1] + c.at[3]);

  const screen = el("div", {class: "hw-screen", style: `aspect-ratio:${dev.width}/${dev.height};--ar:${dev.width / dev.height}`}), hint = el("div", {class: "field-hint hw-tip"});
  const place = (b, at) => { const [gw, gh] = D.data.grid; Object.assign(b.style, {left: `${at[0] / gw * 100}%`, top: `${at[1] / gh * 100}%`, width: `${at[2] / gw * 100}%`, height: `${at[3] / gh * 100}%`}); };
  const paint = async () => {
    const n = ++E.drawn;
    let r;
    try { r = await hwPost("draw", {what: "screen", layout: D.data, width: W, height: H}); } catch (e) { return; }
    if (n !== E.drawn) return;
    [...screen.children].forEach((b, i) => { if (r.items[i]) b.style.backgroundImage = `url(${r.items[i]})`; });
  };
  const choose = (i) => {
    if (E.sel === i) return;
    E.sel = i; D.soft = null;
    [...screen.children].forEach((x, n) => x.classList.toggle("on", n === i));
    drawRight();
  };
  // drag an item to move it, its corner to size it; it only settles where there is room
  const grab = (ev, i, b, sizing) => {
    if (ev.button) return;
    ev.preventDefault(); ev.stopPropagation();
    choose(i);
    const box = screen.getBoundingClientRect(), [gw, gh] = D.data.grid, from = [...items()[i].at], x0 = ev.clientX, y0 = ev.clientY;
    let good = from;
    b.setPointerCapture(ev.pointerId);
    const move = (e) => {
      const dx = Math.round((e.clientX - x0) / box.width * gw), dy = Math.round((e.clientY - y0) / box.height * gh);
      const at = sizing ? [from[0], from[1], Math.max(1, Math.min(gw - from[0], from[2] + dx)), Math.max(1, Math.min(gh - from[1], from[3] + dy))] :
        [Math.max(0, Math.min(gw - from[2], from[0] + dx)), Math.max(0, Math.min(gh - from[3], from[1] + dy)), from[2], from[3]];
      const ok = free(at, i);
      b.classList.toggle("clash", !ok);
      if (ok) good = at;
      place(b, at);
    };
    const up = () => {
      b.removeEventListener("pointermove", move);
      b.classList.remove("clash");
      place(b, good);
      if (String(good) !== String(from)) D.change(() => { items()[i].at = good; });
    };
    b.addEventListener("pointermove", move);
    b.addEventListener("pointerup", up, {once: true}); b.addEventListener("pointercancel", up, {once: true});
  };
  const drawScreen = () => {
    const [gw, gh] = D.data.grid, old = [...screen.children].map((b) => b.style.backgroundImage), had = screen.contains(document.activeElement);
    screen.style.setProperty("--gw", gw); screen.style.setProperty("--gh", gh);
    screen.replaceChildren(...items().map((c, i) => {
      const a = info(c), b = el("div", {class: "hw-tile" + (i === E.sel ? " on" : ""), title: a ? a.label : "", tabindex: "0", onfocus: () => choose(i), onpointerdown: (e) => grab(e, i, b, false)});
      b.append(el("i", {class: "hw-corner", title: "Drag to size it", onpointerdown: (e) => grab(e, i, b, true)}));
      if (old.length === items().length) b.style.backgroundImage = old[i];
      place(b, c.at);
      return b;
    }));
    if (had) (screen.children[E.sel] || w.win).focus();        // the keyboard stays where it was
    hint.textContent = items().length ? "Drag a card to move it, its corner to size it. The screen changes as you do." : "Pick something on the right to put it here.";
    paint();
  };
  // a new one goes in the first gap it fits, smaller if it has to
  const put = (a, isCard) => {
    const [gw, gh] = D.data.grid, size = isCard ? a.size : [2, 2];
    let tw = Math.max(1, Math.round(size[0] * gw / 16)), th = Math.max(1, Math.round(size[1] * gh / 9)), at = null;
    if (!isCard && gh > gw) tw = th = Math.max(1, Math.round(gw / 3));
    while (!at) {
      for (let y = 0; y + th <= gh && !at; y++) for (let x = 0; x + tw <= gw && !at; x++) if (free([x, y, tw, th], -1)) at = [x, y, tw, th];
      if (at || (tw === 1 && th === 1)) break;
      if (tw >= th) tw--; else th--;
    }
    if (!at) { hint.textContent = "There's no room left: make something smaller or remove it first."; return; }
    const e = isCard ? {control: a.key, at} : {do: a.key, ...Object.fromEntries(a.options.map((o) => [o.key, o.default])), at};
    E.sel = items().length;
    D.change(() => { items().push(e); });
  };
  const drawRight = () => {
    const c = items()[E.sel], a = c && info(c), out = [];
    if (a) {
      out.push(el("div", {class: "hw-h"}, el("span", {text: a.label}), hwBtn("Remove", () => { const i = E.sel; E.sel = -1; D.change(() => { items().splice(i, 1); }); })),
        el("div", {class: "field-hint", text: a.hint + "."}),
        hwEntryForm(cat, a, c, (fn, soft) => D.change(() => fn(items()[E.sel]), soft && soft + E.sel), {pages: [], card: !c.do, words: c.do ? "label" : "title",
          hold: !!c.do, noWords: a.plain && a.key !== "preview", noColour: a.plain}));
    }
    out.push(el("div", {class: "hw-h" + (a ? " hw-h2" : ""), text: "Add"}),
      hwPalette([...cards, ...keys], ["Cards", ...cat.groups.filter((g) => keys.some((k) => k.group === g))], () => "", (x) => put(x, x.group === "Cards")).node);
    w.right.replaceChildren(...out);
  };
  const drawLeft = () => {
    const [gw, gh] = D.data.grid, scale = (up) => D.change((d) => {
      d.grid = up ? [gw * 2, gh * 2] : [gw / 2, gh / 2];
      for (const c of d.controls) c.at = c.at.map((n) => (up ? n * 2 : n / 2));
    });
    const finer = hwBtn("Finer grid", () => scale(true), "", "Smaller steps to move and size by"), coarser = hwBtn("Coarser grid", () => scale(false));
    finer.disabled = Math.max(gw, gh) * 2 > 64;
    coarser.disabled = gw % 2 || gh % 2 || items().some((c) => c.at.some((n) => n % 2));
    if (coarser.disabled) coarser.title = "Something here sits on the finer grid's lines";
    w.left.replaceChildren(el("div", {class: "hw-h", text: "Start from"}),
      el("div", {class: "hw-pages"}, ...HW.status.layouts.map((l) => el("button", {type: "button", class: "hw-page" + (l.key === D.key ? " on" : ""), title: l.for,
        onclick: () => reopen(l.key)}, el("b", {text: l.name}), el("small", {text: l.problem || (l.own ? "Fizgig's own" : "Yours")})))),
      el("div", {class: "hw-h", text: `Grid: ${gw} × ${gh}`}), el("div", {class: "hw-btns"}, finer, coarser),
      hwBtn("Clear the screen", () => { E.sel = -1; D.change((d) => { d.controls = []; }); }));
  };
  const redraw = (soft) => { if (soft) return void paint(); if (E.sel >= items().length) E.sel = -1; D.soft = null; drawLeft(); drawScreen(); drawRight(); files.sync(); };
  const reopen = async (k) => {
    await D.save();
    if (D.dirty) return;                                     // it couldn't be saved: it stays open, and says so
    await hwPost("device", {what: "screens", key: dev.key, layout: k});
    await hwRefresh();
    const l = await load(k);
    E.sel = -1; D.open(k || (dev.width >= dev.height ? "status_wide" : "status_tall"), l, isOwn(k)); redraw();
  };
  D = hwDoc("screen", dev, startKey, first, isOwn(startKey), w, redraw);
  const files = hwFileTools("screen", D, w, reopen);
  D.saved = () => { drawLeft(); files.sync(); };
  w.tools.append(...files.nodes);
  screen.addEventListener("pointerdown", () => { if (E.sel >= 0) { E.sel = -1; redraw(); } });
  w.mid.append(screen, hint);
  w.keydown = (ev) => {
    const typing = /^(INPUT|SELECT|TEXTAREA)$/.test(ev.target.tagName) && ev.target.type !== "checkbox", mod = ev.ctrlKey || ev.metaKey, k = ev.key.toLowerCase();
    if (ev.key === "Escape") { ev.preventDefault(); return typing ? ev.target.blur() : w.close(); }
    if (typing) return;
    if (mod && k === "z") { ev.preventDefault(); return ev.shiftKey ? D.redo() : D.undo(); }
    if (mod && k === "y") { ev.preventDefault(); return D.redo(); }
    if (E.sel < 0) return;
    if (ev.key === "Delete" || ev.key === "Backspace") { ev.preventDefault(); const i = E.sel; E.sel = -1; return D.change(() => { items().splice(i, 1); }); }
    if (ev.key.startsWith("Arrow")) {                        // arrows move it a cell; with Shift they size it
      ev.preventDefault();
      const [dx, dy] = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[ev.key], at = [...items()[E.sel].at], o = ev.shiftKey ? 2 : 0;
      at[o] += dx; at[o + 1] += dy;
      if (free(at, E.sel)) { D.change(() => { items()[E.sel].at = at; }, "nudge" + E.sel); drawLeft(); drawScreen(); }
    }
  };
  document.addEventListener("keydown", w.keydown);
  redraw();
}
