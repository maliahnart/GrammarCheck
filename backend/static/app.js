const $ = (id) => document.getElementById(id);

const SAMPLES = {
  vnu: "Calhoun đã đổi tdên VNU thành Học viện Khoa học Tự nhiên năm 2007. Hệ thống NLP sử dụng API chuẩn REST qua giao thức HTTP và định dạng JSON.",
  grammar: "vì trời mưa nhưng nên các những sinh viên đã đã đến lớp muộn , làm ảnh hưởng bài giảng..",
  chat: "hôm nay mik ko đi hoc đc vs mn rùi, buồn ghê á huhu :))",
  spelling: "kinh tế viet nam dang phat trien nhanh trong nhung nam gan day ở thành phố hồ chí minh",
};

let lastResult = null;
let selectedIds = new Set();
let activeFilter = "all";

function applyEdits(text, edits, selected) {
  const points = Array.from(text);
  let cursor = 0;
  const out = [];
  for (const edit of [...edits].sort((a, b) => a.start - b.start || a.end - b.end)) {
    if (!selected.has(edit.id)) continue;
    if (edit.start < cursor || points.slice(edit.start, edit.end).join("") !== edit.source) {
      continue;
    }
    out.push(points.slice(cursor, edit.start).join(""), edit.replacement);
    cursor = edit.end;
  }
  return out.join("") + points.slice(cursor).join("");
}

function renderInlineDiff() {
  const wrap = $("inline-diff");
  wrap.replaceChildren();
  const points = Array.from(lastResult.input);
  let cursor = 0;
  const sorted = [...lastResult.edits].sort((a, b) => a.start - b.start || a.end - b.end);
  for (const edit of sorted) {
    if (edit.start > cursor) {
      wrap.append(document.createTextNode(points.slice(cursor, edit.start).join("")));
    }
    if (selectedIds.has(edit.id)) {
      if (edit.source) {
        const del = document.createElement("span");
        del.className = "tok-del";
        del.textContent = edit.source;
        wrap.append(del);
      }
      if (edit.replacement) {
        const ins = document.createElement("span");
        ins.className = "tok-ins";
        ins.textContent = edit.replacement;
        wrap.append(ins);
      }
    } else {
      const sug = document.createElement("span");
      sug.className = "tok-sug";
      sug.title = edit.reason || edit.explanation;
      sug.textContent = edit.source || "∅";
      wrap.append(sug);
    }
    cursor = Math.max(cursor, edit.end);
  }
  if (cursor < points.length) {
    wrap.append(document.createTextNode(points.slice(cursor).join("")));
  }
}

function renderEditsList() {
  const list = $("edits-list");
  list.replaceChildren();
  if (!lastResult) return;

  const filtered = lastResult.edits.filter((e) => {
    const isSelected = selectedIds.has(e.id);
    if (activeFilter === "accepted") return isSelected;
    if (activeFilter === "suggested") return !isSelected;
    return true;
  });

  $("kpi-accepted").textContent = String(lastResult.edits.filter((e) => selectedIds.has(e.id)).length);
  $("kpi-suggested").textContent = String(lastResult.edits.filter((e) => !selectedIds.has(e.id)).length);
  $("kpi-latency").textContent = `${(lastResult.seconds * 1000).toFixed(0)} ms`;

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = lastResult.edits.length
      ? "Không có phép sửa nào trong bộ lọc hiện tại."
      : "Không phát hiện lỗi — câu văn vốn đã sạch và được giữ nguyên.";
    list.append(empty);
    return;
  }

  for (const edit of filtered) {
    const isChecked = selectedIds.has(edit.id);
    const card = document.createElement("article");
    card.className = `edit-card${isChecked ? "" : " rejected"}`;

    const top = document.createElement("div");
    top.className = "edit-top";

    const label = document.createElement("label");
    label.className = "edit-toggle";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = isChecked;
    cb.onchange = () => {
      cb.checked ? selectedIds.add(edit.id) : selectedIds.delete(edit.id);
      updateViews();
    };
    const srcSpan = document.createElement("span");
    srcSpan.className = "src-word";
    srcSpan.textContent = edit.source || "∅";
    const arrow = document.createTextNode(" → ");
    const outSpan = document.createElement("span");
    outSpan.className = "out-word";
    outSpan.textContent = edit.replacement || "(xoá)";
    label.append(cb, srcSpan, arrow, outSpan);

    const badge = document.createElement("span");
    badge.className = `badge badge-${isChecked ? edit.kind : "suggested"}`;
    badge.textContent = isChecked ? edit.explanation : "Chỉ gợi ý";
    top.append(label, badge);
    card.append(top);

    const meta = document.createElement("p");
    meta.className = "edit-meta";
    meta.textContent = edit.reason || `Nhóm: ${edit.kind}`;
    card.append(meta);
    list.append(card);
  }
}

function updateViews() {
  if (!lastResult) return;
  $("final-output").value = applyEdits(lastResult.input, lastResult.edits, selectedIds);
  renderInlineDiff();
  renderEditsList();
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    $("api-status").textContent = `API sẵn sàng · v${data.version || "1.0"}`;
  } catch {
    $("api-status").textContent = "Mất kết nối API";
    $("api-status").classList.add("err");
  }
}

$("source-input").addEventListener("input", () => {
  const len = Array.from($("source-input").value).length;
  $("char-count").textContent = `${len.toLocaleString("vi")} / 30.000 ký tự`;
});

for (const btn of document.querySelectorAll("[data-sample]")) {
  btn.onclick = () => {
    $("source-input").value = SAMPLES[btn.dataset.sample] || "";
    $("source-input").dispatchEvent(new Event("input"));
  };
}

for (const tabBtn of document.querySelectorAll(".tab")) {
  tabBtn.onclick = () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === tabBtn));
    ["studio", "compare", "dataset", "lessons"].forEach((t) => {
      $(`tab-${t}`).hidden = tabBtn.dataset.tab !== t;
    });
    if (tabBtn.dataset.tab === "lessons" && !$("lessons-grid").childElementCount) {
      loadLessons();
    }
  };
}

for (const pill of document.querySelectorAll("[data-filter]")) {
  pill.onclick = () => {
    activeFilter = pill.dataset.filter;
    document.querySelectorAll("[data-filter]").forEach((p) => p.classList.toggle("active", p === pill));
    renderEditsList();
  };
}

$("btn-clear").onclick = () => {
  $("source-input").value = "";
  $("source-input").dispatchEvent(new Event("input"));
  $("preview-wrap").hidden = true;
  $("bulk-actions").hidden = true;
  $("filter-pills").hidden = true;
  lastResult = null;
  $("edits-list").replaceChildren();
};

$("btn-check").onclick = async () => {
  const text = $("source-input").value;
  if (!text.trim()) return;
  const btn = $("btn-check");
  btn.disabled = true;
  btn.textContent = "Đang phân tích…";
  try {
    const terms = $("opt-terms").value.split(",").map((s) => s.trim()).filter(Boolean);
    const res = await fetch("/v1/check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        model: $("model-select").value,
        mode: "document",
        preserve_style: $("opt-preserve").checked,
        normalize_abbrev: $("opt-abbrev").checked,
        protected_terms: terms,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không xử lý được yêu cầu.");
    lastResult = data;
    selectedIds = new Set(data.edits.filter((e) => e.accepted).map((e) => e.id));
    $("preview-wrap").hidden = false;
    $("bulk-actions").hidden = false;
    $("filter-pills").hidden = false;
    updateViews();
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Kiểm tra & Sửa lỗi";
  }
};

$("btn-accept-all").onclick = () => {
  if (!lastResult) return;
  selectedIds = new Set(lastResult.edits.map((e) => e.id));
  updateViews();
};
$("btn-revert-all").onclick = () => {
  if (!lastResult) return;
  selectedIds = new Set();
  updateViews();
};
$("btn-copy").onclick = async () => {
  await navigator.clipboard.writeText($("final-output").value);
  $("btn-copy").textContent = "Đã sao chép ✓";
  setTimeout(() => { $("btn-copy").textContent = "Sao chép kết quả"; }, 1400);
};

$("btn-compare").onclick = async () => {
  const text = $("compare-input").value;
  if (!text.trim()) return;
  const btn = $("btn-compare");
  btn.disabled = true;
  btn.textContent = "Đang chạy 4 mô hình…";
  try {
    const res = await fetch("/v1/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, preserve_style: true, normalize_abbrev: true, protected_terms: [] }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi so sánh.");
    const grid = $("compare-grid");
    grid.replaceChildren();
    for (const item of data.results) {
      const card = document.createElement("article");
      card.className = "card compare-card";
      const h = document.createElement("h3");
      h.textContent = item.label;
      const meta = document.createElement("div");
      meta.className = "muted";
      const acceptedCount = item.edits.filter((e) => e.accepted).length;
      meta.textContent = `${(item.seconds * 1000).toFixed(0)} ms · ${acceptedCount} phép sửa · ${item.edits.length - acceptedCount} gợi ý`;
      const box = document.createElement("div");
      box.className = "compare-out";
      box.textContent = item.output;
      card.append(h, meta, box);
      grid.append(card);
    }
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Chạy so sánh 4 mô hình";
  }
};

$("btn-clean-ds").onclick = async () => {
  const file = $("ds-file").files[0];
  const status = $("ds-status");
  if (!file) { status.textContent = "Hãy chọn tệp CSV hoặc JSONL."; status.className = "status-msg err"; return; }
  const form = new FormData();
  form.append("file", file);
  form.append("column", $("ds-column").value || "text");
  form.append("model", $("ds-model").value);
  form.append("preserve_style", "true");
  form.append("normalize_abbrev", "false");
  status.className = "status-msg";
  status.textContent = "Đang chuẩn hoá dữ liệu…";
  try {
    const res = await fetch("/v1/datasets/clean", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Không xử lý được tệp.");
    const url = URL.createObjectURL(new Blob([data.content], { type: data.content_type + ";charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url; a.download = data.filename; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = `Hoàn tất: ${data.rows} bản ghi (${data.changed_rows} bản ghi thay đổi).`;
  } catch (err) {
    status.className = "status-msg err";
    status.textContent = err.message;
  }
};

async function loadLessons() {
  const res = await fetch("/v1/lessons");
  const data = await res.json();
  const grid = $("lessons-grid");
  grid.replaceChildren();
  for (const lesson of data.lessons) {
    const card = document.createElement("article");
    card.className = "lesson-card";
    const cat = document.createElement("div");
    cat.className = "eyebrow";
    cat.textContent = lesson.category;
    const title = document.createElement("h3");
    title.textContent = lesson.title;
    const exp = document.createElement("p");
    exp.textContent = lesson.explanation;
    card.append(cat, title, exp);
    for (const ex of lesson.examples) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "• " + ex;
      card.append(p);
    }
    const q = document.createElement("strong");
    q.textContent = lesson.question;
    card.append(q);
    const fb = document.createElement("p");
    fb.className = "status-msg";
    lesson.choices.forEach((choice, idx) => {
      const b = document.createElement("button");
      b.className = "choice-btn";
      b.textContent = choice;
      b.onclick = () => {
        fb.className = idx === lesson.answer ? "status-msg" : "status-msg err";
        fb.textContent = (idx === lesson.answer ? "Chính xác! " : "Chưa đúng. ") + lesson.feedback;
      };
      card.append(b);
    });
    card.append(fb);
    grid.append(card);
  }
}
$("btn-reload-lessons").onclick = loadLessons;

checkHealth();
