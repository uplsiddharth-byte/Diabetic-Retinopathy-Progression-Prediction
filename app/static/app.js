const $ = (id) => document.getElementById(id);
const MAX = 10 * 1024 * 1024;
let file = null, images = null, sensitivity = null;

function show(state) {
  $("empty").hidden = state !== "empty";
  $("loading").hidden = state !== "loading";
  $("result").hidden = state !== "result";
}

function pick(f) {
  $("error").textContent = "";
  if (!f) return;
  if (!/^image\/(jpeg|png)$/.test(f.type)) { $("error").textContent = "Please choose a JPG or PNG image."; return; }
  if (f.size > MAX) { $("error").textContent = "That image is larger than 10 MB."; return; }
  file = f;
  const img = $("preview");
  img.src = URL.createObjectURL(f);
  img.alt = "Preview of " + f.name;
  img.hidden = false;
  $("drop-text").hidden = true;
  $("analyse").disabled = false;
  $("analyse").hidden = false;
  $("again").hidden = true;
  show("empty");
}

$("again").addEventListener("click", () => {
  file = null;
  $("file").value = ""; // so picking the same file again still fires "change"
  $("preview").hidden = true;
  $("drop-text").hidden = false;
  $("error").textContent = "";
  $("analyse").disabled = true;
  $("analyse").hidden = false;
  $("again").hidden = true;
  show("empty");
  $("file").click();
});

$("file").addEventListener("change", (e) => pick(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => pick(e.dataTransfer.files[0]));

$("analyse").addEventListener("click", async () => {
  if (!file) return;
  $("analyse").disabled = true;
  $("error").textContent = "";
  show("loading");
  try {
    const body = new FormData();
    body.append("file", file);
    const res = await fetch("/api/predict", { method: "POST", body });
    const data = await res.json().catch(() => ({}));  // a crash replies with plain text, not JSON
    if (!res.ok) throw new Error(data.detail || "Something went wrong.");
    render(data);
  } catch (err) {
    $("error").textContent = err.message;
    show("empty");
  } finally {
    $("analyse").disabled = false;
  }
});

function render(d) {
  const v = $("verdict");
  v.className = "verdict " + (d.has_dr ? "dr" : "ok");
  v.textContent = d.has_dr ? "⚠ Signs of diabetic retinopathy" : "✓ No DR detected by this model";
  $("miss").hidden = d.has_dr || sensitivity === null;
  if (sensitivity !== null) $("miss").textContent =
    `This model misses about ${Math.round(100 - sensitivity * 100)} in 100 DR cases on test photos, so this is not an all-clear.`;
  $("grade").textContent = `Grade ${d.grade} of 5 · ${d.grade_name}`;
  $("conf").textContent = `Probability of any DR: ${Math.round(d.dr_probability * 100)}%`;
  $("bars").innerHTML = d.probabilities.map((p, i) => {
    const pct = Math.round(p * 100);
    return `<li class="${i + 1 === d.grade ? "best" : ""}">
      <span>${i + 1}. ${d.grade_names[i]}</span>
      <span class="track" role="img" aria-label="${pct}%"><span class="fill" style="width:${pct}%"></span></span>
      <span class="pct">${pct}%</span></li>`;
  }).join("");
  images = { img: "data:image/png;base64," + d.image_png, cam: "data:image/png;base64," + d.gradcam_png };
  view("img");
  show("result");
  $("analyse").hidden = true;
  $("again").hidden = false;
}

function view(which) {
  $("shown").src = images[which];
  $("shown").alt = which === "img" ? "Uploaded fundus photo, cropped" : "Grad-CAM heatmap over the fundus photo";
  for (const [id, w] of [["v-img", "img"], ["v-cam", "cam"]]) {
    $(id).classList.toggle("on", w === which);
    $(id).setAttribute("aria-pressed", String(w === which));
  }
}
$("v-img").addEventListener("click", () => images && view("img"));
$("v-cam").addEventListener("click", () => images && view("cam"));

fetch("/api/model-info").then((r) => r.json()).then((m) => {
  const t = m.test, pct = (x) => Math.round(x * 100) + "%";
  sensitivity = t.dr_sensitivity;
  $("metrics").innerHTML = [
    [pct(t.dr_sensitivity), "of DR eyes flagged (sensitivity)"],
    [pct(t.dr_specificity), "of healthy eyes cleared (specificity)"],
    [pct(t.accuracy), "exact grade correct"],
    [t.quadratic_kappa.toFixed(2), "agreement with graders (weighted kappa)"],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");
  for (const [id, v] of [["n-train", m.split.train], ["p-train", m.split.patients.train], ["n-test", m.split.test], ["p-test", m.split.patients.test]])
    $(id).textContent = v.toLocaleString();
}).catch(() => { $("metrics").textContent = "Model information unavailable."; });
