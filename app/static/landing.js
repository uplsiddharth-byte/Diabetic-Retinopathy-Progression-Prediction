// Draw the eyeball's veins once, then let the iris follow the pointer.
(() => {
  // seeded random so the veins look the same on every visit
  let s = 7;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);

  const NS = "http://www.w3.org/2000/svg";
  const svg = document.getElementById("veins");
  const C = 100, RIM = 100, STOP = 50; // viewBox 0..200; veins stop at the iris edge

  function grow(x, y, angle, width, depth) {
    let d = `M${x.toFixed(1)} ${y.toFixed(1)}`;
    for (let i = 0; i < 40; i++) {
      const toC = Math.atan2(C - y, C - x);
      angle += (toC - angle) * 0.08 + (rnd() - 0.5) * 0.7; // drift inward, wander a little
      const step = 3 + rnd() * 3;
      x += Math.cos(angle) * step; y += Math.sin(angle) * step;
      d += ` L${x.toFixed(1)} ${y.toFixed(1)}`;
      if (Math.hypot(x - C, y - C) < STOP + 6 + rnd() * 26) break;
      if (depth < 2 && rnd() < 0.07) grow(x, y, angle + (rnd() < 0.5 ? -1 : 1) * (0.5 + rnd() * 0.6), width * 0.55, depth + 1);
    }
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", d);
    p.setAttribute("fill", "none");
    p.setAttribute("stroke", "#b8323a");
    p.setAttribute("stroke-width", width.toFixed(2));
    p.setAttribute("stroke-linecap", "round");
    p.setAttribute("opacity", (0.25 + width * 0.3).toFixed(2));
    svg.appendChild(p);
  }
  for (let i = 0; i < 14; i++) {
    const a = rnd() * Math.PI * 2;
    grow(C + Math.cos(a) * RIM * 1.05, C + Math.sin(a) * RIM * 1.05, a + Math.PI, 0.5 + rnd() * 0.7, 0);
  }

  const eye = document.getElementById("eye");
  const iris = document.getElementById("iris");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fine = matchMedia("(pointer: fine)").matches;

  function look(dx, dy) { // dx, dy in -1..1: where the eye points
    const m = Math.min(1, Math.hypot(dx, dy)), a = Math.atan2(dy, dx), r = eye.clientWidth * 0.2;
    // move toward the target and squash along that direction, as a turning sphere would
    iris.style.transform = `translate(${dx * r}px, ${dy * r}px) rotate(${a}rad) scaleX(${1 - 0.22 * m}) rotate(${-a}rad)`;
    svg.style.transform = `translate(${dx * r * 0.45}px, ${dy * r * 0.45}px)`;
  }

  if (still) return;
  // opening glance: start looking down-left, then turn to the visitor
  look(-0.7, 0.5);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    iris.classList.add("glance");
    look(0, 0);
    setTimeout(() => iris.classList.remove("glance"), 1000);
  }));

  if (!fine) return;
  let raf = 0;
  addEventListener("pointermove", (e) => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => {
      const b = eye.getBoundingClientRect();
      const dx = (e.clientX - (b.left + b.width / 2)) / innerWidth * 2;
      const dy = (e.clientY - (b.top + b.height / 2)) / innerHeight * 2;
      const m = Math.hypot(dx, dy), k = m > 1 ? 1 / m : 1;
      look(dx * k, dy * k);
    });
  });
})();
