// Glue: upload box -> portrait-builder.js -> wallpaper.js
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const overlay = $('overlay'), drop = $('drop'), file = $('file');
  const title = $('drop-title'), sub = $('drop-sub');
  const hud = $('hud'), again = $('again'), invertBtn = $('invert'), demo = $('demo');

  const MAX_BYTES = 25 * 1024 * 1024;
  const T_IDLE = title.textContent, S_IDLE = sub.innerHTML;

  let stop = null;       // stops the running scene
  let currentImg = null; // last uploaded image, kept for the Invert toggle
  let inverted = null;   // null = auto

  function setState(state, msg) {
    drop.classList.toggle('busy', state === 'busy');
    drop.classList.toggle('error', state === 'error');
    if (state === 'busy') { title.textContent = 'Turning pixels into characters…'; sub.textContent = msg || 'Finding the face'; }
    else if (state === 'error') { title.textContent = 'Could not use that file'; sub.textContent = msg; }
    else { title.textContent = T_IDLE; sub.innerHTML = S_IDLE; }
  }

  function run(data) {
    if (stop) stop();
    stop = window.startPortrait(data);
    overlay.classList.add('gone');
    hud.hidden = false;
    invertBtn.hidden = !data.generic;
    invertBtn.setAttribute('aria-pressed', String(!!data.inverted));
  }

  function loadImage(src) {
    return new Promise((res, rej) => {
      const img = new Image();
      img.onload = () => res(img);
      img.onerror = () => rej(new Error('The browser could not read this image.'));
      img.src = src;
    });
  }

  async function fromImage(img, invert) {
    setState('busy');
    // let the "busy" state paint before the heavy work starts
    await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 30)));
    const data = await window.buildPortraitData(img, { invert: invert === null ? 'auto' : invert });
    if (!data.cells.length) throw new Error('This image came out empty. Try a brighter photo.');
    run(data);
    setState('idle');
  }

  async function handleFile(f) {
    if (!f) return;
    if (!/^image\//.test(f.type)) return setState('error', 'Please choose an image (JPG, PNG, WebP…).');
    if (f.size > MAX_BYTES) return setState('error', 'That image is over 25 MB.');
    const url = URL.createObjectURL(f);
    try {
      currentImg = await loadImage(url);
      inverted = null;
      await fromImage(currentImg, null);
    } catch (e) {
      console.error(e);
      setState('error', e.message || 'Something went wrong.');
    } finally {
      URL.revokeObjectURL(url);
      file.value = '';
    }
  }

  // click / keyboard
  file.addEventListener('change', () => handleFile(file.files[0]));
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } });

  // drag & drop (anywhere on the page)
  ['dragenter', 'dragover'].forEach((t) => window.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => window.addEventListener(t, (e) => { e.preventDefault(); if (t === 'drop' || e.target === document.documentElement) drop.classList.remove('over'); }));
  window.addEventListener('drop', (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f);
  });

  // paste an image from the clipboard
  window.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData ? e.clipboardData.items : [])].find((i) => i.type.startsWith('image/'));
    if (item) handleFile(item.getAsFile());
  });

  // HUD
  again.addEventListener('click', () => {
    overlay.classList.remove('gone');
    setState('idle');
    drop.focus();
  });
  invertBtn.addEventListener('click', async () => {
    if (!currentImg) return;
    inverted = !(invertBtn.getAttribute('aria-pressed') === 'true');
    try { await fromImage(currentImg, inverted); overlay.classList.add('gone'); }
    catch (e) { console.error(e); }
  });

  // Demo portrait
  demo.addEventListener('click', async () => {
    try {
      setState('busy', 'Loading portrait');
      currentImg = await loadImage('assets/demo-portrait.png');
      inverted = null;
      await fromImage(currentImg, null);
    } catch (e) {
      console.error(e);
      setState('error', e.message || 'Could not load the demo portrait.');
    }
  });
})();
