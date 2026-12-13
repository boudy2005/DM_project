// Flow the blocks into A4 pages. A heading stays with what follows it, a paragraph may run over to the
// next page, and a figure or table that does not fit moves on while the text after it fills the gap.
addEventListener('load', () => {
  const flow = document.getElementById('flow');
  const queue = [...flow.children];
  const { short, long, course } = flow.dataset;
  let sheet, floats = [];

  const newPage = () => {
    const page = document.createElement('section');
    const first = !document.querySelector('.page');
    page.className = first ? 'page first' : 'page';
    page.innerHTML = (first ? '' : `<div class="head"><b>${short}</b><span>${long}</span></div>`)
      + `<div class="sheet"></div><div class="foot"><span>${course}</span><b></b></div>`;
    document.body.appendChild(page);
    sheet = page.querySelector('.sheet');
  };
  const fits = el => el.getBoundingClientRect().bottom <= sheet.getBoundingClientRect().bottom + 0.5;

  // Leave as many words as fit on this page (at least two lines) and return the rest as a new block.
  const split = el => {
    const para = el.firstElementChild;
    if (el.children.length !== 1 || para.tagName !== 'P' || para.children.length) return null;
    const words = para.textContent.split(' ');
    const line = parseFloat(getComputedStyle(para).lineHeight);
    let low = 0, high = words.length;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      para.textContent = words.slice(0, mid).join(' ');
      if (fits(el)) low = mid; else high = mid - 1;
    }
    const height = text => { para.textContent = text; return para.getBoundingClientRect().height / line; };
    // never leave a single line on the next page
    while (low && height(words.slice(low).join(' ')) < 1.9) low--;
    if (!low || height(words.slice(0, low).join(' ')) < 1.9) { para.textContent = words.join(' '); return null; }
    const rest = el.cloneNode(true);
    rest.firstElementChild.textContent = words.slice(low).join(' ');
    return rest;
  };

  // The long attribute table may continue on the next page under a repeated header row.
  const splitTable = el => {
    if (!el.querySelector('table.attributes')) return null;
    const rest = el.cloneNode(true);
    const rows = [...el.querySelectorAll('tbody tr')];
    let kept = rows.length;
    while (kept && (!fits(el) || rows[kept - 1].className === 'group')) rows[--kept].remove();
    if (kept < 4) { el.querySelector('tbody').append(...rows); return null; }
    [...rest.querySelectorAll('tbody tr')].slice(0, kept).forEach(row => row.remove());
    rest.querySelector('.cap').innerHTML = rest.querySelector('.cap b').outerHTML + 'Attributes in the dataset (continued).';
    return rest;
  };

  const turn = () => {
    const carried = [];
    while (sheet.lastElementChild && sheet.lastElementChild.hasAttribute('data-keep')) {
      carried.unshift(sheet.lastElementChild);
      sheet.lastElementChild.remove();
    }
    newPage();
    queue.unshift(...floats.splice(0), ...carried);
  };

  newPage();
  while (queue.length || floats.length) {
    if (!queue.length) { newPage(); queue.push(...floats.splice(0)); }
    const el = queue.shift();
    // a new section never starts above a figure or table that belongs to the one before
    if (el.hasAttribute('data-section') && floats.length) { queue.unshift(el); turn(); continue; }
    const last = sheet.lastElementChild;
    const float = el.hasAttribute('data-float') && !(last && last.hasAttribute('data-keep'))
      && !el.querySelector('table.attributes');
    // only one figure waits at a time, so figures stay next to the text about them
    if (float && floats.length) { queue.unshift(el); turn(); continue; }
    sheet.appendChild(el);
    if (fits(el) || sheet.children.length === 1) continue;
    const carried = splitTable(el);
    if (carried) { queue.unshift(carried); turn(); continue; }
    // finish the sentence first, then place any figure that is waiting
    const rest = split(el);
    if (rest) { newPage(); queue.unshift(rest, ...floats.splice(0)); continue; }
    el.remove();
    if (float) floats.push(el); else { queue.unshift(el); turn(); }
  }
  flow.remove();

  const pages = [...document.querySelectorAll('.page')];
  pages.forEach((page, i) => { page.querySelector('.foot b').textContent = i + 1; });
  document.body.dataset.fit = JSON.stringify(pages.map(page => {
    const box = page.querySelector('.sheet').getBoundingClientRect();
    let low = box.top, right = box.left;
    page.querySelectorAll('.sheet > :not(.masthead), .sheet td, .sheet text, .sheet table').forEach(e => {
      const r = e.getBoundingClientRect(); low = Math.max(low, r.bottom); right = Math.max(right, r.right);
    });
    return [Math.round((box.bottom - low) * 25.4 / 96), Math.round((right - box.right) * 25.4 / 96)];
  }));
});
