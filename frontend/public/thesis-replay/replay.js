(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const cases = window.thesisReplayCases;
  if (!Array.isArray(cases) || cases.length === 0) {
    $('load-error').hidden = false;
    $('load-error').textContent = '缺少 cases.js 冻结案例数据。请通过 export_thesis_replay.py 重新导出。';
    document.querySelector('main').hidden = true;
    $('print').disabled = true;
    return;
  }

  const palette = [[240, 247, 245], [196, 225, 219], [117, 185, 174], [37, 124, 115], [18, 63, 70]];
  const colors = Array.from({ length: 256 }, (_, index) => {
    const fraction = index / 255 * (palette.length - 1);
    const first = Math.min(Math.floor(fraction), palette.length - 2);
    return palette[first].map((channel, c) => Math.round(channel + (fraction - first) * (palette[first + 1][c] - channel)));
  });
  const rasterCache = new WeakMap();
  const params = new URLSearchParams(location.search);
  const series = ['XY', 'XZ', 'YZ'];
  const regionColor = '#a7561c';
  const eventColor = '#a2392b';
  const axisColor = '#466060';
  const font = '"Microsoft YaHei", "PingFang SC", sans-serif';
  const countNames = { HM_d2_calibrated_ensemble: '滞后采动 HM 集成', H0_frozen_ensemble: 'H0 集成' };

  function option(value, label) {
    const element = document.createElement('option');
    element.value = value;
    element.textContent = label;
    return element;
  }

  function decode(value) {
    return Uint8Array.from(atob(value), (character) => character.charCodeAt(0));
  }

  function raster(view, nx, ny, max) {
    if (rasterCache.has(view)) return rasterCache.get(view);
    const canvas = document.createElement('canvas');
    canvas.width = nx;
    canvas.height = ny;
    const context = canvas.getContext('2d');
    const image = context.createImageData(nx, ny);
    const values = new Float32Array(decode(view.values).buffer);
    for (let i = 0; i < values.length; i++) {
      const t = max > 0 ? Math.sqrt(Math.min(values[i] / max, 1)) : 0;
      const color = colors[Math.round(255 * t)];
      image.data.set([...color, 255], i * 4);
    }
    context.putImageData(image, 0, 0);
    rasterCache.set(view, canvas);
    return canvas;
  }

  function tickValues(lo, hi, requested) {
    const ideal = (hi - lo) / requested;
    const unit = 10 ** Math.floor(Math.log10(ideal));
    const step = [1, 2, 5, 10].map((n) => n * unit).find((n) => n >= ideal * .73);
    const ticks = [];
    for (let value = Math.ceil(lo / step) * step; value <= hi; value += step) ticks.push(value);
    return ticks;
  }

  function drawFootprint(ctx, mask, x, y) {
    const width = x.length - 1;
    const height = y.length - 1;
    const filled = (i, j) => {
      if (i < 0 || i >= width || j < 0 || j >= height) return false;
      const bit = j * width + i;
      return (mask[bit >> 3] & (1 << (bit % 8))) !== 0;
    };
    ctx.beginPath();
    for (let j = 0; j < height; j++) {
      for (let i = 0; i <= width; i++) {
        if (filled(i - 1, j) === filled(i, j)) continue;
        ctx.moveTo(x[i], y[j]);
        ctx.lineTo(x[i], y[j + 1]);
      }
    }
    for (let j = 0; j <= height; j++) {
      for (let i = 0; i < width; i++) {
        if (filled(i, j - 1) === filled(i, j)) continue;
        ctx.moveTo(x[i], y[j]);
        ctx.lineTo(x[i + 1], y[j]);
      }
    }
    ctx.strokeStyle = 'rgba(255,250,229,0.85)';
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.strokeStyle = regionColor;
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }

  function drawPoint(ctx, x, y, number, hit, left, right, top, bottom) {
    ctx.beginPath();
    ctx.moveTo(x, y - 5);
    ctx.lineTo(x + 5, y);
    ctx.lineTo(x, y + 5);
    ctx.lineTo(x - 5, y);
    ctx.closePath();
    ctx.fillStyle = hit ? eventColor : '#fff';
    ctx.fill();
    ctx.strokeStyle = hit ? '#fff' : eventColor;
    ctx.lineWidth = 1.4;
    ctx.stroke();
    ctx.font = `bold 11px ${font}`;
    const offsetX = x > right - 18 || (x > left + 18 && number === '2') ? -8 : 7;
    const offsetY = y < top + 13 || (y < bottom - 15 && number === '3') ? 11 : -8;
    ctx.textAlign = offsetX < 0 ? 'right' : 'left';
    ctx.textBaseline = 'middle';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2.2;
    ctx.strokeText(number, x + offsetX, y + offsetY);
    ctx.fillStyle = '#391c17';
    ctx.fillText(number, x + offsetX, y + offsetY);
  }

  function drawPlot(name) {
    const canvas = $(`view-${name}`);
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 10 || height < 10) return;
    const dpr = Math.max(window.devicePixelRatio, 1.8);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    const margins = { left: 50, right: 10, top: 9, bottom: 40 };
    const left = margins.left;
    const right = width - margins.right;
    const top = margins.top;
    const bottom = height - margins.bottom;
    const view = current.views[name];
    const [hx, hy] = view.axes;
    const x = current.edges[hx];
    const y = current.edges[hy];
    const nx = x.length - 1;
    const ny = y.length - 1;
    const sx = (coordinate) => left + (coordinate - x[0]) / (x[nx] - x[0]) * (right - left);
    const sy = (coordinate) => bottom - (coordinate - y[0]) / (y[ny] - y[0]) * (bottom - top);
    const screenX = x.map(sx);
    const screenY = y.map(sy);
    const cells = raster(view, nx, ny, current.sharedMax);

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, right - left, bottom - top);
    ctx.clip();
    ctx.imageSmoothingEnabled = false;
    const uniformX = x.every((coordinate, i) => Math.abs(coordinate - x[0] - i * (x[nx] - x[0]) / nx) < 1e-7);
    // Draw the cells at their physical widths, including the final short Z row of the 6306 grid.
    for (let j = 0; j < ny; j++) {
      const y1 = screenY[j + 1];
      const rowHeight = screenY[j] - y1;
      if (uniformX) {
        ctx.drawImage(cells, 0, j, nx, 1, left, y1, right - left, rowHeight);
      } else {
        for (let i = 0; i < nx; i++) {
          ctx.drawImage(cells, i, j, 1, 1, screenX[i], y1, screenX[i + 1] - screenX[i], rowHeight);
        }
      }
    }
    drawFootprint(ctx, decode(view.budgetFootprints[$('budget').value]), screenX, screenY);
    current.events.forEach((event, i) => drawPoint(ctx, sx(event[hx.toLowerCase()]), sy(event[hy.toLowerCase()]),
      String(i + 1), event.hit[$('budget').value], left, right, top, bottom));
    ctx.restore();

    ctx.strokeStyle = '#74918f';
    ctx.lineWidth = .85;
    ctx.strokeRect(left, top, right - left, bottom - top);
    ctx.fillStyle = axisColor;
    ctx.font = `11px ${font}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const value of tickValues(x[0], x[nx], 4)) {
      const px = sx(value);
      ctx.beginPath(); ctx.moveTo(px, bottom); ctx.lineTo(px, bottom + 4); ctx.stroke();
      ctx.fillText(String(value), px, bottom + 7);
    }
    ctx.fillText(`${hx} / m`, (left + right) / 2, bottom + 25);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const value of tickValues(y[0], y[ny], 4)) {
      const py = sy(value);
      ctx.beginPath(); ctx.moveTo(left - 4, py); ctx.lineTo(left, py); ctx.stroke();
      ctx.fillText(String(value).replace('-', '−'), left - 6, py);
    }
    ctx.save();
    ctx.translate(10, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText(`${hy} / m`, 0, 0);
    ctx.restore();
  }

  function drawPlots() {
    series.forEach(drawPlot);
  }

  function update() {
    current = cases.find((item) => item.face === $('face').value && item.date === $('date').value &&
      variant(item) === $('model').value);
    const budget = $('budget').value;
    const region = current.budgets[budget];
    const count = current.countModel ? ` · 日次数 ${countNames[current.countModel] || current.countModel}` : '';
    const seed = current.seed ? `（种子 ${current.seed}）` : '';
    const cutoff = current.asof ? ` · 资料截止 ${current.asof}` : '';
    $('case-context').textContent = `${current.mine} ${current.face} 工作面 · ${current.date}${cutoff} · ${current.model}${seed}${count}`;
    $('prediction').textContent = current.mu.toFixed(3);
    $('observation').textContent = current.observed;
    $('hit-count').textContent = `${region.hits} / ${current.observed}`;
    $('budget-count').textContent = region.expectedCountInVolume.toFixed(3);
    const reference = region.referenceHits === undefined ? '' : ` · 参考场命中 ${region.referenceHits} 条`;
    const same = region.sameRegion ? ' · 与参考场同一选区' : '';
    $('event-budget').textContent = `${budget}% 名义体积 · 实际 ${(region.fraction * 100).toFixed(4)}%${reference}${same}`;
    for (const view of series) $(`sum-${view}`).textContent = `全图合计 ${current.views[view].sum.toFixed(3)} 次`;
    $('scale-labels').replaceChildren(...[0, .25, .5, .75, 1].map((t) => {
      const span = document.createElement('span');
      span.textContent = t === 0 ? '0' : (t * t * current.sharedMax).toPrecision(2);
      return span;
    }));
    $('events').replaceChildren(...current.events.map((event, i) => {
      const row = document.createElement('tr');
      const hit = event.hit[budget];
      for (const value of [i + 1, event.sourceRow, event.id, event.level, event.x.toFixed(2), event.y.toFixed(2), event.z.toFixed(2), hit ? '命中' : '未命中']) {
        row.insertCell().textContent = value;
      }
      row.lastElementChild.className = hit ? 'event-hit' : 'event-miss';
      return row;
    }));
    const budgetRule = current.budgetRule || '真实体积累计首次达到预算';
    $('grid-metadata').textContent = `${current.role} · ${current.gridLabel} · Z×Y×X = ${current.shape.join('×')} · ${budgetRule} · 计数场求和 ${current.sum.toFixed(6)} 次`;
    $('model-metadata').hidden = !current.modelId;
    $('model-metadata').textContent = current.modelId ?
      `位置模型 ${current.modelId} · 历史参考场 ${current.referenceId} · 次数模型 ${current.countModel}` : '';
    $('sources').replaceChildren(...Object.entries(current.sources).map(([path, hash]) => {
      const item = document.createElement('li');
      item.textContent = `${path}（SHA-256 ${hash}）`;
      return item;
    }));
    drawPlots();
  }

  const variant = (item) => item.variant || 'legacy';

  function chooseBudget(preferred) {
    const item = cases.find((entry) => entry.face === $('face').value && entry.date === $('date').value &&
      variant(entry) === $('model').value);
    const values = Object.keys(item.budgets).sort((first, second) => Number(first) - Number(second));
    const previous = preferred || $('budget').value;
    $('budget').replaceChildren(...values.map((value) => option(value, `${value}%`)));
    const fallback = variant(item) === 'integrated' ? '2.5' : '5';
    $('budget').value = values.includes(previous) ? previous : values.includes(fallback) ? fallback : values[0];
    update();
  }

  function chooseModel(preferred, budget) {
    const options = cases.filter((item) => item.face === $('face').value && item.date === $('date').value);
    const previous = preferred || $('model').value;
    $('model').replaceChildren(...options.map((item) => option(variant(item), item.variantLabel || '原论文模型')));
    if (options.some((item) => variant(item) === previous)) $('model').value = previous;
    else if (options.some((item) => variant(item) === 'integrated')) $('model').value = 'integrated';
    chooseBudget(budget);
  }

  function chooseDate(preferred, model, budget) {
    const visible = cases.filter((item) => item.face === $('face').value);
    const dates = [...new Set(visible.map((item) => item.date))].sort();
    $('date').replaceChildren(...dates.map((date) => option(date, date)));
    if (dates.includes(preferred)) $('date').value = preferred;
    chooseModel(model, budget);
  }

  let current = cases[0];
  const distinct = new Map(cases.map((item) => [item.face, item.mine]));
  $('face').replaceChildren(...Array.from(distinct, ([face, mine]) => option(face, `${mine} ${face}`)));
  if (distinct.has(params.get('face'))) $('face').value = params.get('face');
  $('face').addEventListener('change', () => chooseDate());
  $('date').addEventListener('change', () => chooseModel());
  $('model').addEventListener('change', () => chooseBudget());
  $('budget').addEventListener('change', update);
  $('print').addEventListener('click', () => window.print());
  window.addEventListener('beforeprint', drawPlots);
  chooseDate(params.get('date'), params.get('model'), params.get('budget'));
  const observer = new ResizeObserver(drawPlots);
  observer.observe(document.querySelector('.plot-grid'));
})();
