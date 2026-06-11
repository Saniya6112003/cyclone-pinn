// Chart.js charts — loss curves and eye-error bar chart

let lossChart = null;
let errorChart = null;

const CHART_COLORS = {
  pde:   { line: '#1D9E75', fill: 'rgba(29,158,117,0.12)' },
  data:  { line: '#3B82F6', fill: 'rgba(59,130,246,0.12)' },
  bound: { line: '#EF9F27', fill: 'rgba(239,159,39,0.12)' },
};

const BASE_OPTS = {
  responsive: true,
  maintainAspectRatio: false,
  animation: { duration: 400 },
  plugins: { legend: { display: false } },
};

// ── Loss chart ────────────────────────────────────────────────────────────────

function initLossChart(cycloneName) {
  const ctx = document.getElementById('loss-chart');
  if (!ctx) return;

  const history = generateLossHistory(cycloneName);
  const labels  = history.steps;
  const adamIdx = labels.findLastIndex(s => s <= 15000);

  if (lossChart) lossChart.destroy();

  lossChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        _lineDataset('L_pde  (physics)', history.lPde,  CHART_COLORS.pde),
        _lineDataset('L_data (observations)', history.lData, CHART_COLORS.data),
        _lineDataset('L_boundary',     history.lBnd,  CHART_COLORS.bound),
      ],
    },
    options: {
      ...BASE_OPTS,
      scales: {
        x: {
          title: { display: true, text: 'Training Iteration', color: '#9CA3AF', font: { size: 11 } },
          ticks: { color: '#6B7280', maxTicksLimit: 8, font: { size: 10 } },
          grid:  { color: 'rgba(255,255,255,0.04)' },
        },
        y: {
          type: 'logarithmic',
          title: { display: true, text: 'Loss (log scale)', color: '#9CA3AF', font: { size: 11 } },
          ticks: {
            color: '#6B7280',
            font: { size: 10 },
            callback: v => v >= 0.01 ? v.toFixed(2) : v.toExponential(0),
          },
          grid:  { color: 'rgba(255,255,255,0.04)' },
        },
      },
      plugins: {
        ...BASE_OPTS.plugins,
        legend: {
          display: true,
          position: 'top',
          align: 'start',
          labels: {
            color: '#9CA3AF',
            font: { size: 11 },
            boxWidth: 12,
            padding: 16,
            usePointStyle: true,
            pointStyleWidth: 8,
          },
        },
        annotation: {
          annotations: {
            lbfgsLine: {
              type: 'line',
              xMin: adamIdx,
              xMax: adamIdx,
              borderColor: 'rgba(255,255,255,0.2)',
              borderWidth: 1.5,
              borderDash: [5, 4],
              label: {
                display: true,
                content: 'L-BFGS',
                color: 'rgba(255,255,255,0.4)',
                font: { size: 10 },
                position: 'end',
                backgroundColor: 'transparent',
              },
            },
          },
        },
        tooltip: {
          backgroundColor: 'rgba(12,27,51,0.95)',
          titleColor: '#fff',
          bodyColor: '#9CA3AF',
          borderColor: 'rgba(255,255,255,0.1)',
          borderWidth: 1,
          callbacks: {
            label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toExponential(3)}`,
          },
        },
      },
    },
  });
}

function updateLossChart(cycloneName) {
  if (!lossChart) { initLossChart(cycloneName); return; }
  const history = generateLossHistory(cycloneName);
  lossChart.data.labels       = history.steps;
  lossChart.data.datasets[0].data = history.lPde;
  lossChart.data.datasets[1].data = history.lData;
  lossChart.data.datasets[2].data = history.lBnd;
  lossChart.update('active');
}

// ── Error bar chart ───────────────────────────────────────────────────────────

let errorChartClickCb = null;

function initErrorChart(activeName, onBarClick) {
  const ctx = document.getElementById('error-chart');
  if (!ctx) return;
  errorChartClickCb = onBarClick;

  const names  = CYCLONE_ORDER.map(k => CYCLONE_META[k].name);
  const errors = CYCLONE_ORDER.map(k => CYCLONE_META[k].eye_error_km);
  const colors = CYCLONE_ORDER.map(k => _barColor(k, activeName));

  if (errorChart) errorChart.destroy();

  errorChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: names,
      datasets: [{
        label: 'Eye Position Error (km)',
        data: errors,
        backgroundColor: colors,
        borderColor: colors.map(c => c),
        borderWidth: 0,
        borderRadius: 6,
        barThickness: 22,
      }],
    },
    options: {
      ...BASE_OPTS,
      indexAxis: 'y',
      scales: {
        x: {
          title: { display: true, text: 'Eye Error (km)', color: '#9CA3AF', font: { size: 11 } },
          ticks: { color: '#6B7280', font: { size: 10 } },
          grid:  { color: 'rgba(255,255,255,0.04)' },
          min: 0,
          max: Math.max(...errors) * 1.2,
        },
        y: {
          ticks: { color: '#9CA3AF', font: { size: 11, weight: '500' } },
          grid:  { display: false },
        },
      },
      plugins: {
        ...BASE_OPTS.plugins,
        annotation: {
          annotations: {
            targetLine: {
              type: 'line',
              xMin: 50,
              xMax: 50,
              borderColor: 'rgba(29,158,117,0.6)',
              borderWidth: 1.5,
              borderDash: [5, 4],
              label: {
                display: true,
                content: '50 km target',
                color: '#1D9E75',
                font: { size: 10 },
                position: 'start',
                backgroundColor: 'transparent',
                yAdjust: -12,
              },
            },
          },
        },
        tooltip: {
          backgroundColor: 'rgba(12,27,51,0.95)',
          titleColor: '#fff',
          bodyColor: '#9CA3AF',
          borderColor: 'rgba(255,255,255,0.1)',
          borderWidth: 1,
          callbacks: {
            label: ctx => ` Error: ${ctx.parsed.x.toFixed(1)} km`,
          },
        },
      },
      onClick: (evt, elements) => {
        if (elements.length && errorChartClickCb) {
          const idx = elements[0].index;
          errorChartClickCb(CYCLONE_ORDER[idx]);
        }
      },
    },
  });
}

function updateErrorChart(activeName) {
  if (!errorChart) { initErrorChart(activeName); return; }
  errorChart.data.datasets[0].backgroundColor = CYCLONE_ORDER.map(k => _barColor(k, activeName));
  errorChart.update('active');
}

// ── Live training update (SSE feed) ──────────────────────────────────────────

let _liveStep = 0;

function resetLiveChart(cycloneName) {
  _liveStep = 0;
  // Reinitialise with empty datasets
  if (lossChart) lossChart.destroy();
  const ctx = document.getElementById('loss-chart');
  if (!ctx) return;
  lossChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        _lineDataset('L_pde  (physics)',       [], CHART_COLORS.pde),
        _lineDataset('L_data (observations)', [], CHART_COLORS.data),
        _lineDataset('L_boundary',            [], CHART_COLORS.bound),
      ],
    },
    options: {
      ...BASE_OPTS,
      animation: false,   // off for live updates
      scales: {
        x: {
          title: { display: true, text: 'Training Iteration', color: '#9CA3AF', font: { size: 11 } },
          ticks: { color: '#6B7280', maxTicksLimit: 8, font: { size: 10 } },
          grid:  { color: 'rgba(255,255,255,0.04)' },
        },
        y: {
          type: 'logarithmic',
          title: { display: true, text: 'Loss (log scale)', color: '#9CA3AF', font: { size: 11 } },
          ticks: { color: '#6B7280', font: { size: 10 }, callback: v => v >= 0.01 ? v.toFixed(2) : v.toExponential(0) },
          grid:  { color: 'rgba(255,255,255,0.04)' },
        },
      },
      plugins: {
        ...BASE_OPTS.plugins,
        legend: {
          display: true, position: 'top', align: 'start',
          labels: { color: '#9CA3AF', font: { size: 11 }, boxWidth: 12, padding: 16, usePointStyle: true, pointStyleWidth: 8 },
        },
        tooltip: {
          backgroundColor: 'rgba(12,27,51,0.95)', titleColor: '#fff', bodyColor: '#9CA3AF',
          borderColor: 'rgba(255,255,255,0.1)', borderWidth: 1,
          callbacks: { label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toExponential(3)}` },
        },
      },
    },
  });
}

function appendLivePoint(step, lPde, lData, lBnd) {
  if (!lossChart) return;
  lossChart.data.labels.push(step);
  lossChart.data.datasets[0].data.push(lPde);
  lossChart.data.datasets[1].data.push(lData);
  lossChart.data.datasets[2].data.push(lBnd);
  lossChart.update('none');   // no animation, immediate redraw
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function _lineDataset(label, data, colors) {
  return {
    label,
    data,
    borderColor:     colors.line,
    backgroundColor: colors.fill,
    borderWidth: 2,
    pointRadius: 0,
    pointHoverRadius: 4,
    tension: 0.3,
    fill: true,
  };
}

function _barColor(cycloneName, activeName) {
  const km = CYCLONE_META[cycloneName].eye_error_km;
  const base = km < 50 ? '#22c55e' : km < 100 ? '#EF9F27' : '#DC2626';
  return cycloneName === activeName ? base : base + '66'; // dim inactive
}
