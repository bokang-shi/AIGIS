// Public development aggregates, rounded for display: recall (%), precision (%), MAP.
// validation/{v010_regression_020,refined_equivalence}.json, results → [preset] → development.
// The initial ten-target table is readable even with JavaScript disabled.
(() => {
  const scores = {
    "5": {
      "moltar_pred_2025": [
        36.76,
        22.22,
        0.282
      ],
      "maccs_anchor": [
        38.89,
        25.78,
        0.2868
      ],
      "aigis_default": [
        49.25,
        28.44,
        0.3623
      ],
      "moltarpred_refined": [
        46.62,
        26.22,
        0.3893
      ]
    },
    "10": {
      "moltar_pred_2025": [
        40.62,
        12.67,
        0.297
      ],
      "maccs_anchor": [
        49.93,
        19.56,
        0.3266
      ],
      "aigis_default": [
        62.58,
        22.89,
        0.4151
      ],
      "moltarpred_refined": [
        62.12,
        20.67,
        0.4464
      ]
    },
    "20": {
      "moltar_pred_2025": [
        42.85,
        6.44,
        0.2985
      ],
      "maccs_anchor": [
        59.21,
        12,
        0.344
      ],
      "aigis_default": [
        70.96,
        14.56,
        0.4355
      ],
      "moltarpred_refined": [
        65.91,
        12,
        0.4577
      ]
    },
    "50": {
      "moltar_pred_2025": [
        45.07,
        2.62,
        0.2995
      ],
      "maccs_anchor": [
        68.94,
        5.6,
        0.3562
      ],
      "aigis_default": [
        80.17,
        7.33,
        0.4524
      ],
      "moltarpred_refined": [
        69.13,
        5.16,
        0.4623
      ]
    }
  };
  const interpretation = {
    5: 'At five targets, the Morgan maximum preset recovers 49.25% on average. The Morgan count preset recovers 46.62% but puts hits earlier in the list, giving it the highest MAP@5 here.',
    10: document.querySelector('#readout').textContent,
    20: 'At twenty targets, Morgan maximum recovers 70.96% on average, compared with 65.91% for Morgan count. The count preset still has the higher MAP@20.',
    50: 'At fifty targets, Morgan maximum recovers 80.17% of known targets on average. Increasing the list from ten to fifty raises recall but leaves a smaller share of the list matched to known targets.'
  };
  const group = document.querySelector('#budget');
  group.hidden = false;
  group.addEventListener('click', event => {
    const selected = event.target.closest('button');
    if (!selected) return;
    const k = selected.textContent;
    group.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === selected)));
    document.querySelectorAll('.at').forEach(span => { span.textContent = '@' + k; });
    for (const row of document.querySelectorAll('#scores tbody tr')) {
      const [recall, precision, map] = scores[k][row.dataset.preset];
      row.querySelector('.val').textContent = recall.toFixed(2) + '%';
      row.querySelector('.bar i').style.width = recall + '%';
      row.querySelector('.precision').textContent = precision.toFixed(2) + '%';
      row.querySelector('.map').textContent = map.toFixed(4);
    }
    document.querySelector('#readout').textContent = interpretation[k];
  });
})();
