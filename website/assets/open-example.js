// On Pages only, a link from the project site can preselect one public example.
// Resolve a name against the loaded menu. Never accept molecules or scores from a URL.
(() => {
  const name = new URLSearchParams(location.search).get('example');
  if (!['aspirin', 'caffeine', 'lidocaine'].includes(name)) return;
  const examples = document.getElementById('example');
  const button = document.getElementById('run');
  const ready = new MutationObserver(open);
  function open() {
    if (button.disabled || !examples.options.length) return;
    ready.disconnect();
    const match = Array.from(examples.options).find(o => o.textContent.toLowerCase() === name);
    if (!match) return;
    examples.value = match.value;
    examples.dispatchEvent(new Event('change'));
    document.getElementById('top-k').value = '6';
    document.getElementById('model').value = 'demo_integrated';
    const target = new URLSearchParams(location.search).get('target');
    if (/^[A-H]$/.test(target || '')) {
      const select = document.getElementById('target-select');
      const results = new MutationObserver(() => {
        if (!select.options.length) return;
        results.disconnect();
        const item = Array.from(select.options).find(o =>
          o.textContent.endsWith('Synthetic target ' + target));
        if (!item) return;
        select.value = item.value;
        select.dispatchEvent(new Event('change'));
        document.querySelector('[data-tab="evidence"]').click();
        document.getElementById('tab-evidence').scrollIntoView({block:'nearest'});
      });
      results.observe(select, { childList:true });
    }
    button.click();
  }
  ready.observe(button, { attributes: true, attributeFilter: ['disabled'] });
  open();
})();
