// The two lists come from the same public fixtures as the browser walkthrough.
(async () => {
  const plate = document.querySelector('.specimen');
  const picker = plate.querySelector('.choices');
  const buttons = Array.from(picker.querySelectorAll('button'));
  const graph = plate.querySelector('svg');
  const image = plate.querySelector('#structure');
  const caption = plate.querySelector('#shift');

  const response = await fetch('demo/data/examples.json');
  if (!response.ok) return;
  const { examples } = await response.json();
  const records = buttons.map(b => examples.find(x => x.name === b.textContent));
  if (records.some(x => !x)) return;

  function svg(type, attrs, label = '') {
    const node = document.createElementNS('http://www.w3.org/2000/svg', type);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    node.textContent = label;
    return node;
  }

  function show(index) {
    const { name, predictions, structure } = records[index];
    const chemical = predictions.demo_chemical.results.slice(0, 6);
    const integrated = predictions.demo_integrated.results.slice(0, 6);
    const targets = chemical.map(a => ({
      label: a.gene_symbol.replace('Synthetic target ', ''),
      from: a.rank,
      to: integrated.find(b => b.uniprot_accession === a.uniprot_accession).rank
    }));
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(index === i)));
    image.src = 'demo/data/' + structure;
    image.alt = 'Molecular structure of ' + name.toLowerCase();
    plate.querySelector('#compound-name').textContent = name;
    document.querySelectorAll('[data-walkthrough]').forEach(a => {
      a.href = 'demo/?example=' + name.toLowerCase();
    });
    graph.setAttribute('aria-label', 'Synthetic ' + name +
      ' rankings, chemical to integrated. ' +
      targets.map(t => t.label + ' from ' + t.from + ' to ' + t.to).join('. '));
    graph.replaceChildren(svg('text', {class:'axis', x:45, y:16}, 'Chemical'),
      svg('text', {class:'axis', x:227, y:16}, 'Integrated'));
    const layers = [];
    function highlight(target) {
      for (const [group, item] of layers) {
        group.classList.toggle('chosen', item === target);
        group.setAttribute('aria-pressed', String(item === target));
      }
      plate.querySelector('[data-walkthrough]').href = 'demo/?example=' +
        name.toLowerCase() + '&target=' + target.label;
      caption.textContent = 'Target ' + target.label + ' moves from rank ' +
        target.from + ' to rank ' + target.to + '.';
    }
    for (const item of targets) {
      const left = 10 + 34 * item.from;
      const right = 10 + 34 * item.to;
      const g = svg('g', {class:'link'});
      const path = 'M60 ' + left + ' C120 ' + left + ' 152 ' + right + ' 212 ' + right;
      g.append(svg('path', {d:path, class:'trace'}),
        svg('path', {d:path, class:'hit-area'}),
        svg('circle', {cx:60, cy:left, r:4}),
        svg('circle', {cx:212, cy:right, r:4}),
        svg('text', {class:'rank', x:10, y:left+5}, item.from),
        svg('text', {class:'rank', x:262, y:right+5}, item.to),
        svg('text', {class:'target', x:38, y:left+6}, item.label),
        svg('text', {class:'target', x:234, y:right+6}, item.label));
      // Single keyboard stop per target, in chemical rank order.
      g.setAttribute('role','button');
      g.setAttribute('tabindex','0');
      g.setAttribute('aria-label','Target ' + item.label + ', chemical rank ' + item.from +
        ', integrated rank ' + item.to);
      g.append(svg('title', {}, 'Select target ' + item.label));
      g.addEventListener('click', () => highlight(item));
      g.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); highlight(item); }
      });
      graph.append(g);
      layers.push([g, item]);
    }
    graph.setAttribute('role', 'group');
    highlight(targets.find(t => t.to === 1));
  }
  buttons.forEach((b, i) => b.addEventListener('click', () => show(i)));
  show(0);
  picker.hidden = false;
})().catch(() => {
  // The HTML includes the aspirin comparison and a direct link to the demo.
});
