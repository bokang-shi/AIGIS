// Keep navigation and code examples usable without JavaScript.
(() => {
  const toggle = document.querySelector('.menu');
  const nav = document.querySelector('#project-nav');
  const small = window.matchMedia('(max-width: 830px)');
  function menu(open) {
    toggle.hidden = !small.matches;
    toggle.setAttribute('aria-expanded', String(open));
    nav.hidden = small.matches && !open;
  }
  menu(false);
  small.addEventListener('change', () => menu(false));
  toggle.addEventListener('click', () => menu(nav.hidden));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && small.matches && !nav.hidden) {
      menu(false);
      toggle.focus();
    }
  });
  nav.addEventListener('click', () => menu(false));

  // Link the current reading position to the section index.
  const links = Array.from(document.querySelectorAll('.toc a'));
  if (links.length && 'IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        for (const link of links) {
          if (link.hash === '#' + entry.target.id) link.setAttribute('aria-current', 'location');
          else link.removeAttribute('aria-current');
        }
      }
    }, { rootMargin: '-5% 0px -64% 0px' });
    links.forEach(link => observer.observe(document.querySelector(link.hash)));
  }

  if (!navigator.clipboard) return;
  for (const block of document.querySelectorAll('.snippet')) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Copy';
    button.setAttribute('aria-live', 'polite');
    block.querySelector('.snippet-label').append(button);
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(block.querySelector('code').textContent);
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Select text to copy';
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 2000);
    });
  }
})();
