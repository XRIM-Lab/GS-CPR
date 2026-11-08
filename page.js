for (const gallery of document.querySelectorAll('.gallery')) {
  const images = gallery.querySelectorAll('img');
  const controls = gallery.querySelector('.gallery-controls');
  const count = gallery.querySelector('.gallery-count');
  let index = 0;

  count.textContent = `1 / ${images.length}`;
  controls.hidden = false;

  for (const button of controls.querySelectorAll('button')) {
    button.addEventListener('click', () => {
      images[index].hidden = true;
      index = (index + Number(button.dataset.step) + images.length) % images.length;
      images[index].hidden = false;
      count.textContent = `${index + 1} / ${images.length}`;
    });
  }
}

const copyButton = document.querySelector('#copy-bibtex');
const copyStatus = document.querySelector('#copy-status');
copyButton.hidden = false;
copyButton.addEventListener('click', async () => {
  const bibtex = document.querySelector('#bibtex');
  try {
    await navigator.clipboard.writeText(bibtex.textContent);
    copyStatus.textContent = 'BibTeX copied.';
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(bibtex);
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = 'BibTeX selected. Use your copy shortcut.';
  }
});
