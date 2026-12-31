// Saves the still images. Usage: node scripts/stills.mjs (needs `npm run preview -- --port 4377`)
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { chromium } from 'playwright';
const root = new URL('..', import.meta.url);
const { shapes } = JSON.parse(readFileSync(new URL('src/shapes.json', root)));
mkdirSync(new URL('public/stills/', root), { recursive: true });

const browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=metal', '--enable-gpu'] });
await Promise.all(Object.keys(shapes).map(async (name) => {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await page.goto('http://localhost:4377/portfolio/');
  await page.waitForSelector('canvas');
  await page.addStyleTag({ content: 'html, body { background: transparent !important } .hero > :not(.stage), main > :not(.hero), footer { visibility: hidden }' + (name === 'brain' ? '.hero { visibility: hidden } main > #about { visibility: visible } #about .mind > :not(.view) { visibility: hidden }' : '') });
  const stage = page.locator(name === 'brain' ? '.mind .stage' : '.hero .stage');
  if (name === 'brain') await stage.scrollIntoViewIfNeeded();
  else await page.evaluate((n) => document.querySelector(`[data-shape="${n}"]`).dispatchEvent(new PointerEvent('pointerenter')), name);
  await page.waitForTimeout(4200);
  const png = await stage.screenshot({ omitBackground: true });
  const webp = await page.evaluate(async (b64) => {
    const image = new Image();
    image.src = `data:image/png;base64,${b64}`;
    await image.decode();
    const c = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height });
    c.getContext('2d').drawImage(image, 0, 0);
    return c.toDataURL('image/webp', 0.86).split(',')[1];
  }, png.toString('base64'));
  writeFileSync(new URL(`public/stills/${name}.webp`, root), Buffer.from(webp, 'base64'));
}));
await browser.close();
