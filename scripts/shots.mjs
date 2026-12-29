// Screenshots the page. Usage: node scripts/shots.mjs <output folder> (needs `npm run preview -- --port 4377`)
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';
const out = process.argv[2];
const url = 'http://localhost:4377/portfolio/';
const shapes = Object.keys(JSON.parse(readFileSync(new URL('../src/shapes.json', import.meta.url))).shapes);
const browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=metal', '--enable-gpu'] });
const run = async (width, height, touch) => {
  const page = await browser.newPage({ viewport: { width, height }, hasTouch: touch, isMobile: touch, deviceScaleFactor: touch ? 2 : 1 });
  const shot = (name) => page.screenshot({ path: `${out}/${width}-${name}.png` });
  page.on('pageerror', (e) => console.log('ERROR', e.message));
  page.on('console', (m) => ['error', 'warning'].includes(m.type()) && console.log(m.type(), m.text().slice(0, 300)));
  await page.goto(url);
  await page.waitForSelector('.hero canvas');
  await page.waitForTimeout(750);
  await shot('scan');
  await page.waitForTimeout(1900);
  await shot('rest');
  console.log(width, 'page width', await page.evaluate(() => document.documentElement.scrollWidth));
  for (const s of shapes) {
    const row = page.locator(`[data-shape=${s}]`);
    await (touch ? row.tap() : row.hover());
    await page.waitForTimeout(1700);
    await shot(`hero-${s}`);
  }
  for (const s of [...shapes, 'papers', 'experience', 'about']) {
    await page.evaluate((id) => document.getElementById(id).scrollIntoView(), s);
    await page.waitForTimeout(shapes.includes(s) ? 3300 : 500);
    await shot(`at-${s}`);
  }
  await page.close();
};
await Promise.all([run(1440, 900, false), run(375, 812, true)]);
await browser.close();
