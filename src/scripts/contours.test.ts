import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const data = JSON.parse(readFileSync(new URL('../shapes.json', import.meta.url), 'utf8'));

test('every shape has the same number of lines and points, so any two can blend', () => {
  for (const { file: name } of Object.values<{ file: string }>(data.shapes)) {
    const bytes = readFileSync(new URL(`../../public/shapes/${name}.bin`, import.meta.url)).byteLength;
    assert.equal(bytes, data.levels * data.strands * data.points * 3 * 2, name);
  }
});
