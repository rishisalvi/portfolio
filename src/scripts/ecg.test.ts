import test from 'node:test';
import assert from 'node:assert/strict';
import { nextCycle, rhythms, squeeze, trace, type Rhythm } from './ecg.ts';

const beats = (rhythm: Rhythm) => {
  let seed = 1;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return Array.from({ length: 200 }, (_, n) => nextCycle(rhythm, n, random));
};

test('each rhythm keeps its defining rate', () => {
  for (const rhythm of Object.keys(rhythms) as Rhythm[]) {
    const all = beats(rhythm);
    const bpm = 60 / (all.reduce((a, b) => a + b) / all.length);
    const varies = Math.max(...all) / Math.min(...all) > 1.2;
    assert.equal(varies, rhythm === 'irregular' || rhythm === 'fibrillation', rhythm);
    if (rhythm === 'bradycardia') assert.ok(bpm < 60);
    else if (rhythm === 'tachycardia') assert.ok(bpm > 100);
    else if (rhythm !== 'fibrillation') assert.ok(bpm >= 60 && bpm <= 100, `${rhythm} ${bpm}`);
  }
});

test('every beat peaks at R and the squeeze ends before the next beat', () => {
  for (const rhythm of Object.keys(rhythms) as Rhythm[])
    for (const cycle of beats(rhythm)) {
      const samples = Array.from({ length: 400 }, (_, i) => (i / 400) * cycle);
      const peak = samples.reduce((a, b) => (trace(b, cycle, rhythm, b) > trace(a, cycle, rhythm, a) ? b : a));
      assert.ok(Math.abs(peak - 0.2) < 0.01, `${rhythm} R at ${peak}`);
      assert.equal(squeeze(cycle, cycle, rhythm).ventricles, 0, `${rhythm} ${cycle}`);
      assert.ok(squeeze(cycle, cycle, rhythm).arteries < 1e-9, `${rhythm} ${cycle}`);
    }
});

test('fibrillation has no organised atrial squeeze', () => {
  for (let t = 0; t < 0.5; t += 0.01) {
    const { right, left } = squeeze(t, 0.6, 'fibrillation');
    assert.equal(right + left, 0);
  }
});

test('chambers start in order: right atrium, left atrium, ventricles, then the arteries fill', () => {
  const starts = (part: 'right' | 'left' | 'ventricles' | 'arteries') => {
    let t = 0;
    while (squeeze(t, 60 / 72)[part] < 0.02) t += 0.001;
    return t;
  };
  const order = [starts('right'), starts('left'), starts('ventricles'), starts('arteries')];
  assert.deepEqual(order, [...order].sort((a, b) => a - b));
});
