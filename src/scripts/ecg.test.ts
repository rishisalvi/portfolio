import test from 'node:test';
import assert from 'node:assert/strict';
import { label, squeeze, trace } from './ecg.ts';

test('below 60 bpm is sinus bradycardia, 60 is not', () => {
  assert.equal(label(59), 'Sinus bradycardia');
  assert.equal(label(60), 'Normal sinus rhythm');
});

test('at every allowed rate the beat peaks at R and has settled before the next one', () => {
  for (let bpm = 40; bpm <= 120; bpm += 5) {
    const cycle = 60 / bpm;
    const samples = Array.from({ length: 1000 }, (_, i) => (i / 1000) * cycle);
    const peak = samples.reduce((a, b) => (trace(b, cycle) > trace(a, cycle) ? b : a));
    assert.ok(Math.abs(peak - 0.2) < 0.01, `R at ${peak} for ${bpm}`);
    assert.ok(Math.abs(trace(cycle, cycle)) < 0.05 && squeeze(cycle, cycle)[0] === 0, `${bpm} bpm overlaps`);
  }
});
