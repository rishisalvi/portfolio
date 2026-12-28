// The timing of the heartbeat, shared by the 3D heart and the drawn trace so they stay in step.
// `t` is seconds since the beat began and `cycle` is the length of the beat.

/** The five classes in the AIxSET 2024 paper. `caught` is the recall reported for each, in percent. */
export const rhythms = {
  normal: { label: 'Normal', bpm: 72, caught: 91.08, note: 'A steady beat between 60 and 100 a minute.' },
  bradycardia: { label: 'Bradycardia', bpm: 45, caught: 91.32, note: 'The same steady beat, but slower than 60 a minute.' },
  tachycardia: { label: 'Tachycardia', bpm: 125, caught: 98.55, note: 'Still steady, but faster than 100 a minute.' },
  irregular: { label: 'Irregular', bpm: 70, caught: 91.57, note: 'Each beat looks normal, but the gaps between them keep changing.' },
  fibrillation: { label: 'Atrial fibrillation', bpm: 105, caught: 99.12, note: 'The upper chambers quiver instead of squeezing, so beats arrive at random.' },
} as const;
export type Rhythm = keyof typeof rhythms;

/** Length in seconds of beat number `n`. */
export function nextCycle(rhythm: Rhythm, n: number, random = Math.random) {
  const steady = 60 / rhythms[rhythm].bpm;
  if (rhythm === 'irregular') return steady * (1 + 0.32 * Math.sin(n * 1.15));
  if (rhythm === 'fibrillation') return steady * (0.75 + 0.65 * random());
  return steady;
}

const T_WAVE = (cycle: number) => 0.2 + 0.25 * Math.sqrt(cycle);

/** ECG height at time t. The R peak is about 1. `clock` is running time, for the constant quiver of fibrillation. */
export function trace(t: number, cycle: number, rhythm: Rhythm = 'normal', clock = 0) {
  const wave = (at: number, width: number, height: number) => height * Math.exp(-(((t - at) / width) ** 2));
  const atria = rhythm === 'fibrillation'
    ? 0.045 * Math.sin(clock * 37) + 0.03 * Math.sin(clock * 51 + 1) + 0.02 * Math.sin(clock * 23 + 2)
    : wave(0.05, 0.028, 0.13);
  return atria + wave(0.172, 0.009, -0.13) + wave(0.2, 0.012, 1) + wave(0.23, 0.011, -0.26) + wave(T_WAVE(cycle), 0.05, 0.25);
}

/** How hard the ventricles and atria are squeezing, 0 to 1. The atria go first, or not at all in fibrillation. */
export function squeeze(t: number, cycle: number, rhythm: Rhythm = 'normal'): [ventricles: number, atria: number] {
  const bump = (start: number, rise: number, fall: number) => {
    const s = t - start;
    if (s < 0 || s > rise + fall) return 0;
    return s < rise ? 0.5 - 0.5 * Math.cos((Math.PI * s) / rise) : 0.5 + 0.5 * Math.cos((Math.PI * (s - rise)) / fall);
  };
  return [bump(0.21, 0.11, Math.min(T_WAVE(cycle) - 0.22, cycle - 0.34)), rhythm === 'fibrillation' ? 0 : bump(0.05, 0.08, 0.12)];
}
