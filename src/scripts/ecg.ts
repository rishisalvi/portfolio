// The timing of one heartbeat, shared by the 3D heart and the drawn trace so they stay in step.
// `t` is seconds since the beat began and `cycle` is the length of the beat.

export const label = (bpm: number) => (bpm < 60 ? 'Sinus bradycardia' : 'Normal sinus rhythm');

const T_WAVE = (cycle: number) => 0.2 + 0.25 * Math.sqrt(cycle);

/** ECG height at time t. The R peak is about 1. */
export function trace(t: number, cycle: number) {
  const wave = (at: number, width: number, height: number) => height * Math.exp(-(((t - at) / width) ** 2));
  return wave(0.05, 0.028, 0.13) + wave(0.172, 0.009, -0.13) + wave(0.2, 0.012, 1) + wave(0.23, 0.011, -0.26) + wave(T_WAVE(cycle), 0.05, 0.25);
}

/** How hard the ventricles and atria are squeezing, 0 to 1. The atria go first. */
export function squeeze(t: number, cycle: number): [ventricles: number, atria: number] {
  const bump = (start: number, rise: number, fall: number) => {
    const s = t - start;
    if (s < 0 || s > rise + fall) return 0;
    return s < rise ? 0.5 - 0.5 * Math.cos((Math.PI * s) / rise) : 0.5 + 0.5 * Math.cos((Math.PI * (s - rise)) / fall);
  };
  return [bump(0.22, 0.14, T_WAVE(cycle) - 0.25), bump(0.05, 0.08, 0.12)];
}
