// Colors from the drawings, shared out over the projects.
const tones = ['violet', 'rose', 'amber', 'hot'];
export const tone = (i: number) => `--tone: var(--${tones[i % tones.length]})`;
