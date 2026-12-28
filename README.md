# rishi-salvi-portfolio

Personal site of Rishi Salvi. Built with Astro and Three.js.

```sh
npm install
npm run dev      # local site
npm test         # heartbeat timing and shape data
npm run build    # static site in dist/
```

- `src/content/projects/`: one Markdown file per project. Edit text here.
- `src/pages/index.astro`: the page, including papers, posters, experience and about.
- `src/scripts/contours.ts`: draws the stacked contour lines and changes one shape into another.
- `src/scripts/ecg.ts`: timing of the heartbeat and its ECG trace.
- `scripts/slice.py`: turns 3D models into the contour data in `public/shapes/`. Needs the HuBMAP models in `meshes/`.
- `scripts/stills.mjs`: saves the still images used when 3D is unavailable or motion is reduced.

## Credits

Heart, blood vessel and lung shapes are adapted from the
[HuBMAP Human Reference Atlas 3D Reference Object Library](https://humanatlas.io/3d-reference-library)
(Kristen Browne, Heidi Schlehlein), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Parts were joined, smoothed and sliced into contour lines.
