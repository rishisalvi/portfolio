import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

export const collections = {
  projects: defineCollection({
    loader: glob({ pattern: '*.md', base: './src/content/projects' }),
    schema: z.object({
      title: z.string(),
      line: z.string(),
      order: z.number(),
      place: z.string(),
      dates: z.string(),
      result: z.string(),
      why: z.string(),
      /** What Rishi did, as opposed to the team or the lab. */
      mine: z.string(),
      /** Key numbers, always visible: value, then what it counts. */
      facts: z.array(z.tuple([z.string(), z.string()])).default([]),
      /** True if the text below is long enough for its own page at /work/. Otherwise it shows on the home page. */
      page: z.boolean().default(true),
      slider: z.object({ label: z.string(), from: z.string(), to: z.string() }).optional(),
      links: z.array(z.object({ label: z.string(), href: z.string() })).default([]),
    }),
  }),
};
