import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

export const collections = {
  projects: defineCollection({
    loader: glob({ pattern: '*.md', base: './src/content/projects' }),
    schema: z.object({
      title: z.string(),
      area: z.enum(['Medical imaging', 'Signals', 'Molecules and cells', 'Products and strategy']),
      line: z.string(),
      order: z.number(),
      place: z.string(),
      dates: z.string(),
      result: z.string(),
      slider: z.object({ label: z.string(), from: z.string(), to: z.string() }).optional(),
      links: z.array(z.object({ label: z.string(), href: z.string() })).default([]),
    }),
  }),
};
