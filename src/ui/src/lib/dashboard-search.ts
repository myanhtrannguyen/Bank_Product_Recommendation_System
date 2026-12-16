import { z } from "zod";

export const customerListSearchSchema = z.object({
  q: z.string().optional(),
  activity: z.string().optional(),
  segment: z.string().optional(),
  priority: z.string().optional(),
  sort: z.string().optional(),
  page: z.number().int().optional(),
  selected: z.string().optional(),
  imported: z.string().optional(),
});

export const segmentSearchSchema = z.object({ cluster: z.string().optional() });
export const modelSearchSchema = z.object({ tab: z.string().optional() });