export const STEPS = ["hook", "play", "see", "name", "try"] as const;
export type StepId = (typeof STEPS)[number] | "connect";
