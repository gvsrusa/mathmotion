// Gridville: the small invented town where Dot lives. It is the knowledge base for the L14
// llm-apps lessons (rag, vector-search, agents-tools). Every sentence here is original and every
// fact is made up on purpose: a model cannot know these answers from pretraining, so it must
// retrieve them (or it will guess, which is exactly the hallucination the lessons show).
//
// Pure data, import-free and erasable TypeScript only: scripts/ml/record-fixtures.mjs imports this
// file directly with Node's type stripping to embed the chunks (bge-m3) and record grounded answers.

/** One retrievable note. `doc` groups notes into pages of the handbook. */
export type Chunk = { id: number; doc: string; text: string };

export const GRIDVILLE_DOCS = ["Library", "Bakery", "Buses", "Festivals", "Park & lake", "Repair shop", "Museum", "Weather", "School", "Market", "Pets"] as const;

export const CHUNKS: Chunk[] = [
  { id: 0, doc: "Library", text: "The Gridville Library is open from 9 in the morning to 7 in the evening on weekdays." },
  { id: 1, doc: "Library", text: "On Saturdays the library closes early, at 2 in the afternoon, and on Sundays it stays shut." },
  { id: 2, doc: "Library", text: "You can borrow up to 6 books at a time with a free library card, for 3 weeks." },
  { id: 3, doc: "Library", text: "A late book costs 1 coin for every week it is overdue." },
  { id: 4, doc: "Library", text: "Story time for small children is every Wednesday at 4 o'clock in the round room." },
  { id: 5, doc: "Bakery", text: "Pip's Bakery sells cinnamon loops for 3 coins each and a bag of six for 15 coins." },
  { id: 6, doc: "Bakery", text: "The bakery's square bread costs 4 coins a loaf and sells out by noon on market days." },
  { id: 7, doc: "Bakery", text: "Pip, the baker, starts baking at 5 in the morning and opens the shop door at 7." },
  { id: 8, doc: "Bakery", text: "Every Friday the bakery makes a giant pretzel shaped like the number 8." },
  { id: 9, doc: "Buses", text: "Gridville has three bus lines: the Red line, the Blue line and the Zigzag line." },
  { id: 10, doc: "Buses", text: "The Blue line is the only bus that climbs the hill to the Star Observatory." },
  { id: 11, doc: "Buses", text: "The Red line goes around the market square and stops at the school and the library." },
  { id: 12, doc: "Buses", text: "The Zigzag line runs along the river to the lake and the robot repair shop." },
  { id: 13, doc: "Buses", text: "A bus ticket costs 2 coins for one ride, and children under 6 ride for free." },
  { id: 14, doc: "Festivals", text: "The Kite Festival happens on the first Sunday of May, when the hill wind is strongest." },
  { id: 15, doc: "Festivals", text: "At the Lantern Night in December everyone floats paper lanterns down the river." },
  { id: 16, doc: "Festivals", text: "The prize for the highest kite is a golden ribbon and a year of free cinnamon loops." },
  { id: 17, doc: "Festivals", text: "The Number Parade in March has a float for every digit, and 7 is always last." },
  { id: 18, doc: "Park & lake", text: "Mirror Lake is warm enough for swimming from June to September." },
  { id: 19, doc: "Park & lake", text: "In winter the lake freezes, and skating is allowed only when the flag by the pier is green." },
  { id: 20, doc: "Park & lake", text: "Boats can be rented at the pier for 5 coins an hour." },
  { id: 21, doc: "Park & lake", text: "The park has a maze made of hedges; the shortest path through it has 14 turns." },
  { id: 22, doc: "Repair shop", text: "Bolt & Gear is the robot repair shop by the river, run by an engineer called Juno." },
  { id: 23, doc: "Repair shop", text: "Juno can fix squeaky joints in a day, but a new battery takes a whole week to arrive." },
  { id: 24, doc: "Repair shop", text: "A check-up for a small robot at Bolt & Gear costs 8 coins." },
  { id: 25, doc: "Museum", text: "The Museum of Shapes is open every day except Monday, from 10 until 5." },
  { id: 26, doc: "Museum", text: "The museum's most famous piece is a glass dodecahedron with twelve faces." },
  { id: 27, doc: "Museum", text: "Entry to the museum costs 4 coins for adults and is free for children." },
  { id: 28, doc: "Weather", text: "The weather station on the hill measures the wind every ten minutes." },
  { id: 29, doc: "Weather", text: "Gridville gets about 9 rainy days in April, more than any other month." },
  { id: 30, doc: "Weather", text: "The coldest night ever recorded in Gridville was minus 18 degrees, in January." },
  { id: 31, doc: "School", text: "Gridville School starts at half past 8 and ends at 3 o'clock." },
  { id: 32, doc: "School", text: "The school robotics club meets on Tuesdays and builds a new robot every term." },
  { id: 33, doc: "Market", text: "The market fills the square every Thursday and Saturday morning." },
  { id: 34, doc: "Market", text: "At the market a basket of strawberries costs 6 coins, and apples are 3 for 2 coins." },
  { id: 35, doc: "Pets", text: "The Gridville pet shelter has a three-legged cat called Comet who loves to be brushed." },
  { id: 36, doc: "Pets", text: "Dogs must be on a lead in the market square but may run free in the east meadow." },
];

/** Canned questions for the RAG lesson. `answer` lists the chunk ids that hold the answer. */
export type RagQuestion = { id: string; label: string; text: string; answer: number[]; truth: string };
export const RAG_QUESTIONS: RagQuestion[] = [
  { id: "saturday", label: "Library on Saturday?", text: "When does the Gridville library close on Saturdays?", answer: [1], truth: "2 in the afternoon" },
  { id: "observatory", label: "Bus to the observatory?", text: "Which bus should I take to get to the Star Observatory?", answer: [10], truth: "the Blue line" },
  { id: "kites", label: "When is the Kite Festival?", text: "On what day is the Kite Festival held?", answer: [14], truth: "the first Sunday of May" },
  { id: "robot", label: "Who fixes robots?", text: "Who can fix my robot in Gridville, and what does a check-up cost?", answer: [22, 24], truth: "Juno at Bolt & Gear; 8 coins" },
  { id: "swim", label: "Swim in winter?", text: "Can I go swimming in Mirror Lake in January?", answer: [18, 19], truth: "No: swimming is June to September; in winter it freezes" },
];

/**
 * The retrieval settings the RAG lesson recorded an answer for. "top" = the k most similar notes;
 * "miss" = the same k after deleting the note(s) that hold the answer (the retriever "misses");
 * "loose" = the prompt leaves out the "say the notes don't say" escape hatch.
 */
export const RAG_SETTINGS = ["k0", "k1", "k3", "miss3", "miss3loose"] as const;
export type RagSetting = (typeof RAG_SETTINGS)[number];

/** The exact text a model is asked to continue, with the retrieved notes numbered [1], [2], … */
export function ragPrompt(notes: string[], question: string, strict = true): string {
  if (!notes.length) return `Question: ${question}\nAnswer:`;
  return [
    "Notes:",
    ...notes.map((n, i) => `[${i + 1}] ${n}`),
    "",
    strict
      ? "Answer the question using only the notes above and cite the note number in brackets, like [1]. If the notes do not say, answer \"The notes don't say.\""
      : "Answer the question and cite the note number in brackets, like [1].",
    `Question: ${question}`,
    "Answer:",
  ].join("\n");
}

// ---------------------------------------------------------------------------------------------
// The agent's toy world (agents-tools lesson). Tools are pure functions over this table, so the
// recorder, the browser and the unit tests all compute exactly the same observations.

/** What `lookup[...]` can find. Keys are lower-case; the tool also tries simple plural/singular. */
export const FACTS: Record<string, string> = {
  "cinnamon loop": "Cinnamon loops cost 3 coins each at Pip's Bakery (a bag of six costs 15 coins).",
  "bread": "Square bread costs 4 coins a loaf.",
  "bus": "A bus ticket costs 2 coins for one ride. The Blue line goes to the Star Observatory.",
  "bus ticket": "A bus ticket costs 2 coins for one ride.",
  "observatory": "The Star Observatory is on the hill. Only the Blue line bus goes there.",
  "museum": "Museum entry costs 4 coins for adults and is free for children.",
  "boat": "Boats can be rented at the pier for 5 coins an hour.",
  "strawberries": "A basket of strawberries costs 6 coins.",
  "robot check-up": "A check-up for a small robot at Bolt & Gear costs 8 coins.",
  "piggy bank": "Dot's piggy bank holds 25 coins.",
  "friends": "Dot's friends are Ada, Bo and Cleo (3 friends).",
};

export type AgentTask = { id: string; label: string; goal: string; truth: string };
export const AGENT_TASKS: AgentTask[] = [
  {
    id: "picnic",
    label: "Picnic trip",
    goal: "Dot wants to buy one cinnamon loop for herself and one for each of her friends, then take the bus to the observatory and back home (Dot rides alone). How many coins will be left in her piggy bank?",
    truth: "25 − 4 × 3 − 2 × 2 = 9 coins",
  },
];

/** Break-it switches for the agent's world. */
export type AgentScenario = "normal" | "broken-calculator" | "busy-lookup";
export const AGENT_SCENARIOS: { id: AgentScenario; label: string }[] = [
  { id: "normal", label: "Tools work" },
  { id: "broken-calculator", label: "Calculator broken" },
  { id: "busy-lookup", label: "Lookup always busy" },
];

/** The ReAct-style instructions (Yao et al. 2023) the recorded agent followed. */
export function agentPrompt(goal: string): string {
  return [
    "You are Dot, a helpful agent in the town of Gridville. Solve the task by repeating these steps:",
    "Thought: what you need to do next (one short sentence).",
    "Action: exactly one tool call, either lookup[thing] or calculator[arithmetic].",
    "After each Action you will be shown an Observation with the result. Do not write the Observation yourself.",
    "When you know the answer, write: Final Answer: <the answer>.",
    "lookup[thing] finds facts about Gridville, e.g. lookup[museum]. calculator[expression] does arithmetic with + - * / and brackets, e.g. calculator[(2+3)*4].",
    "",
    `Task: ${goal}`,
  ].join("\n");
}
