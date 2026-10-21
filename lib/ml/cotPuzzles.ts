// Sixteen small word problems (all written for MathMotion) used to measure chain-of-thought and
// self-consistency on real models for the chain-of-thought-reasoning lesson. Import-free data so
// scripts/ml/record-fixtures.mjs can load it with Node's type stripping.

export type Puzzle = { id: string; q: string; answer: number; /** shown with every recorded chain in the visual */ featured?: boolean };

export const PUZZLES: Puzzle[] = [
  { id: "ages", q: "Tom is 4 years older than Ana. In 3 years Ana will be 12. How old is Tom now?", answer: 13, featured: true },
  { id: "apples", q: "A shop sells apples at 3 for 2 coins. Sam buys 18 apples and pays with a 20-coin note. How many coins of change does he get?", answer: 8, featured: true },
  { id: "cars", q: "26 children go on a trip. Each car can carry 4 children. How many cars are needed?", answer: 7, featured: true },
  { id: "clock", q: "A clock shows 3:30. How many degrees are there between the hour hand and the minute hand?", answer: 75, featured: true },
  { id: "pen", q: "A book and a pen cost 12 coins together. The book costs 10 coins more than the pen. How many coins does the pen cost?", answer: 1, featured: true },
  { id: "snail", q: "A snail is at the bottom of a 10 metre well. Each day it climbs up 3 metres and each night it slides back down 2 metres. On which day does it first reach the top?", answer: 8, featured: true },
  { id: "crayons", q: "Mia has 3 boxes of crayons with 8 crayons in each box. She gives away 5 crayons and then finds 2 more. How many crayons does she have now?", answer: 21 },
  { id: "bus", q: "A bus leaves at 9:40 and the ride takes 35 minutes. After the ride you walk for 20 minutes. How many minutes after 10:00 do you arrive?", answer: 35 },
  { id: "juice", q: "A pack of 6 juice boxes costs 4 dollars. How many dollars do 30 juice boxes cost?", answer: 20 },
  { id: "tulips", q: "A garden has 5 rows of 7 tulips. A rabbit eats 2 tulips from every row. How many tulips are left?", answer: 25 },
  { id: "rope", q: "A rope is 50 metres long. You cut off 3 pieces of 12 metres each, then cut what is left into 2 equal halves. How many metres long is each half?", answer: 7 },
  { id: "pages", q: "Lena reads 15 pages every day. Her book has 200 pages and she has already read 65 of them. How many more days does she need to finish it?", answer: 9 },
  { id: "marbles", q: "I have twice as many marbles as Ben. Ben has 5 more marbles than Cara. Cara has 7 marbles. How many marbles do I have?", answer: 24 },
  { id: "train", q: "A train has 8 cars with 45 seats in each car. 290 people get on. How many seats are still empty?", answer: 70 },
  { id: "stickers", q: "Ravi starts with 3 stickers and gets 7 more every week. After how many full weeks does he first have more than 50 stickers?", answer: 7 },
  { id: "fence", q: "A straight fence is 20 metres long with a post every 4 metres, including both ends. How many posts are there?", answer: 6 },
];

/** "Answer right away" prompt. */
export const directPrompt = (q: string) => `Q: ${q} Answer with just the number.\nA:`;
/** Zero-shot chain-of-thought prompt (Kojima et al. 2022 trigger, plus an answer format). */
export const cotPrompt = (q: string) => `Q: ${q} Let's think step by step, and end with "Answer: " and the number.\nA:`;

/** Models the recording was made with, smallest first. `params` in billions (total). */
export const COT_MODELS = [
  { id: "llama-1b", cf: "@cf/meta/llama-3.2-1b-instruct", label: "Llama 3.2 1B", params: 1.2 },
  { id: "llama-3b", cf: "@cf/meta/llama-3.2-3b-instruct", label: "Llama 3.2 3B", params: 3.2 },
  { id: "gemma", cf: "@cf/google/gemma-4-26b-a4b-it", label: "Gemma 4 26B", params: 26 },
] as const;
export type CotModelId = (typeof COT_MODELS)[number]["id"];

/** Recording settings: greedy once, then N samples at temperature T for voting. */
export const COT_SAMPLES = 7;
export const COT_TEMPERATURE = 0.7;
