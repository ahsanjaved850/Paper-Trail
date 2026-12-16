// Tiny local evaluation of BM25 retrieval. No network, no API keys:
// it only reads the documents in config.js and scores them with BM25.
//
//   npm run eval:bm25
//
// For each question we know which document holds the answer and a phrase that the
// answering chunk must contain. A question is a "hit@k" when one of the top k results
// comes from the expected document AND contains one of the phrases.

import {fileURLToPath} from "node:url";

/**
 * @typedef {{ question: string, doc: string, phrases: string[] }} EvalCase
 * @typedef {(query: string, topK: number) => Promise<Array<{ payload: Record<string, any>, score: number }>>} RetrieveFn
 */

/** @type {EvalCase[]} */
export const EVAL_CASES = [
    { question: "who studied at stanford university?", doc: "qdrant_demo/docs/altman.txt", phrases: ["Stanford"] },
    { question: "when did Musk arrive in Canada?", doc: "qdrant_demo/docs/musk.txt", phrases: ["arrived in Canada in June 1989"] },
    { question: "What companies did Elon Musk found?", doc: "qdrant_demo/docs/musk.txt", phrases: ["founded"] }, // any Musk chunk saying he founded something
    { question: "Where did Michael Jordan go to college?", doc: "qdrant_demo/docs/jordan.txt", phrases: ["North Carolina"] },
    { question: "What martial art does Jason Statham practice?", doc: "qdrant_demo/docs/jason.txt", phrases: ["martial arts", "karate"] },
    { question: "When was Sam Altman fired from OpenAI?", doc: "qdrant_demo/docs/altman.txt", phrases: ["November 17, 2023"] },
    { question: "Who is Jason Statham's partner?", doc: "qdrant_demo/docs/jason.txt", phrases: ["Huntington-Whiteley"] },
    { question: "How many children does Elon Musk have?", doc: "qdrant_demo/docs/musk.txt", phrases: ["14 children"] },
    { question: "Which minor league baseball team did Jordan play for?", doc: "qdrant_demo/docs/jordan.txt", phrases: ["Birmingham Barons"] },
    { question: "What is Worldcoin?", doc: "qdrant_demo/docs/altman.txt", phrases: ["Worldcoin"] },
    { question: "Where was Elon Musk born?", doc: "qdrant_demo/docs/musk.txt", phrases: ["Pretoria"] },
    { question: "Does Statham have a black belt?", doc: "qdrant_demo/docs/jason.txt", phrases: ["black belt"] },
];

/** Questions the documents can't answer: ideally BM25 returns nothing for them. */
export const OFF_TOPIC_QUESTIONS = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "What is the boiling point of water?",
];

/**
 * Is a result a hit for this case?
 * @param {{ payload: Record<string, any> }} result
 * @param {EvalCase} testCase
 */
function isHit(result, testCase) {
    const text = String(result.payload.text ?? "").toLowerCase();
    return result.payload.filePath === testCase.doc && testCase.phrases.some((p) => text.includes(p.toLowerCase()));
}

/**
 * Run every case through `retrieve` and compute hit@1 and hit@k.
 *
 * @param {RetrieveFn} retrieve - Returns results best-first (same shape as retrieveBM25).
 * @param {number} [k=5] - Cut-off for hit@k.
 * @returns {Promise<{ rows: Array<{ question: string, rank: number | null, top: string }>, hitAt1: number, hitAtK: number, offTopic: Array<{ question: string, count: number, topScore: number }> }>}
 */
export async function runEval(retrieve, k = 5) {
    const rows = [];
    let hitAt1 = 0;
    let hitAtK = 0;
    for (const testCase of EVAL_CASES) {
        const results = await retrieve(testCase.question, k);
        const index = results.findIndex((r) => isHit(r, testCase));
        const rank = index === -1 ? null : index + 1;
        if (rank === 1) hitAt1++;
        if (rank !== null) hitAtK++;
        const top = results[0] ? `${results[0].payload.filePath}#${results[0].payload.paragraphIndex} (${results[0].score.toFixed(2)})` : "-";
        rows.push({ question: testCase.question, rank, top });
    }

    const offTopic = [];
    for (const question of OFF_TOPIC_QUESTIONS) {
        const results = await retrieve(question, k);
        offTopic.push({ question, count: results.length, topScore: results[0]?.score ?? 0 });
    }

    return { rows, hitAt1, hitAtK, offTopic };
}

/**
 * Print a report for runEval's result.
 * @param {Awaited<ReturnType<typeof runEval>>} report
 * @param {number} k
 */
export function printReport(report, k = 5) {
    const n = report.rows.length;
    for (const row of report.rows) {
        const mark = row.rank === null ? "MISS" : `@${row.rank}`;
        console.log(`${mark.padEnd(5)} ${row.question.padEnd(56)} top: ${row.top}`);
    }
    console.log(`\nhit@1: ${report.hitAt1}/${n}   hit@${k}: ${report.hitAtK}/${n}`);
    console.log("\nOff-topic questions (fewer results is better):");
    for (const row of report.offTopic) {
        console.log(`  ${row.question.padEnd(40)} results: ${row.count}  top score: ${row.topScore.toFixed(2)}`);
    }
}

// Run only when executed directly (`node src/eval/bm25Eval.js`), not when imported.
if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
    const {retrieveLegacyBM25: retrieveBM25} = await import("../retrieval/bm25Memory.js");
    const K = 5;
    printReport(await runEval((query, topK) => retrieveBM25(query, topK), K), K);
}
