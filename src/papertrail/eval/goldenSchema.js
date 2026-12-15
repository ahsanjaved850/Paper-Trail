// Zod schema of the golden set, data/eval/golden.v1.json (PRD §8.1). Shape: types.js GoldenItem.
//
// The file is a JSON array of question records. Field names are snake_case, as the PRD specifies.
// This schema checks shape and per-record rules only; that every quote is found in its paper and that no
// absent_term occurs in the corpus are checked by validateGolden.js (full mode).

import {z} from "zod";
import {EVIDENCE_QUOTE_MAX_WORDS, EVIDENCE_QUOTE_MIN_WORDS} from "../config.js";

/** @typedef {import("../types.js").GoldenItem} GoldenItem */

export const QUESTION_TYPES = /** @type {const} */ ([
    "factoid", "definition", "numeric", "method", "multihop", "cross_paper", "list", "unanswerable",
]);
export const SPLITS = /** @type {const} */ (["dev", "test"]);
export const DIFFICULTIES = /** @type {const} */ (["easy", "med", "hard"]);
export const SOURCES = /** @type {const} */ (["human", "llm+human"]);

/** Question id: "q" plus at least 3 digits, e.g. "q017". */
const QUESTION_ID = /^q\d{3,}$/;
/** PaperId: arXiv id plus pinned version, e.g. "2005.11401v4". */
const PAPER_ID = /^\d{4}\.\d{4,5}v\d+$/;

/**
 * Words in a quote, counted on whitespace.
 * @param {string} text
 * @returns {number}
 */
export function countWords(text) {
    const trimmed = text.trim();
    return trimmed === "" ? 0 : trimmed.split(/\s+/).length;
}

const nonEmptyString = z.string().trim().min(1, "must not be empty");

export const goldenEvidenceSchema = z.object({
    paper_id: z.string().regex(PAPER_ID, 'must be an arXiv id with version, e.g. "2005.11401v4"'),
    quote: z.string().refine(
        (q) => {
            const words = countWords(q);
            return words >= EVIDENCE_QUOTE_MIN_WORDS && words <= EVIDENCE_QUOTE_MAX_WORDS;
        },
        {message: `must be ${EVIDENCE_QUOTE_MIN_WORDS}-${EVIDENCE_QUOTE_MAX_WORDS} words`}
    ),
    required: z.boolean(),
}).strict();

export const goldenItemSchema = z.object({
    id: z.string().regex(QUESTION_ID, 'must look like "q017"'),
    split: z.enum(SPLITS),
    type: z.enum(QUESTION_TYPES),
    difficulty: z.enum(DIFFICULTIES),
    question: nonEmptyString,
    answerable: z.boolean(),
    reference_answer: nonEmptyString,
    key_facts: z.array(nonEmptyString),
    evidence: z.array(goldenEvidenceSchema),
    absent_terms: z.array(nonEmptyString),
    tags: z.array(z.string()),
    source: z.enum(SOURCES),
    reviewed: z.boolean(),
}).strict().superRefine((item, ctx) => {
    const issue = (/** @type {string} */ message, /** @type {(string | number)[]} */ path) =>
        ctx.addIssue({code: "custom", message, path});

    if (item.answerable !== (item.type !== "unanswerable")) {
        issue('answerable must be false exactly when type is "unanswerable"', ["answerable"]);
    }
    if (item.answerable) {
        if (item.evidence.length === 0) issue("an answerable question needs at least one evidence quote", ["evidence"]);
        else if (!item.evidence.some((e) => e.required)) issue("at least one evidence quote must be required", ["evidence"]);
        if (item.key_facts.length === 0) issue("an answerable question needs at least one key fact", ["key_facts"]);
        if (item.absent_terms.length > 0) issue("absent_terms is only for unanswerable questions", ["absent_terms"]);
    } else {
        if (item.evidence.length > 0) issue("an unanswerable question must have no evidence", ["evidence"]);
        if (item.absent_terms.length === 0) issue("an unanswerable question needs absent_terms", ["absent_terms"]);
    }
    if (item.type === "cross_paper" && new Set(item.evidence.map((e) => e.paper_id)).size < 2) {
        issue("a cross_paper question needs evidence from at least 2 papers", ["evidence"]);
    }
});

export const goldenFileSchema = z.array(goldenItemSchema).min(1, "the golden set is empty").superRefine((items, ctx) => {
    const seen = new Map();
    items.forEach((item, index) => {
        if (seen.has(item.id)) {
            ctx.addIssue({code: "custom", message: `duplicate id "${item.id}" (also at index ${seen.get(item.id)})`, path: [index, "id"]});
        } else {
            seen.set(item.id, index);
        }
    });
});

/**
 * Validate parsed JSON against the golden schema.
 * @param {unknown} data
 * @returns {{ ok: boolean, items: GoldenItem[], errors: string[] }} `items` is empty when `ok` is false.
 */
export function parseGolden(data) {
    const result = goldenFileSchema.safeParse(data);
    if (result.success) return {ok: true, items: /** @type {GoldenItem[]} */ (result.data), errors: []};
    const errors = result.error.issues.map((i) => `${formatPath(data, i.path)}: ${i.message}`);
    return {ok: false, items: [], errors};
}

/**
 * Readable location of an issue: "q017.evidence[0].quote" (question id when well-formed), else "[3].evidence...".
 * @param {unknown} data
 * @param {PropertyKey[]} path
 * @returns {string}
 */
function formatPath(data, path) {
    if (path.length === 0) return "(file)";
    const [first, ...rest] = path;
    const id = Array.isArray(data) && typeof first === "number" ? data[first]?.id : undefined;
    let out = typeof id === "string" && QUESTION_ID.test(id) ? id : `[${String(first)}]`;
    for (const part of rest) out += typeof part === "number" ? `[${part}]` : `.${String(part)}`;
    return out;
}
