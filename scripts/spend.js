// `npm run spend`: print the total of every paid API call recorded in .cache/spend.jsonl (PRD G6, C1).
// Offline and key-free: it only reads the ledger. A missing ledger means nothing was spent ($0.00).
//
//   npm run spend            human-readable totals (overall, today, by caller, by model)
//   npm run spend -- --json  the same summary as JSON

import {formatSpendReport, summarizeSpend} from "../src/papertrail/spendGuard.js";

function main() {
    try {
        const summary = summarizeSpend();
        if (process.argv.includes("--json")) {
            console.log(JSON.stringify(summary, null, 2));
        } else {
            console.log(formatSpendReport(summary));
        }
        // Unreadable ledger lines mean the total may be too low: exit non-zero so scripts notice.
        if (summary.malformed > 0) process.exitCode = 1;
    } catch (err) {
        console.error(`spend: ${err instanceof Error ? err.message : String(err)}`);
        process.exitCode = 1;
    }
}

main();
