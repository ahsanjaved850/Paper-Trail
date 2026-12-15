import {getOpenAI} from "./clients.js";
import {CHAT_MODEL} from "./config.js";

export async function generateResponse(context, query) {
    const response = await getOpenAI().responses.create({
        model: CHAT_MODEL,
        instructions: `You are a helpful assistant. Answer the query using ONLY the context provided. If the context does not contain the answer, reply exactly "I don't know" and nothing else. Otherwise, for each context entry you used, cite its file path and paragraph number, e.g. (src/docs/altman.txt, Paragraph 5).`,
        input: `Context: ${context}\n\nQuery: ${query}`,
    });

    return response.output_text;
}
