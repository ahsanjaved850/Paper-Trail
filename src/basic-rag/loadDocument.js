import {readFile} from "node:fs/promises";

/**
 * Read a text file from disk.
 * @param {string} filePath - Path to the file. Pass an absolute path (see DOCUMENTS in config.js) so it doesn't depend on the working directory.
 * @returns {Promise<string>} The file contents as UTF-8 text.
 */
export function loadDocument(filePath) {
    return readFile(filePath, "utf-8");
}
