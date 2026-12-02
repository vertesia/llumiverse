import type { JSONValue, Logger } from '@llumiverse/common';
import { jsonrepair } from 'jsonrepair';

/** Tags around the prompt copy of a result schema; drivers build the instruction from these. */
export const RESULT_SCHEMA_OPEN_TAG = '<response_schema>';
export const RESULT_SCHEMA_CLOSE_TAG = '</response_schema>';

/**
 * The answer in a reply to the prompt copy of a result schema, which asks for JSON "between the <response_schema>
 * tags". Models sometimes echo the schema block before the answer (`<response_schema>{schema}</response_schema>
 * {answer}`), so taking the first `{` to the last `}` spans both objects; the answer follows the last closing tag.
 * A reply that wraps its answer in the tags already parses without this.
 */
function textAfterEchoedResultSchema(text: string): string | undefined {
    const close = text.lastIndexOf(RESULT_SCHEMA_CLOSE_TAG);
    if (close === -1) return undefined;
    const after = text.slice(close + RESULT_SCHEMA_CLOSE_TAG.length);
    return after.includes('{') ? after : undefined;
}

function extractJsonFromText(text: string): string {
    const start = text.indexOf('{');
    const end = text.lastIndexOf('}');
    return text.substring(start, end + 1);
}

export function extractAndParseJSON(text: string): JSONValue {
    try {
        return parseJSON(extractJsonFromText(text));
    } catch (error: unknown) {
        // Only a reply that fails to parse is read again past an echoed schema block, so every reply that parses
        // today is unchanged.
        const answer = textAfterEchoedResultSchema(text);
        if (answer === undefined) throw error;
        try {
            return parseJSON(extractJsonFromText(answer));
        } catch {
            // The original error describes the whole reply, which is what the caller sees.
            throw error;
        }
    }
}

/**
 * Whether the arguments of the last tool call of a cut-off response can be trusted. They must be a complete JSON
 * object with at least one property: some OpenAI-compatible gateways answer a call cut off before its arguments
 * with `{}`, which parses but is not what the model wrote. A call that really takes no arguments and still ends a
 * cut-off response is left out too; the caller asks the model to continue, and the call is made again.
 */
export function isCompleteCutOffToolArguments(text: unknown): boolean {
    if (!isJSONObjectText(text)) return false;
    return Object.keys(JSON.parse(text as string) as object).length > 0;
}

/**
 * Whether text is a complete JSON object, parsed strictly. Unlike {@link parseJSON} it never repairs the text, so
 * tool-call arguments that were cut off do not count as complete.
 */
export function isJSONObjectText(text: unknown): boolean {
    if (typeof text !== 'string') return false;
    try {
        const parsed: unknown = JSON.parse(text);
        return !!parsed && typeof parsed === 'object' && !Array.isArray(parsed);
    } catch {
        return false;
    }
}

export function parseJSON(text: string): JSONValue {
    text = text.trim();
    try {
        return JSON.parse(text);
    } catch (err: unknown) {
        // use a relaxed parser
        try {
            return JSON.parse(jsonrepair(text));
        } catch {
            // throw the original error
            throw err;
        }
    }
}

/** How a tool call's arguments read once parsed: the parsed value, or the raw text and why it did not parse. */
export interface ParsedToolArguments {
    tool_input: unknown;
    tool_input_raw?: string;
    tool_input_error?: string;
}

/**
 * The parser's message without the text it quotes. V8 echoes part of the input in some messages
 * (`Unexpected token 'a', "abc..." is not valid JSON`), and tool arguments may hold user data.
 */
export function describeToolArgumentsParseError(error: unknown): string {
    const message = error instanceof Error ? error.message : String(error);
    return message.replace(/, ".*" is not valid JSON$/s, ' (not valid JSON)');
}

/**
 * Parse the JSON arguments of a tool call. Arguments that are not valid JSON are not an error: the call is kept with
 * `tool_input: null`, the text as the model wrote it in `tool_input_raw` and the parser's message in
 * `tool_input_error`, so the caller can tell the model what was wrong instead of losing the call. Never repaired,
 * because a tool must not run with arguments the model did not write. Empty text is a call without arguments.
 */
export function parseToolArguments(raw: string): ParsedToolArguments {
    // Some providers send a call that takes no arguments with empty argument text.
    if (raw.trim() === '') return { tool_input: {} };
    try {
        return { tool_input: JSON.parse(raw) };
    } catch (error: unknown) {
        return { tool_input: null, tool_input_raw: raw, tool_input_error: describeToolArgumentsParseError(error) };
    }
}

/** Warn that a tool call's arguments were not valid JSON. Logs the call and the error, never the argument text. */
export function logMalformedToolArguments(
    logger: Logger | undefined,
    tool: { id: string; tool_name: string; tool_input_raw?: string; tool_input_error?: string },
    context: { provider: string; model: string; streaming: boolean },
): void {
    logger?.warn(
        {
            ...context,
            tool_use_id: tool.id,
            tool_name: tool.tool_name,
            argument_chars: tool.tool_input_raw?.length ?? 0,
            error: tool.tool_input_error,
        },
        `[${context.provider}] Tool call "${tool.tool_name || 'unknown'}" (${tool.id}) has arguments that are not ` +
            `valid JSON: ${tool.tool_input_error}`,
    );
}
