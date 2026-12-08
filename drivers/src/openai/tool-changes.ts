/**
 * Append-only tool changes for OpenAI Responses conversations.
 *
 * The cached prompt prefix covers the tool definitions, so a request whose `tools` differ from the previous one's
 * (an agent that unlocks a tool, or drops one) reads nothing from the cache and writes the whole prompt again.
 * OpenAI's prompt-caching guide recommends keeping `tools` as first sent and changing what the model can call by
 * other means:
 *
 * - A new tool is made available by a developer-role `additional_tools` input item at the end of the conversation.
 *   The item stays in the conversation at that position, so later requests replay it unchanged.
 * - A tool the caller no longer offers stays in `tools`, and `tool_choice: allowed_tools` lists the ones it does.
 * - A request without tools keeps the declared ones with `tool_choice: none` instead of converting the tool calls
 *   in the history to text.
 *
 * A tool whose definition changes under the same name is declared again: `tools` becomes the requested set and the
 * `additional_tools` items are dropped, which costs the cache once.
 *
 * https://developers.openai.com/api/docs/guides/prompt-caching ("Manage tools with append-only updates")
 * https://developers.openai.com/api/docs/guides/tools-tool-search ("Add tools at a specific point in the input")
 */

import { isOpenAIGptVersionGTE } from '@llumiverse/common';
import { type ConversationMeta, getConversationMeta, Providers } from '@llumiverse/core';
import type OpenAI from 'openai';

type ResponseInputItem = OpenAI.Responses.ResponseInputItem;
type FunctionTool = OpenAI.Responses.FunctionTool;

/** Tool state stored with the conversation (`_llumiverse_meta.openai_tools`) so later requests replay `tools`. */
export interface OpenAIToolState {
    /** The function tools sent in `tools`, as the request that declared them sent them. */
    declared: FunctionTool[];
    /** Tools made available later by an `additional_tools` item, by name, in the order they were added. */
    added?: Record<string, FunctionTool>;
}

/** Conversation metadata with the OpenAI tool state. */
export interface OpenAIConversationMeta extends ConversationMeta {
    openai_tools?: OpenAIToolState;
}

/**
 * Providers whose Responses endpoint accepts `additional_tools` items: OpenAI documents them, and Microsoft Foundry and
 * Amazon Bedrock (Mantle) accepted them for GPT-5.5 and GPT-6 agents in testing. Azure OpenAI resources and other hosts
 * of the Responses API receive `tools` as requested until they are verified.
 */
const TOOL_CHANGE_PROVIDERS: ReadonlySet<string> = new Set([
    Providers.openai,
    Providers.azure_foundry,
    Providers.bedrock_mantle,
]);

/**
 * Whether a request tracks tool changes. OpenAI documents `additional_tools` alongside tool search, which GPT-5.4 and
 * later support, so earlier models keep receiving `tools` as requested.
 */
export function supportsOpenAIToolChanges(model: string, provider: string): boolean {
    return TOOL_CHANGE_PROVIDERS.has(provider) && isOpenAIGptVersionGTE(model, 5, 4);
}

export function getOpenAIToolState(conversation: unknown): OpenAIToolState | undefined {
    const state = (getConversationMeta(conversation) as OpenAIConversationMeta).openai_tools;
    return Array.isArray(state?.declared) ? state : undefined;
}

export function isOpenAIAdditionalToolsItem(item: unknown): boolean {
    return (item as { type?: unknown } | null)?.type === 'additional_tools';
}

export interface OpenAIToolChanges {
    /** The conversation to send and store: the input, with an `additional_tools` item appended for new tools. */
    input: ResponseInputItem[];
    /** The function tools to send in `tools`. */
    tools: FunctionTool[];
    /** The state to store with the conversation. */
    state: OpenAIToolState;
    /**
     * The names the model may call when narrower than the tools available in the conversation: the requested ones,
     * or none for a request without tools. Undefined when every available tool is requested.
     */
    allowed?: string[];
}

/**
 * The tools to send for a conversation that tracks tool changes, given the tools the caller requests. Returns
 * undefined when the request has no tools and the conversation declared none, so it is sent as before.
 */
export function applyOpenAIToolChanges(
    input: ResponseInputItem[],
    stored: OpenAIToolState | undefined,
    requested: FunctionTool[] | undefined,
): OpenAIToolChanges | undefined {
    const tools = uniqueByName(requested ?? []);
    if (!stored) {
        if (!tools.length) return undefined;
        return { input, tools, state: { declared: tools } };
    }

    const available = availableTools(stored);
    if (
        tools.some((tool) => {
            const current = available.get(tool.name);
            return current !== undefined && !sameDefinition(current, tool);
        })
    ) {
        // A changed definition cannot be appended under the same name: declare the requested tools again.
        return {
            input: input.filter((item) => !isOpenAIAdditionalToolsItem(item)),
            tools,
            state: { declared: tools },
        };
    }

    const added = tools.filter((tool) => !available.has(tool.name));
    const state: OpenAIToolState = added.length
        ? { ...stored, added: { ...stored.added, ...Object.fromEntries(added.map((tool) => [tool.name, tool])) } }
        : stored;
    const next = added.length
        ? [...input, { type: 'additional_tools', role: 'developer', tools: added } as ResponseInputItem]
        : input;
    const requestedNames = new Set(tools.map((tool) => tool.name));
    const narrower = [...availableTools(state).keys()].some((name) => !requestedNames.has(name));
    return {
        input: next,
        tools: stored.declared,
        state,
        ...(narrower && { allowed: tools.map((tool) => tool.name) }),
    };
}

/**
 * The tool choice for a request whose callable tools are narrower than the declared ones: `none` when it allows no
 * tool, a named function as requested, otherwise `allowed_tools` in the requested mode. Hosted tools the request also
 * carries (image generation) stay callable. This translates the requested tool set rather than changing it: the model
 * can call exactly the tools the caller offered.
 */
export function openAIToolChoiceForAllowed(
    toolChoice: OpenAI.Responses.ResponseCreateParams['tool_choice'],
    allowed: string[] | undefined,
    hostedTools: Array<{ type: string }> = [],
): OpenAI.Responses.ResponseCreateParams['tool_choice'] {
    if (!allowed) return toolChoice;
    if (toolChoice === 'none') return 'none';
    if (toolChoice && typeof toolChoice === 'object') return toolChoice;
    const tools = [...allowed.map((name) => ({ type: 'function', name })), ...hostedTools];
    if (!tools.length) return 'none';
    return { type: 'allowed_tools', mode: toolChoice === 'required' ? 'required' : 'auto', tools };
}

/** Every tool the model has been offered in the conversation, by name, with its current definition. */
function availableTools(state: OpenAIToolState): Map<string, FunctionTool> {
    return new Map([
        ...state.declared.map((tool) => [tool.name, tool] as const),
        ...Object.values(state.added ?? {}).map((tool) => [tool.name, tool] as const),
    ]);
}

/** One definition per name, the last one winning, in first-seen order. */
function uniqueByName(tools: FunctionTool[]): FunctionTool[] {
    return [...new Map(tools.map((tool) => [tool.name, tool])).values()];
}

/** Whether two tool definitions are equal, whatever the order of their object keys. */
function sameDefinition(a: FunctionTool, b: FunctionTool): boolean {
    return JSON.stringify(a) === JSON.stringify(b) || canonicalJson(a) === canonicalJson(b);
}

function canonicalJson(value: unknown): string {
    if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
    if (value && typeof value === 'object') {
        const entries = Object.entries(value as Record<string, unknown>)
            .filter(([, v]) => v !== undefined)
            .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
        return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(',')}}`;
    }
    return JSON.stringify(value);
}
