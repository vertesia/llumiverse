import { type ExecutionOptions, PromptRole, type PromptSegment } from '@llumiverse/core';
import { describe, expect, it } from 'vitest';
import { formatConversePrompt } from '../bedrock/converse.js';
import {
    type OpenAIChatCompletionsPayload,
    OpenAIChatCompletionsProtocol,
    type OpenAIChatCompletionsResponse,
} from '../openai/openai_chat_completions.js';
import { formatOpenAILikeMultimodalPrompt } from '../openai/openai_format.js';
import type { VertexAIDriver } from '../vertexai/index.js';
import { GeminiModelDefinition } from '../vertexai/models/gemini.js';
import { formatClaudePrompt, getClaudePayload } from './claude-messages.js';

class TestChatProtocol extends OpenAIChatCompletionsProtocol<undefined> {
    constructor() {
        super({ modelName: 'test/model' });
    }
    protected async postChatCompletion(
        _driver: undefined,
        _payload: OpenAIChatCompletionsPayload,
        _options: ExecutionOptions,
    ): Promise<OpenAIChatCompletionsResponse> {
        throw new Error('not used');
    }
    protected async postChatCompletionStream(): Promise<ReadableStream> {
        throw new Error('not used');
    }
}

const multiTurnSegments: PromptSegment[] = [
    { role: PromptRole.system, content: 'You are a helpful coding assistant.' },
    { role: PromptRole.user, content: 'Inspect package.json and tsconfig.json' },
    {
        role: PromptRole.assistant,
        content: '',
        tool_use: [
            { id: 'call_1', tool_name: 'read_file', tool_input: { path: 'package.json' } },
            { id: 'call_2', tool_name: 'read_file', tool_input: { path: 'tsconfig.json' } },
        ],
    },
    { role: PromptRole.tool, tool_use_id: 'call_1', content: '{"name":"app"}' },
    { role: PromptRole.tool, tool_use_id: 'call_2', content: '{"compilerOptions":{}}' },
    {
        role: PromptRole.assistant,
        content: 'Let me check index.ts as well.',
        tool_use: [{ id: 'call_3', tool_name: 'read_file', tool_input: { path: 'src/index.ts' } }],
    },
    { role: PromptRole.tool, tool_use_id: 'call_3', content: 'export const ok = true;' },
];

describe('PromptSegment.tool_use native replay across drivers', () => {
    it('formats assistant tool_calls and tool results for OpenAI Chat Completions', async () => {
        const protocol = new TestChatProtocol();
        const prompt = await protocol.createPrompt(undefined, multiTurnSegments, { model: 'gpt-4o' });

        expect(prompt.messages).toEqual([
            { role: 'system', content: 'You are a helpful coding assistant.' },
            { role: 'user', content: 'Inspect package.json and tsconfig.json' },
            {
                role: 'assistant',
                content: null,
                tool_calls: [
                    {
                        id: 'call_1',
                        type: 'function',
                        function: { name: 'read_file', arguments: '{"path":"package.json"}' },
                    },
                    {
                        id: 'call_2',
                        type: 'function',
                        function: { name: 'read_file', arguments: '{"path":"tsconfig.json"}' },
                    },
                ],
            },
            { role: 'tool', tool_call_id: 'call_1', content: '{"name":"app"}' },
            { role: 'tool', tool_call_id: 'call_2', content: '{"compilerOptions":{}}' },
            {
                role: 'assistant',
                content: 'Let me check index.ts as well.',
                tool_calls: [
                    {
                        id: 'call_3',
                        type: 'function',
                        function: { name: 'read_file', arguments: '{"path":"src/index.ts"}' },
                    },
                ],
            },
            { role: 'tool', tool_call_id: 'call_3', content: 'export const ok = true;' },
        ]);
    });

    it('formats assistant function_call items and function_call_output for OpenAI Responses', async () => {
        const items = await formatOpenAILikeMultimodalPrompt(multiTurnSegments, { model: 'gpt-5.4' });

        expect(items).toEqual([
            { type: 'message', role: 'system', content: 'You are a helpful coding assistant.' },
            {
                type: 'message',
                role: 'user',
                content: [{ type: 'input_text', text: 'Inspect package.json and tsconfig.json' }],
            },
            { type: 'function_call', call_id: 'call_1', name: 'read_file', arguments: '{"path":"package.json"}' },
            { type: 'function_call', call_id: 'call_2', name: 'read_file', arguments: '{"path":"tsconfig.json"}' },
            { type: 'function_call_output', call_id: 'call_1', output: '{"name":"app"}' },
            { type: 'function_call_output', call_id: 'call_2', output: '{"compilerOptions":{}}' },
            { type: 'message', role: 'assistant', content: 'Let me check index.ts as well.' },
            { type: 'function_call', call_id: 'call_3', name: 'read_file', arguments: '{"path":"src/index.ts"}' },
            { type: 'function_call_output', call_id: 'call_3', output: 'export const ok = true;' },
        ]);
    });

    it('formats assistant tool_use and coalesced tool_result blocks for Claude Messages', async () => {
        const options: ExecutionOptions = {
            model: 'claude-sonnet-4-6',
            tools: [
                {
                    name: 'read_file',
                    description: 'Read a file',
                    input_schema: { type: 'object', properties: { path: { type: 'string' } } },
                },
            ],
        };
        const prompt = await formatClaudePrompt(multiTurnSegments, options);
        const { payload } = getClaudePayload(options, prompt);

        expect(payload.messages).toEqual([
            { role: 'user', content: [{ type: 'text', text: 'Inspect package.json and tsconfig.json' }] },
            {
                role: 'assistant',
                content: [
                    { type: 'tool_use', id: 'call_1', name: 'read_file', input: { path: 'package.json' } },
                    { type: 'tool_use', id: 'call_2', name: 'read_file', input: { path: 'tsconfig.json' } },
                ],
            },
            {
                role: 'user',
                content: [
                    { type: 'tool_result', tool_use_id: 'call_1', content: [{ type: 'text', text: '{"name":"app"}' }] },
                    {
                        type: 'tool_result',
                        tool_use_id: 'call_2',
                        content: [{ type: 'text', text: '{"compilerOptions":{}}' }],
                    },
                ],
            },
            {
                role: 'assistant',
                content: [
                    { type: 'text', text: 'Let me check index.ts as well.' },
                    { type: 'tool_use', id: 'call_3', name: 'read_file', input: { path: 'src/index.ts' } },
                ],
            },
            {
                role: 'user',
                content: [
                    {
                        type: 'tool_result',
                        tool_use_id: 'call_3',
                        content: [{ type: 'text', text: 'export const ok = true;' }],
                    },
                ],
            },
        ]);
    });

    it('formats assistant toolUse and coalesced toolResult blocks for Bedrock Converse', async () => {
        const prompt = await formatConversePrompt(multiTurnSegments, {
            model: 'amazon.nova-pro-v1:0',
        } as ExecutionOptions);

        expect(prompt.messages).toEqual([
            { role: 'user', content: [{ text: 'Inspect package.json and tsconfig.json' }] },
            {
                role: 'assistant',
                content: [
                    { toolUse: { toolUseId: 'call_1', name: 'read_file', input: { path: 'package.json' } } },
                    { toolUse: { toolUseId: 'call_2', name: 'read_file', input: { path: 'tsconfig.json' } } },
                ],
            },
            {
                role: 'user',
                content: [
                    { toolResult: { toolUseId: 'call_1', content: [{ text: '{"name":"app"}' }] } },
                    { toolResult: { toolUseId: 'call_2', content: [{ text: '{"compilerOptions":{}}' }] } },
                ],
            },
            {
                role: 'assistant',
                content: [
                    { text: 'Let me check index.ts as well.' },
                    { toolUse: { toolUseId: 'call_3', name: 'read_file', input: { path: 'src/index.ts' } } },
                ],
            },
            {
                role: 'user',
                content: [{ toolResult: { toolUseId: 'call_3', content: [{ text: 'export const ok = true;' }] } }],
            },
        ]);
    });

    it('formats assistant functionCall parts and resolves tool names for Gemini', async () => {
        const modelDef = new GeminiModelDefinition('publishers/google/models/gemini-2.5-flash');
        const driver = {
            logger: { warn: () => {}, info: () => {}, error: () => {}, debug: () => {} },
        } as unknown as VertexAIDriver;

        const prompt = await modelDef.createPrompt(driver, multiTurnSegments, {
            model: 'publishers/google/models/gemini-2.5-flash',
        } as ExecutionOptions);

        expect(prompt.contents).toEqual([
            { role: 'user', parts: [{ text: 'Inspect package.json and tsconfig.json' }] },
            {
                role: 'model',
                parts: [
                    { functionCall: { id: 'call_1', name: 'read_file', args: { path: 'package.json' } } },
                    { functionCall: { id: 'call_2', name: 'read_file', args: { path: 'tsconfig.json' } } },
                ],
            },
            {
                role: 'user',
                parts: [
                    {
                        functionResponse: {
                            id: 'call_1',
                            name: 'read_file',
                            response: { name: 'app' },
                        },
                    },
                ],
            },
            {
                role: 'user',
                parts: [
                    {
                        functionResponse: {
                            id: 'call_2',
                            name: 'read_file',
                            response: { compilerOptions: {} },
                        },
                    },
                ],
            },
            {
                role: 'model',
                parts: [
                    { text: 'Let me check index.ts as well.' },
                    { functionCall: { id: 'call_3', name: 'read_file', args: { path: 'src/index.ts' } } },
                ],
            },
            {
                role: 'user',
                parts: [
                    {
                        functionResponse: {
                            id: 'call_3',
                            name: 'read_file',
                            response: { output: 'export const ok = true;' },
                        },
                    },
                ],
            },
        ]);
    });
});
