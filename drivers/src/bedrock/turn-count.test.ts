import type { ConverseRequest, ConverseResponse, Message } from '@aws-sdk/client-bedrock-runtime';
import { getConversationMeta } from '@llumiverse/core';
import { describe, expect, it, vi } from 'vitest';
import { BedrockDriver } from './index.js';

const MODEL = 'amazon.nova-pro-v1:0';
const tools = [{ name: 'look', input_schema: { type: 'object' as const, properties: {} } }];
const PLACEHOLDER = '[Image removed from conversation history]';
/** A new image each turn: the stored conversation keeps the bytes as `{ _base64 }`. */
const image = () => ({ format: 'png' as const, source: { bytes: new Uint8Array(2000).fill(7) } });

function reply(message: Message): ConverseResponse {
    return {
        output: { message },
        stopReason: message.content?.some((block) => 'toolUse' in block) ? 'tool_use' : 'end_turn',
        usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
        metrics: { latencyMs: 1 },
    } as ConverseResponse;
}

const answer: Message = { role: 'assistant', content: [{ text: 'Done.' }] };
const toolCall: Message = { role: 'assistant', content: [{ toolUse: { toolUseId: 'c1', name: 'look', input: {} } }] };

/** Runs turns in order, passing each stored conversation (as JSON, as a caller stores it) to the next. */
async function run(
    turns: { prompt: Message; reply: Message }[],
    strip: { stripImagesAfterTurns?: number; stripTextMaxTokens?: number } = { stripImagesAfterTurns: 2 },
): Promise<unknown> {
    const replies = turns.map((turn) => turn.reply);
    const converse = vi.fn(async (_request: ConverseRequest) => reply(replies.shift() as Message));
    const driver = new BedrockDriver({ region: 'us-east-1' });
    Object.defineProperty(driver, 'getExecutor', { value: () => ({ converse, destroy: vi.fn() }) });

    let conversation: unknown;
    for (const turn of turns) {
        const prompt = { modelId: MODEL, messages: [turn.prompt] };
        const options = { model: MODEL, tools, conversation, ...strip };
        conversation = (await driver.requestTextCompletion(prompt, options)).conversation;
        conversation = JSON.parse(JSON.stringify(conversation));
    }
    return conversation;
}

const toolResult = (): Message => ({
    role: 'user',
    content: [{ toolResult: { toolUseId: 'c1', content: [{ image: image() }] } }],
});

describe('Bedrock Converse turn count', () => {
    it('counts turns from the stored conversation', async () => {
        const turns = [1, 2, 3].map((turn) => ({
            prompt: { role: 'user' as const, content: [{ text: `turn ${turn}` }] },
            reply: answer,
        }));
        const conversation = await run(turns);
        expect(getConversationMeta(conversation).turnNumber).toBe(3);
    });

    it('keeps images while the model is still calling tools, then strips them once it answers', async () => {
        const working = [
            { prompt: { role: 'user' as const, content: [{ text: 'Look.' }, { image: image() }] }, reply: toolCall },
            { prompt: toolResult(), reply: toolCall },
            { prompt: toolResult(), reply: toolCall },
        ];
        const midLoop = await run(working);
        expect(getConversationMeta(midLoop).turnNumber).toBe(3);
        expect(JSON.stringify(midLoop)).not.toContain(PLACEHOLDER);
        expect(JSON.stringify(midLoop).match(/_base64/g)).toHaveLength(3);

        const answered = await run([...working, { prompt: toolResult(), reply: answer }]);
        expect(JSON.stringify(answered)).toContain(PLACEHOLDER);
        expect(JSON.stringify(answered)).not.toContain('_base64');
    });

    it('keeps long tool output whole while the model is still calling tools', async () => {
        const output = 'x'.repeat(400);
        const textResult: Message = {
            role: 'user',
            content: [{ toolResult: { toolUseId: 'c1', content: [{ text: output }] } }],
        };
        const working = [
            { prompt: { role: 'user' as const, content: [{ text: 'Read.' }] }, reply: toolCall },
            { prompt: textResult, reply: toolCall },
        ];
        const strip = { stripTextMaxTokens: 10 };
        expect(JSON.stringify(await run(working, strip))).toContain(output);

        const answered = await run([...working, { prompt: textResult, reply: answer }], strip);
        expect(JSON.stringify(answered)).not.toContain(output);
    });
});
