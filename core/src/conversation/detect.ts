import { extractContainer, isRecord, type UnknownRecord } from './helpers.js';
import type { ConversationFormat, ConversationFormatHint, FormatDetectionResult } from './types.js';

function isBedrockBlock(block: UnknownRecord): boolean {
    if (
        'toolUse' in block ||
        'toolResult' in block ||
        'reasoningContent' in block ||
        'cachePoint' in block ||
        'guardContent' in block
    ) {
        return true;
    }
    if (
        (isRecord(block.image) && 'source' in block.image) ||
        (isRecord(block.document) && 'source' in block.document) ||
        (isRecord(block.video) && 'source' in block.video)
    ) {
        return true;
    }
    // Bedrock text blocks are `{ text: '...' }` with no `type` discriminator.
    return typeof block.text === 'string' && block.type === undefined;
}

function isAnthropicBlock(block: UnknownRecord): boolean {
    const type = block.type;
    if (
        type === 'tool_use' ||
        type === 'tool_result' ||
        type === 'thinking' ||
        type === 'redacted_thinking' ||
        type === 'server_tool_use' ||
        type === 'document'
    ) {
        return true;
    }
    if (type === 'image' && isRecord(block.source)) {
        return true;
    }
    return false;
}

function isOpenAIResponsesItem(item: UnknownRecord): boolean {
    const type = item.type;
    if (
        type === 'function_call' ||
        type === 'function_call_output' ||
        type === 'reasoning' ||
        type === 'compaction' ||
        type === 'message'
    ) {
        return true;
    }
    if (Array.isArray(item.content)) {
        for (const raw of item.content) {
            if (!isRecord(raw)) continue;
            if (
                raw.type === 'input_text' ||
                raw.type === 'output_text' ||
                raw.type === 'input_image' ||
                raw.type === 'input_file' ||
                raw.type === 'refusal'
            ) {
                return true;
            }
        }
    }
    return false;
}

function isClaudeToolChangeItem(item: UnknownRecord): boolean {
    return (
        item.role === 'system' &&
        Array.isArray(item.content) &&
        item.content.some((raw) => isRecord(raw) && (raw.type === 'tool_addition' || raw.type === 'tool_removal'))
    );
}

function isOpenAIChatItem(item: UnknownRecord): boolean {
    if (
        item.role === 'tool' ||
        item.role === 'system' ||
        item.role === 'developer' ||
        Array.isArray(item.tool_calls) ||
        Array.isArray(item.toolCalls) ||
        typeof item.tool_call_id === 'string' ||
        typeof item.toolCallId === 'string'
    ) {
        return true;
    }
    if (Array.isArray(item.content)) {
        for (const raw of item.content) {
            if (!isRecord(raw)) continue;
            if (raw.type === 'image_url' || raw.type === 'input_audio') {
                return true;
            }
        }
    }
    return false;
}

function resolveFromHint(
    hint: ConversationFormatHint | undefined,
    containerKind: 'array' | 'wrapped-array' | 'messages-object',
): ConversationFormat | undefined {
    if (!hint) return undefined;
    if (hint.format) return hint.format;

    const optionId = hint.option_id?.toLowerCase() ?? '';
    const provider = hint.provider?.toLowerCase() ?? '';
    const model = hint.model?.toLowerCase() ?? '';

    if (optionId) {
        if (optionId.includes('responses')) return 'openai-responses';
        if (optionId === 'bedrock-claude' || (optionId.includes('bedrock') && !optionId.includes('mantle'))) {
            // Bedrock Converse is used by BedrockDriver (including Claude on Bedrock Converse)
            return containerKind === 'messages-object' ? 'bedrock-converse' : 'anthropic';
        }
        if (optionId.includes('claude') || optionId.includes('anthropic')) return 'anthropic';
        if (optionId.includes('gemini') || optionId.includes('vertex')) return 'gemini';
        if (optionId.includes('openai') || optionId.includes('mistral') || optionId.includes('groq')) {
            return containerKind === 'messages-object' ? 'openai-chat' : 'openai-responses';
        }
    }

    if (provider) {
        if (provider === 'anthropic') return 'anthropic';
        if (provider === 'bedrock') return 'bedrock-converse';
        if (provider === 'bedrock-mantle') return model.includes('claude') ? 'anthropic' : 'openai-chat';
        if (provider === 'vertexai' || provider === 'google') {
            return model.includes('claude') ? 'anthropic' : 'gemini';
        }
        if (provider === 'openai' || provider === 'azure' || provider === 'azure-openai') {
            return containerKind === 'messages-object' ? 'openai-chat' : 'openai-responses';
        }
        if (
            provider === 'mistral' ||
            provider === 'groq' ||
            provider === 'togetherai' ||
            provider === 'xai' ||
            provider === 'openrouter'
        ) {
            return 'openai-chat';
        }
    }

    if (model) {
        if (model.includes('claude')) return 'anthropic';
        if (model.includes('gemini')) return 'gemini';
        if (/(^|\/)(gpt-|o1|o3|o4|codex)/.test(model)) {
            return containerKind === 'messages-object' ? 'openai-chat' : 'openai-responses';
        }
    }

    return undefined;
}

/**
 * Detect which native provider format a stored conversation JSON uses.
 *
 * Uses unmistakable structural markers first and falls back to `hint` when
 * the shape is structurally ambiguous (e.g. plain text-only user/assistant messages).
 */
export function detectConversationFormat(conversation: unknown, hint?: ConversationFormatHint): FormatDetectionResult {
    if (hint?.format) {
        return { format: hint.format, confidence: 'exact' };
    }

    const container = extractContainer(conversation);
    if (!container) {
        return { format: 'unknown', confidence: 'ambiguous' };
    }

    // 1. Container-level exact markers.
    if (isRecord(conversation)) {
        if (conversation._is_openai_chat_completions === true) {
            return { format: 'openai-chat', confidence: 'exact' };
        }
        if (conversation._llumiverse_system !== undefined) {
            return { format: 'gemini', confidence: 'exact' };
        }
        const meta = isRecord(conversation._llumiverse_meta) ? conversation._llumiverse_meta : undefined;
        if (meta && ('claude_tools' in meta || 'claude_thread' in meta)) {
            return { format: 'anthropic', confidence: 'exact' };
        }
        if (typeof conversation.modelId === 'string' && Array.isArray(conversation.messages)) {
            return { format: 'bedrock-converse', confidence: 'exact' };
        }
    }

    // 2. Item-level exact markers.
    let sawAnthropicBlock = false;
    let sawBedrockBlock = false;
    let sawOpenAIChat = false;
    let sawOpenAIResponses = false;
    let sawGemini = false;

    for (const item of container.items) {
        if (Array.isArray(item.parts) || item.role === 'model') {
            sawGemini = true;
            break;
        }
        if (isOpenAIResponsesItem(item)) {
            sawOpenAIResponses = true;
            break;
        }
        // A Claude tool change is a system message holding tool_addition / tool_removal blocks: an Anthropic marker,
        // even once the container's Claude metadata is gone, and not an OpenAI system message.
        if (isClaudeToolChangeItem(item)) {
            sawAnthropicBlock = true;
            continue;
        }
        if (isOpenAIChatItem(item)) {
            sawOpenAIChat = true;
        }
        if (Array.isArray(item.content)) {
            for (const raw of item.content) {
                if (!isRecord(raw)) continue;
                if (isAnthropicBlock(raw)) sawAnthropicBlock = true;
                if (isBedrockBlock(raw)) sawBedrockBlock = true;
            }
        }
    }

    if (sawGemini) return { format: 'gemini', confidence: 'exact' };
    if (sawOpenAIResponses) return { format: 'openai-responses', confidence: 'exact' };
    if (sawBedrockBlock && !sawAnthropicBlock && !sawOpenAIChat) {
        return { format: 'bedrock-converse', confidence: 'exact' };
    }
    if (sawAnthropicBlock && !sawBedrockBlock && !sawOpenAIChat) {
        return { format: 'anthropic', confidence: 'exact' };
    }
    if (sawOpenAIChat && !sawAnthropicBlock && !sawBedrockBlock) {
        return { format: 'openai-chat', confidence: 'exact' };
    }

    // 3. System field structure on `{ messages, system }` objects.
    if (isRecord(conversation) && Array.isArray(conversation.system) && conversation.system.length > 0) {
        const firstSys = conversation.system.find(isRecord);
        if (firstSys) {
            if (firstSys.type === 'text') {
                return { format: 'anthropic', confidence: 'inferred' };
            }
            if (typeof firstSys.text === 'string' && firstSys.type === undefined) {
                return { format: 'bedrock-converse', confidence: 'inferred' };
            }
        }
    }

    // 4. Ambiguous text-only or empty conversation — resolve with caller hint if available.
    const hinted = resolveFromHint(hint, container.kind);
    if (hinted) {
        return { format: hinted, confidence: 'inferred' };
    }

    // Check if items look like `{ role, content: [{ type: 'text', text }] }` inside `{ messages }` (usually Anthropic).
    const candidates: ConversationFormat[] =
        container.kind === 'messages-object'
            ? ['anthropic', 'openai-chat', 'bedrock-converse']
            : ['openai-responses', 'openai-chat', 'gemini'];

    return {
        format: 'unknown',
        confidence: 'ambiguous',
        candidates,
    };
}
