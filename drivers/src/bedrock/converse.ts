import {
    type ContentBlock,
    ConversationRole,
    type ConverseRequest,
    type Message,
    type SystemContentBlock,
    type ToolResultContentBlock,
} from '@aws-sdk/client-bedrock-runtime';
import { JSON_SCHEMA_INSTRUCTION_PREFIX, TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX } from '@llumiverse/common';
import {
    type DataSource,
    type ExecutionOptions,
    PromptRole,
    type PromptSegment,
    type ReplayedToolNames,
    readStreamAsString,
    readStreamAsUint8Array,
} from '@llumiverse/core';
import { boundedAudioStream } from '../shared/audio.js';
import { isAmazonS3Hostname, parseS3UrlToUri } from './s3.js';

export function supportsConverseOutputConfig(model: string): boolean {
    const normalized = model.toLowerCase();

    // These Converse families reject outputConfig and must keep prompt-guided schemas.
    if (
        normalized.includes('claude') ||
        normalized.includes('ai21.') ||
        normalized.includes('amazon.nova') ||
        normalized.includes('cohere.') ||
        normalized.includes('meta.llama') ||
        normalized.includes('deepseek.r1') ||
        normalized.includes('writer.palmyra-x')
    ) {
        return false;
    }

    // Older Mistral generations reject outputConfig. New model families inherit
    // the native structured-output behavior verified on the current generation.
    if (
        normalized.includes('mistral.mistral-7b-') ||
        normalized.includes('mistral.mixtral-') ||
        normalized.includes('mistral.mistral-large-2402') ||
        normalized.includes('mistral.mistral-small-2402') ||
        normalized.includes('mistral.pixtral-large-2502')
    ) {
        return false;
    }

    return !normalized.includes('google.gemma-3-4b');
}

export function shouldIncludeSchemaInConversePrompt(model: string): boolean {
    const normalized = model.toLowerCase();
    return !supportsConverseOutputConfig(normalized) || normalized.includes('minimax.minimax-m2.5');
}

function roleConversion(role: PromptRole): ConversationRole {
    return role === PromptRole.assistant ? ConversationRole.ASSISTANT : ConversationRole.USER;
}

type BedrockImageFormat = 'png' | 'jpeg' | 'gif' | 'webp';
const BEDROCK_IMAGE_FORMATS = new Set<string>(['png', 'jpeg', 'gif', 'webp']);
const mimeToImageMap: Record<string, BedrockImageFormat> = {
    'image/png': 'png',
    'image/jpeg': 'jpeg',
    'image/gif': 'gif',
    'image/webp': 'webp',
};
function mimeToImageType(mime: string): BedrockImageFormat {
    const mapped = mimeToImageMap[mime];
    if (mapped) return mapped;
    if (mime.startsWith('image/')) {
        const subtype = mime.split('/')[1];
        if (subtype && BEDROCK_IMAGE_FORMATS.has(subtype)) {
            return subtype as BedrockImageFormat;
        }
    }
    return 'png';
}

type BedrockDocFormat = 'pdf' | 'csv' | 'doc' | 'docx' | 'xls' | 'xlsx' | 'html' | 'txt' | 'md';
const BEDROCK_DOC_FORMATS = new Set<string>(['pdf', 'csv', 'doc', 'docx', 'xls', 'xlsx', 'html', 'txt', 'md']);
const mimeToDocMap: Record<string, BedrockDocFormat> = {
    'application/pdf': 'pdf',
    'text/csv': 'csv',
    'application/msword': 'doc',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
    'application/vnd.ms-excel': 'xls',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',
    'text/html': 'html',
    'text/plain': 'txt',
    'text/markdown': 'md',
};
function mimeToDocType(mime: string): BedrockDocFormat {
    // 1. Exact map lookup (handles complex MIME types like vnd.openxmlformats-*)
    const mapped = mimeToDocMap[mime];
    if (mapped) return mapped;
    // 2. Fallback: extract subtype for simple application/ or text/ MIME types
    if (mime.startsWith('application/') || mime.startsWith('text/')) {
        const subtype = mime.split('/')[1];
        if (subtype && BEDROCK_DOC_FORMATS.has(subtype)) {
            return subtype as BedrockDocFormat;
        }
    }
    return 'txt';
}
type BedrockVideoFormat = 'mov' | 'mkv' | 'mp4' | 'webm' | 'flv' | 'mpeg' | 'mpg' | 'wmv' | 'three_gp';
const BEDROCK_VIDEO_FORMATS = new Set<string>(['mov', 'mkv', 'mp4', 'webm', 'flv', 'mpeg', 'mpg', 'wmv', 'three_gp']);
const mimeToVideoMap: Record<string, BedrockVideoFormat> = {
    'video/quicktime': 'mov',
    'video/x-matroska': 'mkv',
    'video/mp4': 'mp4',
    'video/webm': 'webm',
    'video/x-flv': 'flv',
    'video/mpeg': 'mpeg',
    'video/x-ms-wmv': 'wmv',
    'video/3gpp': 'three_gp',
};
function mimeToVideoType(mime: string): BedrockVideoFormat {
    const mapped = mimeToVideoMap[mime];
    if (mapped) return mapped;
    if (mime.startsWith('video/')) {
        const subtype = mime.split('/')[1];
        if (subtype && BEDROCK_VIDEO_FORMATS.has(subtype)) {
            return subtype as BedrockVideoFormat;
        }
    }
    return 'mp4';
}

type BedrockAudioFormat =
    | 'aac'
    | 'flac'
    | 'm4a'
    | 'mka'
    | 'mkv'
    | 'mp3'
    | 'mp4'
    | 'mpeg'
    | 'mpga'
    | 'ogg'
    | 'opus'
    | 'pcm'
    | 'wav'
    | 'webm'
    | 'x-aac';
const mimeToAudioMap: Record<string, BedrockAudioFormat> = {
    'audio/aac': 'aac',
    'audio/flac': 'flac',
    'audio/mp4': 'mp4',
    'audio/mpeg': 'mp3',
    'audio/ogg': 'ogg',
    'audio/opus': 'opus',
    'audio/wav': 'wav',
    'audio/webm': 'webm',
    'audio/x-aac': 'x-aac',
    'audio/x-m4a': 'm4a',
    'audio/x-matroska': 'mka',
};
function mimeToAudioType(mime: string): BedrockAudioFormat {
    return mimeToAudioMap[mime] ?? 'mp3';
}

/**
 * Cleans a filename to conform to Bedrock's restrictions:
 * - Alphanumeric characters, whitespace, hyphens, parentheses, square brackets.
 * - No more than one consecutive whitespace character.
 * - Decodes URI components (e.g., %20 -> space).
 */
function cleanBedrockFilename(name: string | undefined): string | undefined {
    if (!name) return name;

    try {
        // Decode URI components like %20
        name = decodeURIComponent(name);
    } catch {
        // Ignore decoding errors
    }

    return name
        .replace(/[^\w\s\-()[\]]/g, ' ') // Replace invalid characters with space
        .replace(/\s+/g, ' ') // Collapse consecutive whitespaces
        .trim();
}

type FileProcessingMode = 'content' | 'tool';

async function processFile<T extends FileProcessingMode>(
    f: DataSource,
    mode: T,
): Promise<T extends 'content' ? ContentBlock : ToolResultContentBlock> {
    const source = () => f.getStream();

    //Image file - "png" | "jpeg" | "gif" | "webp"
    if (f.mime_type?.startsWith('image')) {
        const imageBlock = {
            image: {
                format: mimeToImageType(f.mime_type),
                source: { bytes: await readStreamAsUint8Array(await source()) },
            },
        };

        return mode === 'content'
            ? (imageBlock satisfies ContentBlock.ImageMember)
            : (imageBlock satisfies ToolResultContentBlock.ImageMember);
    }
    //Document file - "pdf | csv | doc | docx | xls | xlsx | html | txt | md"
    else if (f.mime_type && (f.mime_type.startsWith('text') || f.mime_type?.startsWith('application'))) {
        // Handle JSON files specially
        if (f.mime_type === 'application/json' || f.name?.endsWith('.json')) {
            const jsonContent = await readStreamAsString(await source());
            try {
                const parsedJson = JSON.parse(jsonContent);
                if (mode === 'tool') {
                    return { json: parsedJson } satisfies ToolResultContentBlock.JsonMember as T extends 'content'
                        ? ContentBlock
                        : ToolResultContentBlock;
                } else {
                    // ContentBlock doesn't support JSON, so treat as text
                    return { text: jsonContent } satisfies ContentBlock.TextMember;
                }
            } catch {
                const textBlock = { text: jsonContent };
                return mode === 'content'
                    ? (textBlock satisfies ContentBlock.TextMember)
                    : (textBlock satisfies ToolResultContentBlock.TextMember);
            }
        } else {
            const documentBlock = {
                document: {
                    format: mimeToDocType(f.mime_type),
                    name: cleanBedrockFilename(f.name),
                    source: { bytes: await readStreamAsUint8Array(await source()) },
                },
            };

            return mode === 'content'
                ? (documentBlock satisfies ContentBlock.DocumentMember)
                : (documentBlock satisfies ToolResultContentBlock.DocumentMember);
        }
    }
    //Video file - "mov | mkv | mp4 | webm | flv | mpeg | mpg | wmv | three_gp"
    else if (f.mime_type?.startsWith('video')) {
        let url_string = await f.getURL();
        let url_format = new URL(url_string);
        if (isAmazonS3Hostname(url_format.hostname)) {
            //Convert to s3:// format
            const parsedUrl = parseS3UrlToUri(new URL(url_string));
            url_string = parsedUrl;
            url_format = new URL(parsedUrl);
        }

        const videoBlock =
            url_format.protocol === 's3:'
                ? {
                      video: {
                          format: mimeToVideoType(f.mime_type),
                          source: {
                              s3Location: {
                                  uri: url_string, //S3 URL
                                  //bucketOwner:  We don't have this additional information.
                              },
                          },
                      },
                  }
                : {
                      video: {
                          format: mimeToVideoType(f.mime_type),
                          source: { bytes: await readStreamAsUint8Array(await source()) },
                      },
                  };

        return mode === 'content'
            ? (videoBlock satisfies ContentBlock.VideoMember)
            : (videoBlock satisfies ToolResultContentBlock.VideoMember);
    }
    // Audio is a first-class Converse content block. Treating it as UTF-8 corrupts binary speech inputs.
    else if (f.mime_type?.startsWith('audio')) {
        if (mode === 'tool') {
            throw new Error('Bedrock Converse does not support audio blocks in tool results');
        }
        let urlString = await f.getURI();
        let url = new URL(urlString);
        if (isAmazonS3Hostname(url.hostname)) {
            urlString = parseS3UrlToUri(url);
            url = new URL(urlString);
        }
        const audioBlock =
            url.protocol === 's3:'
                ? {
                      audio: {
                          format: mimeToAudioType(f.mime_type),
                          source: { s3Location: { uri: urlString } },
                      },
                  }
                : {
                      audio: {
                          format: mimeToAudioType(f.mime_type),
                          source: {
                              bytes: await readStreamAsUint8Array(boundedAudioStream(await source(), 25_000_000)),
                          },
                      },
                  };
        return audioBlock satisfies ContentBlock.AudioMember as T extends 'content'
            ? ContentBlock
            : ToolResultContentBlock;
    }
    //Fallback, send as text
    else {
        const textBlock = { text: await readStreamAsString(await source()) };
        return mode === 'content'
            ? (textBlock satisfies ContentBlock.TextMember)
            : (textBlock satisfies ToolResultContentBlock.TextMember);
    }
}

async function processFileToContentBlock(f: DataSource): Promise<ContentBlock> {
    try {
        return processFile(f, 'content');
    } catch (error) {
        throw new Error(
            `Failed to process file ${f.name} for prompt: ${error instanceof Error ? error.message : String(error)}`,
        );
    }
}

async function processFileToToolContentBlock(f: DataSource): Promise<ToolResultContentBlock> {
    try {
        return processFile(f, 'tool');
    } catch (error) {
        throw new Error(
            `Failed to process file ${f.name} for tool response: ${error instanceof Error ? error.message : String(error)}`,
        );
    }
}

export function converseConcatMessages(messages: Message[] | undefined): Message[] {
    if (!messages || messages.length === 0) return [];

    const needsMerging = messages.some(
        (message, i) => i < messages.length - 1 && message.role === messages[i + 1].role,
    );
    // If no merging needed, return original array
    if (!needsMerging) {
        return messages;
    }

    const result: Message[] = [];
    let currentMessage = { ...messages[0] };
    for (let i = 1; i < messages.length; i++) {
        if (currentMessage.role === messages[i].role) {
            // Same role - concatenate content
            currentMessage.content = (currentMessage.content || []).concat(...(messages[i].content || []));
        } else {
            // Different role - push current and start new
            result.push(currentMessage);
            currentMessage = { ...messages[i] };
        }
    }

    result.push(currentMessage);
    return result;
}

/**
 * Remove what the Converse API rejects outright: blank text blocks and messages left with no content.
 * A response the model ends without output (e.g. a `content_filtered` stop) would otherwise be stored
 * as an empty assistant turn and fail every later request with a ValidationException. Dropping a
 * message can leave two same-role messages adjacent, so they are merged afterwards.
 */
export function sanitizeConverseMessages(messages: Message[]): Message[] {
    const kept: Message[] = [];
    let changed = false;
    for (const message of messages) {
        const content = message.content?.filter((block) => block.text === undefined || block.text.trim().length > 0);
        if (!content?.length) {
            changed = true;
            continue;
        }
        if (content.length === message.content?.length) {
            kept.push(message);
        } else {
            changed = true;
            kept.push({ ...message, content });
        }
    }
    return converseConcatMessages(changed ? kept : messages);
}

/**
 * Give every replayed toolUse block a name Converse accepts (`[a-zA-Z0-9_-]{1,64}`), without touching the
 * caller's messages. toolResult blocks pair by toolUseId and carry no name.
 */
export function sanitizeConverseToolUseNames(messages: Message[], names: ReplayedToolNames): Message[] {
    return messages.map((message) => {
        if (!message.content?.some((block) => block.toolUse)) return message;
        return {
            ...message,
            content: message.content.map((block): ContentBlock => {
                if (!block.toolUse) return block;
                const name = names.safe(block.toolUse.name);
                return name === block.toolUse.name ? block : { toolUse: { ...block.toolUse, name } };
            }),
        };
    });
}

/** Keep tool images visible on models that only accept them as ordinary user content. */
export function relocateConverseToolImages(messages: Message[], model: string): Message[] {
    // AWS only documents nested tool-result images for Nova and Claude.
    // https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolResultContentBlock.html
    if (model.includes('anthropic.claude') || model.includes('amazon.nova')) return messages;

    return messages.map((message) => {
        if (message.role !== ConversationRole.USER) return message;
        const attachments: ContentBlock[] = [];
        const content = message.content?.map((block) => {
            const result = block.toolResult;
            if (!result?.content?.some((part) => part.image)) return block;

            const remaining: ToolResultContentBlock[] = [];
            for (const part of result.content) {
                if (part.image) {
                    attachments.push({ text: `Image from tool result ${result.toolUseId}:` }, { image: part.image });
                } else {
                    remaining.push(part);
                }
            }
            // Image-only results still need a nonempty content array for tool pairing.
            if (remaining.length === 0) remaining.push({ text: 'See the attached tool-result image(s).' });
            return { toolResult: { ...result, content: remaining } } satisfies ContentBlock;
        });
        // Append after all tool results so parallel tool calls stay together. Do not mutate
        // stored history: the same conversation may subsequently be used with another model.
        return attachments.length ? { ...message, content: [...(content ?? []), ...attachments] } : message;
    });
}

export function converseSystemToMessages(system: SystemContentBlock[]): Message {
    return {
        content: [
            {
                text: system
                    .map((system) => system.text)
                    .join('\n')
                    .trim(),
            },
        ],
        role: ConversationRole.USER,
    };
}

export function converseRemoveJSONprefill(messages: Message[] | undefined): Message[] {
    //Remove the "```json" stop message
    if (messages && messages.length > 0) {
        if (messages[messages.length - 1].content?.[0].text === '```json') {
            messages.pop();
        }
    }
    return messages ?? [];
}

export function converseJSONprefill(messages: Message[] | undefined): Message[] {
    if (!messages) {
        messages = [];
    }

    //prefill the json
    messages.push({
        content: [{ text: '```json' }],
        role: ConversationRole.ASSISTANT,
    });
    return messages;
}

// Used to ignore unsupported roles. Typically these are things like image specific roles.
const unsupportedRoles = [PromptRole.negative, PromptRole.mask];

export async function formatConversePrompt(
    segments: PromptSegment[],
    options: ExecutionOptions,
): Promise<ConverseRequest> {
    //Non-const for concat
    let system: SystemContentBlock.TextMember[] | undefined = [];
    const safety: Message[] = [];
    let messages: Message[] = [];

    for (const segment of segments) {
        // Role dependent processing
        if (segment.role === PromptRole.system) {
            system.push({ text: segment.content });
        } else if (segment.role === PromptRole.tool) {
            if (!segment.tool_use_id) {
                throw new Error('Tool use ID is required for tool segments');
            }
            //Tool use results (i.e. the model has requested a tool and this it the answer to that request)
            const toolContentBlocks: ToolResultContentBlock[] = [];
            //Text segments
            if (segment.content) {
                toolContentBlocks.push({ text: segment.content });
            }
            //Handle attached files
            for (const file of segment.files ?? []) {
                toolContentBlocks.push(await processFileToToolContentBlock(file));
            }
            // Bedrock requires at least one content block in toolResult
            if (toolContentBlocks.length === 0) {
                toolContentBlocks.push({ text: '[No output]' });
            }
            messages.push({
                content: [
                    {
                        toolResult: {
                            toolUseId: segment.tool_use_id,
                            content: toolContentBlocks,
                        },
                    },
                ],
                role: ConversationRole.USER,
            });
        } else if (!unsupportedRoles.includes(segment.role)) {
            //User, Assistant or safety roles
            const contentBlocks: ContentBlock[] = [];
            //Text segments
            if (segment.content) {
                contentBlocks.push({ text: segment.content });
            }
            //Handle attached files
            for (const file of segment.files ?? []) {
                contentBlocks.push(await processFileToContentBlock(file));
            }
            if (segment.role === PromptRole.assistant && segment.tool_use?.length) {
                for (const tu of segment.tool_use) {
                    const input =
                        tu.tool_input && typeof tu.tool_input === 'object' && !Array.isArray(tu.tool_input)
                            ? tu.tool_input
                            : tu.tool_input !== undefined
                              ? { value: tu.tool_input }
                              : {};
                    contentBlocks.push({
                        toolUse: {
                            toolUseId: tu.id,
                            name: tu.tool_name,
                            input: input as NonNullable<ContentBlock.ToolUseMember['toolUse']['input']>,
                        },
                    });
                }
            }
            //If there are no content blocks, skip this message
            if (contentBlocks.length !== 0) {
                const message = { content: contentBlocks, role: roleConversion(segment.role) };
                if (segment.role === PromptRole.safety) {
                    safety.push(message);
                } else {
                    messages.push(message);
                }
            }
        }
    }

    // Families that reject outputConfig keep prompt-guided schemas. MiniMax M2.5 accepts native
    // structured output but also needs this alignment to produce consistently parseable JSON.
    if (options.result_schema && shouldIncludeSchemaInConversePrompt(options.model)) {
        let schemaText: string;
        if (options.tools && options.tools.length > 0) {
            schemaText = `${TOOL_AWARE_JSON_SCHEMA_INSTRUCTION_PREFIX}\n${JSON.stringify(options.result_schema, undefined, 2)}`;
        } else {
            schemaText = `${JSON_SCHEMA_INSTRUCTION_PREFIX}\n${JSON.stringify(options.result_schema, undefined, 2)}`;
        }
        const schemaInstruction = `IMPORTANT: ${schemaText}`;
        const taskMessage = messages[messages.length - 1];
        const taskBlock = taskMessage?.content?.[taskMessage.content.length - 1];
        if (
            options.prompt_cache_key !== undefined &&
            options.model.includes('claude') &&
            taskBlock &&
            'text' in taskBlock &&
            taskBlock.text
        ) {
            taskBlock.text = `${taskBlock.text}\n\n${schemaInstruction}`;
        } else {
            system.push({ text: schemaInstruction });
        }
    }

    // Safety messages are user messages that should be included at the end.
    if (safety.length > 0) {
        messages = messages.concat(safety);
    }

    //Conversations must start with a user message
    //Use the system messages if none are provided
    if (messages.length === 0) {
        const systemMessage = converseSystemToMessages(system);
        if (systemMessage?.content?.[0]?.text?.trim()) {
            messages.push(systemMessage);
        } else {
            throw new Error('Prompt must contain at least one message');
        }
        system = undefined;
    }

    if (system && system.length === 0) {
        system = undefined; // If no system messages, set to undefined
    }

    messages = converseConcatMessages(messages);

    return {
        modelId: undefined, //required property, but allowed to be undefined
        messages: messages,
        system: system,
    };
}

/**
 * Whether a stored conversation is in Anthropic Messages format (Claude on the Messages API). Switching such a
 * conversation to a Converse model is not supported.
 */
export function isMessagesApiConversation(conversation: unknown): boolean {
    const messages = (conversation as { messages?: unknown } | null | undefined)?.messages;
    return Array.isArray(messages) && messages.length > 0 && !isConverseConversation(conversation);
}

/**
 * Whether a stored conversation was built for the Converse API: its content blocks are single-key objects
 * (`{ text }`, `{ toolUse }`, `{ reasoningContent }`, ...) rather than Anthropic Messages blocks with a `type`.
 * Claude conversations started before Bedrock moved Claude to the Messages API keep using Converse.
 */
export function isConverseConversation(conversation: unknown): boolean {
    const messages = (conversation as { messages?: unknown } | null | undefined)?.messages;
    if (!Array.isArray(messages)) return false;
    const isConverseBlock = (block: unknown) => !!block && typeof block === 'object' && !('type' in block);
    // Every Converse message has array content, so the first non-empty one decides.
    for (const message of messages) {
        const content = (message as { content?: unknown } | null)?.content;
        if (Array.isArray(content) && content.length > 0) return content.some(isConverseBlock);
    }
    const system = (conversation as { system?: unknown }).system;
    return Array.isArray(system) && system.some(isConverseBlock);
}
