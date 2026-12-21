import type { Decisions } from '@google/genai';
import {
    type DataSource,
    DECISION_INPUT_NOT_SUPPORTED,
    type DecisionAnswer,
    type DecisionQuestion,
    type DecisionsOptions,
    type DecisionsResult,
    LlumiverseError,
    PromptRole,
    type PromptSegment,
} from '@llumiverse/common';
import {
    fileToMediaPart,
    GeminiInlineMediaLimitError,
    type InlineMediaBudget,
    inlineMediaPart,
    mediaType,
} from './models/gemini.js';

type GeminiDecisionInput = Decisions.DecisionInputContent;

/**
 * Vertex serves `decisions` from the global location only: a regional endpoint answers 501 UNIMPLEMENTED
 * (checked on 2026-12-21 against `us-central1`).
 */
export const GEMINI_DECISIONS_REGION = 'global';

/**
 * A decision for a location that does not serve decisions. It fails before the request with the typed error a caller
 * already routes to `execute()`, since nothing was sent to the provider.
 */
export function unsupportedDecisionLocation(model: string, region: string): LlumiverseError {
    const name = model.split('/').pop() ?? model;
    return new LlumiverseError(
        `Gemini decisions are served only at the ${GEMINI_DECISIONS_REGION} location, and model ${model} runs in ` +
            `${region}. Name the location in the model ID: locations/${GEMINI_DECISIONS_REGION}/${name}.`,
        false,
        { provider: 'vertexai', model, operation: 'execute' },
        undefined,
        400,
        DECISION_INPUT_NOT_SUPPORTED,
    );
}

function unsupportedInput(model: string, detail: string): LlumiverseError {
    return new LlumiverseError(
        `The vertexai decisions endpoint does not accept ${detail}.`,
        false,
        { provider: 'vertexai', model, operation: 'execute' },
        undefined,
        400,
        DECISION_INPUT_NOT_SUPPORTED,
    );
}

/**
 * Vertex rejects a qualified name (`publishers/google/models/…`, `models/…`) with "Unexpected model name format", so
 * the request carries the last path segment only.
 */
export function toGeminiDecisionModel(model: string): string {
    return model.split('/').pop() ?? model;
}

/** The decision content block for a media type; undefined when the endpoint cannot carry it. */
function decisionKind(type: string): 'image' | 'document' | 'audio' | 'video' | undefined {
    if (!type || type.startsWith('image/')) return 'image';
    if (type === 'application/pdf') return 'document';
    if (type.startsWith('audio/')) return 'audio';
    if (type.startsWith('video/')) return 'video';
    return undefined;
}

/** A file over an inline limit is refused with the typed error for input the endpoint cannot carry. */
function refuseOversize(model: string, file: DataSource): (error: unknown) => never {
    return (error: unknown): never => {
        if (
            error instanceof GeminiInlineMediaLimitError ||
            (error instanceof Error && /^Audio exceeds the \d+ byte limit$/.test(error.message))
        ) {
            throw unsupportedInput(model, `${file.name ?? 'an unnamed file'} inline: ${error.message}`);
        }
        throw error;
    };
}

/**
 * The endpoint takes text, images, PDFs, audio and video, inline or by URI. A file whose type already names a media
 * kind is read as regular Gemini calls read it (`fileToMediaPart`): a Cloud Storage or YouTube file by URI, anything
 * else inline. Any other file (text, a generic or missing type) is read inline first, since its download can resolve
 * the type, and its block is chosen from the resolved type. Every inline read applies the shared limits to the type
 * the file resolved to. A type the endpoint cannot carry fails with a typed error the caller can route on, rather than
 * being dropped from the input.
 */
async function fileToDecisionInput(
    file: DataSource,
    model: string,
    budget: InlineMediaBudget,
): Promise<GeminiDecisionInput> {
    const oversize = refuseOversize(model, file);
    const declared = mediaType(file.mime_type);
    const byReference = !!declared && !declared.startsWith('text/') && !!decisionKind(declared);
    const part = await (byReference ? fileToMediaPart(file, budget) : inlineMediaPart(file, budget)).catch(oversize);
    if ('fileData' in part) {
        const type = mediaType(part.fileData.mimeType);
        // The SDK types each kind's mime_type as a closed union; the provider validates the value.
        return { type: decisionKind(type), uri: part.fileData.fileUri, mime_type: type } as GeminiDecisionInput;
    }
    const type = mediaType(file.mime_type);
    if (type.startsWith('text/')) return textBlock(decodeText(model, file, part.inlineData.data));
    const kind = decisionKind(type);
    if (!kind) throw unsupportedInput(model, `'${type}' input (${file.name ?? 'unnamed file'})`);
    return { type: kind, data: part.inlineData.data, mime_type: type || 'image/jpeg' } as GeminiDecisionInput;
}

/**
 * Text in its declared charset (UTF-8 when none); a charset the runtime cannot decode is refused, not garbled. A
 * byte-order mark decides the encoding over the label, as the WHATWG decode algorithm does.
 */
function decodeText(model: string, file: DataSource, base64: string): string {
    const bytes = Buffer.from(base64, 'base64');
    const bom =
        bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf
            ? 'utf-8'
            : bytes[0] === 0xfe && bytes[1] === 0xff
              ? 'utf-16be'
              : bytes[0] === 0xff && bytes[1] === 0xfe
                ? 'utf-16le'
                : undefined;
    const charset = bom ?? (/;\s*charset\s*=\s*"?([^";]+)"?/i.exec(file.mime_type ?? '')?.[1]?.trim() || 'utf-8');
    let decoder: TextDecoder;
    try {
        decoder = new TextDecoder(charset);
    } catch {
        throw unsupportedInput(model, `text in charset '${charset}' (${file.name ?? 'unnamed file'})`);
    }
    return decoder.decode(bytes);
}

/** Gemini joins adjacent text blocks with no separator, so each text ends with a blank line. */
function textBlock(value: string): GeminiDecisionInput {
    return { type: 'text', text: `${value}\n\n` };
}

/**
 * Converts prompt segments into one input sequence: system and safety text first, then the conversation, as the
 * OpenAI decision input does. The endpoint has no roles and joins text blocks with no separator, so each text ends
 * with a blank line. Negative and mask segments have no meaning for a decision and are skipped.
 */
export async function toGeminiDecisionInput(segments: PromptSegment[], model: string): Promise<GeminiDecisionInput[]> {
    const system: GeminiDecisionInput[] = [];
    const others: GeminiDecisionInput[] = [];
    const budget: InlineMediaBudget = { bytes: 0 };
    for (const segment of segments) {
        if (segment.role === PromptRole.negative || segment.role === PromptRole.mask) continue;
        const target = segment.role === PromptRole.system || segment.role === PromptRole.safety ? system : others;
        if (segment.role === PromptRole.tool) {
            const label = segment.tool_use_id ? `Result of tool call ${segment.tool_use_id}:` : 'Tool result:';
            target.push(textBlock(label));
        }
        for (const file of segment.files ?? []) target.push(await fileToDecisionInput(file, model, budget));
        if (segment.content) {
            target.push(
                textBlock(segment.role === PromptRole.safety ? `IMPORTANT: ${segment.content}` : segment.content),
            );
        }
    }
    return [...system, ...others];
}

/** Llumiverse names the yes/no type `boolean`; Gemini calls it `noul`. Questions are keyed by name. */
export function toGeminiDecisionQuestions(questions: DecisionQuestion[]): Record<string, Decisions.Question> {
    return Object.fromEntries(questions.map((question) => [question.name, toGeminiDecisionQuestion(question)]));
}

function toGeminiDecisionQuestion(question: DecisionQuestion): Decisions.Question {
    switch (question.type) {
        case 'boolean':
            return { type: 'noul', instructions: question.instructions };
        case 'choice':
            return {
                type: 'choice',
                instructions: question.instructions,
                criteria: Object.fromEntries(
                    question.options.map((option) => [option.value, option.description ?? '']),
                ),
            };
        case 'score':
            // Levels are positional: the answer refers to them by index, which maps back to the label.
            return {
                type: 'score',
                instructions: question.instructions,
                criteria: question.levels.map((level) =>
                    level.description ? `${level.label}: ${level.description}` : level.label,
                ),
            };
    }
}

/**
 * Maps Gemini answers back to llumiverse answers, in question order. A blocked input returns no answers and a
 * `prompt_feedback.block_reason`, which becomes a refusal for every question. A question with no answer is left out,
 * so the caller sees it as unanswered.
 */
export function fromGeminiDecision(
    response: Decisions.CreateDecisionResponse,
    questions: DecisionQuestion[],
    model: string,
): DecisionsResult {
    const blocked = !!response.prompt_feedback?.block_reason;
    const answers: DecisionAnswer[] = [];
    for (const question of questions) {
        if (blocked) {
            answers.push({ type: 'refusal', name: question.name });
            continue;
        }
        // An own property only: a question named like an Object member (`constructor`) must not read the prototype.
        const answer =
            response.answers && Object.hasOwn(response.answers, question.name)
                ? response.answers[question.name]
                : undefined;
        if (answer) answers.push(fromGeminiAnswer(answer, question));
    }
    const usage = response.usage;
    return {
        answers,
        model,
        token_usage: usage
            ? {
                  prompt: usage.total_input_tokens,
                  ...(usage.total_cached_tokens ? { prompt_cached: usage.total_cached_tokens } : {}),
                  result: usage.total_output_tokens ?? 0,
                  total: usage.total_tokens,
              }
            : undefined,
    };
}

function fromGeminiAnswer(answer: Decisions.Answer, question: DecisionQuestion): DecisionAnswer {
    const name = question.name;
    switch (answer.type) {
        case 'noul':
            return { type: 'boolean', name, probability: answer.noul };
        case 'choice':
            return {
                type: 'choice',
                name,
                value: answer.choice,
                confidence: answer.confidence,
                probabilities: answer.probabilities,
            };
        case 'score': {
            const levels = question.type === 'score' ? question.levels : [];
            // The score is a probability-weighted mean of level indices, so it can fall between two levels.
            const label = levels[Math.round(answer.score)]?.label;
            return {
                type: 'score',
                name,
                score: answer.score,
                ...(label ? { label } : {}),
                confidence: answer.confidence,
                probabilities: Object.fromEntries(
                    Object.entries(answer.probabilities).map(([index, probability]) => [
                        levels[Number(index)]?.label ?? index,
                        probability,
                    ]),
                ),
            };
        }
    }
}

export async function buildGeminiDecisionRequest(options: DecisionsOptions): Promise<Decisions.CreateDecisionRequest> {
    const model = toGeminiDecisionModel(options.model);
    return {
        model,
        input: await toGeminiDecisionInput(options.input, options.model),
        questions: toGeminiDecisionQuestions(options.questions),
    };
}
