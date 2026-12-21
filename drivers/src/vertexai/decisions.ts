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
import { readStreamAsBase64, readStreamAsString } from '@llumiverse/core';
import { boundedAudioStream } from '../shared/audio.js';
import { boundedInlineStream, GeminiInlineMediaLimitError, type InlineMediaBudget } from './models/gemini.js';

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

/**
 * The endpoint takes text, images, PDFs, audio and video. Text files are inlined; any other type cannot be
 * represented, so it fails here with a typed error the caller can route on, rather than being dropped from the input.
 */
async function fileToDecisionInput(
    file: DataSource,
    model: string,
    budget: InlineMediaBudget,
): Promise<GeminiDecisionInput> {
    // Opening the stream can resolve the type (a download's Content-Type), so the type is read after it.
    const source = await file.getStream();
    const mimeType = file.mime_type;
    // Every file goes inline, so the regular Gemini path's limits apply: per file, per request, and audio's tighter cap.
    const read = () =>
        boundedInlineStream(
            mimeType?.startsWith('audio/') ? boundedAudioStream(source, 25_000_000) : source,
            file.name,
            budget,
        );
    // A file over an inline limit is refused before the request, with the typed error for input the endpoint cannot
    // carry; a download failure stays distinct.
    const tooLarge = (error: unknown): never => {
        if (
            error instanceof GeminiInlineMediaLimitError ||
            (error instanceof Error && /^Audio exceeds the \d+ byte limit$/.test(error.message))
        ) {
            throw unsupportedInput(model, `${file.name ?? 'an unnamed file'} inline: ${error.message}`);
        }
        throw error;
    };
    if (mimeType?.startsWith('text/')) {
        // Gemini joins adjacent text blocks with no separator, so a file ends with one like prompt text does.
        return { type: 'text', text: `${await readStreamAsString(read()).catch(tooLarge)}\n\n` };
    }
    const kind =
        !mimeType || mimeType.startsWith('image/')
            ? 'image'
            : mimeType === 'application/pdf'
              ? 'document'
              : mimeType.startsWith('audio/')
                ? 'audio'
                : mimeType.startsWith('video/')
                  ? 'video'
                  : undefined;
    if (!kind) {
        await source.cancel().catch(() => undefined);
        throw unsupportedInput(model, `'${mimeType}' input (${file.name ?? 'unnamed file'})`);
    }
    const data = await readStreamAsBase64(read()).catch(tooLarge);
    // The SDK types each kind's mime_type as a closed union; the provider validates the value.
    return { type: kind, data, mime_type: mimeType || 'image/jpeg' } as GeminiDecisionInput;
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
            target.push(text(label));
        }
        for (const file of segment.files ?? []) target.push(await fileToDecisionInput(file, model, budget));
        if (segment.content) {
            target.push(text(segment.role === PromptRole.safety ? `IMPORTANT: ${segment.content}` : segment.content));
        }
    }
    return [...system, ...others];
}

function text(value: string): GeminiDecisionInput {
    return { type: 'text', text: `${value}\n\n` };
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
