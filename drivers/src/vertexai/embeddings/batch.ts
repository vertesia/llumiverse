import { createHash } from 'node:crypto';
import type { BatchJob, JobState } from '@google/genai';
import type {
    EmbeddingBatchCreateOptions,
    EmbeddingBatchJob,
    EmbeddingBatchState,
    EmbeddingInput,
    ParsedEmbeddingBatchResult,
} from '@llumiverse/core';
import type { VertexAIDriver } from '../index.js';
import { toGoogleTaskType, vertexEmbeddingInputToContent } from './format.js';

export type ParsedVertexEmbeddingBatchResult = ParsedEmbeddingBatchResult;

/** Legacy batches echo only model input fields, dropping custom keys (including instanceConfig.keyField). */
export function vertexEmbeddingBatchCorrelationKey(row: Record<string, unknown>): string | undefined {
    if (typeof row.content === 'string') {
        if (row.task_type != null && typeof row.task_type !== 'string') return undefined;
        if (row.title != null && typeof row.title !== 'string') return undefined;
        return `input:${createHash('sha256')
            .update(JSON.stringify([row.content, row.task_type ?? null, row.title ?? null]))
            .digest('hex')}`;
    }
    return typeof row.key === 'string' ? row.key : undefined;
}

/** Normalize Gemini and legacy output rows without retaining input content or provider error messages. */
export function parseVertexEmbeddingBatchResult(record: Record<string, unknown>): ParsedVertexEmbeddingBatchResult {
    // Gemini JSONL encodes google.rpc.Status as a JSON string; legacy rows may use an object.
    let status = record.status;
    if (typeof status === 'string' && status.trim()) {
        try {
            status = JSON.parse(status);
        } catch {
            status = { code: -1 };
        }
    }
    const code = status && typeof status === 'object' && 'code' in status ? status.code : undefined;
    const statusError = code !== undefined && code !== 0;
    const response = record.response as Record<string, unknown> | undefined;
    const predictions = record.predictions as Array<Record<string, unknown>> | undefined;
    const embeddings = (response?.embedding ?? response?.embeddings ?? predictions?.[0]?.embeddings) as
        | Array<Record<string, unknown>>
        | Record<string, unknown>
        | undefined;
    const candidate = Array.isArray(embeddings) ? embeddings[0]?.values : embeddings?.values;
    const instance = record.instance as Record<string, unknown> | undefined;
    const key = record.key ?? (instance ? vertexEmbeddingBatchCorrelationKey(instance) : undefined);
    return {
        key: typeof key === 'string' ? key : undefined,
        vector: Array.isArray(candidate) ? (candidate as number[]) : undefined,
        providerError: statusError || !!record.error || !!response?.error,
        ...(statusError ? { failureCategory: code === 7 ? 'provider_permission_denied' : 'provider_row_error' } : {}),
    };
}

export type VertexEmbeddingBatchSchema = 'gemini' | 'legacy';
export type VertexEmbeddingBatchModality = 'text' | 'image';

export interface VertexEmbeddingBatchCapability {
    model: string;
    schema: VertexEmbeddingBatchSchema;
    modalities: readonly VertexEmbeddingBatchModality[];
    maxRows: number;
    location: 'environment' | 'global';
    taskEncoding: 'config' | 'prefix';
    maxSynchronousInputs?: number;
}

const CAPABILITIES = new Map<string, VertexEmbeddingBatchCapability>([
    [
        'gemini-embedding-2',
        {
            model: 'gemini-embedding-2',
            schema: 'gemini',
            modalities: ['text', 'image'],
            maxRows: 1_000_000,
            location: 'global',
            taskEncoding: 'prefix',
            maxSynchronousInputs: 1,
        },
    ],
    [
        'gemini-embedding-001',
        {
            model: 'gemini-embedding-001',
            schema: 'gemini',
            modalities: ['text'],
            maxRows: 1_000_000,
            location: 'environment',
            taskEncoding: 'config',
            maxSynchronousInputs: 1,
        },
    ],
    [
        'text-embedding-004',
        {
            model: 'text-embedding-004',
            schema: 'legacy',
            modalities: ['text'],
            maxRows: 30_000,
            location: 'environment',
            taskEncoding: 'config',
        },
    ],
    [
        'text-embedding-005',
        {
            model: 'text-embedding-005',
            schema: 'legacy',
            modalities: ['text'],
            maxRows: 30_000,
            location: 'environment',
            taskEncoding: 'config',
        },
    ],
]);

export function normalizeVertexEmbeddingModelId(model: string): string {
    return model.split('/').at(-1) ?? model;
}

export function getVertexEmbeddingBatchCapability(
    model: string,
    modality: VertexEmbeddingBatchModality,
): VertexEmbeddingBatchCapability | undefined {
    const capability = CAPABILITIES.get(normalizeVertexEmbeddingModelId(model));
    return capability?.modalities.includes(modality) ? capability : undefined;
}

/**
 * Resolve the Vertex AI location for a synchronous embedding call.
 *
 * Models marked `location: 'global'` (such as `gemini-embedding-2`) are served only at multi-region
 * endpoints (`global`, `us`, `eu`) and return 404 on single regions like `us-central1` or `europe-west4`.
 * Mapping regional drivers (`europe-*` -> `eu`, `us-*` -> `us`) keeps data inside the configured
 * jurisdiction instead of routing to `global`.
 */
export function resolveVertexSyncEmbeddingLocation(
    capability: Pick<VertexEmbeddingBatchCapability, 'location'>,
    driverRegion: string | undefined,
): string | undefined {
    if (capability.location !== 'global') return undefined;
    const normalized = driverRegion?.trim().toLowerCase();
    if (normalized === 'eu' || normalized?.startsWith('europe-')) return 'eu';
    if (normalized === 'us' || normalized?.startsWith('us-')) return 'us';
    return 'global';
}

/**
 * Resolve the Vertex AI location for an embedding batch job.
 * Preserves explicit multi-region endpoints (`eu`, `us`) while falling back to `global` for
 * single-region environments so single-region GCS buckets remain compatible with `global` jobs.
 */
export function resolveVertexBatchEmbeddingLocation(
    capability: Pick<VertexEmbeddingBatchCapability, 'location'>,
    driverRegion: string | undefined,
): string | undefined {
    if (capability.location !== 'global') return driverRegion;
    const normalized = driverRegion?.trim().toLowerCase();
    if (normalized === 'eu' || normalized === 'us') return normalized;
    return 'global';
}

export interface FormatVertexEmbeddingBatchRowOptions {
    key: string;
    model: string;
    input: EmbeddingInput;
    dimensions: number;
    schema?: VertexEmbeddingBatchSchema;
}

type GeminiEmbeddingBatchRow = {
    key: string;
    request: {
        content: { parts: NonNullable<Awaited<ReturnType<typeof vertexEmbeddingInputToContent>>['parts']> };
        embed_content_config: {
            output_dimensionality: number;
            task_type?: string;
            title?: string;
        };
    };
};

type LegacyEmbeddingBatchRow = {
    key: string;
    content: string;
    task_type?: string;
    title?: string;
};

export async function formatVertexEmbeddingBatchRow(
    options: FormatVertexEmbeddingBatchRowOptions,
): Promise<GeminiEmbeddingBatchRow | LegacyEmbeddingBatchRow> {
    const modality: VertexEmbeddingBatchModality = options.input.type === 'text' ? 'text' : 'image';
    const capability = getVertexEmbeddingBatchCapability(options.model, modality);
    if (!capability) {
        throw new Error(`Vertex embedding model ${options.model} does not support batch ${modality} inputs`);
    }
    if (options.schema && options.schema !== capability.schema) {
        throw new Error(
            `Vertex embedding model ${options.model} uses ${capability.schema} batch rows, not ${options.schema}`,
        );
    }
    // Batch media is referenced in place. Do not let synchronous inline/download fallback copy source media.
    if (options.input.type === 'image' && !(await options.input.source.getURL()).startsWith('gs://')) {
        throw new Error('Vertex embedding batch images require a gs:// source URI');
    }

    if (capability.schema === 'legacy') {
        if (options.input.type !== 'text') {
            throw new Error(`Legacy Vertex embedding batches do not support ${options.input.type} inputs`);
        }
        const taskType = toGoogleTaskType(options.input.task_type);
        return {
            key: options.key,
            content: options.input.text,
            ...(taskType ? { task_type: taskType } : {}),
            ...(options.input.title ? { title: options.input.title } : {}),
        };
    }

    const viaPrefix = capability.taskEncoding === 'prefix';
    const content = await vertexEmbeddingInputToContent(options.input, viaPrefix);
    const config: GeminiEmbeddingBatchRow['request']['embed_content_config'] = {
        output_dimensionality: options.dimensions,
    };
    if (options.input.type === 'text' && !viaPrefix) {
        const taskType = toGoogleTaskType(options.input.task_type);
        if (taskType) config.task_type = taskType;
        if (options.input.title) config.title = options.input.title;
    }
    return {
        key: options.key,
        request: { content: { parts: content.parts ?? [] }, embed_content_config: config },
    };
}

export type CreateVertexEmbeddingBatchOptions = EmbeddingBatchCreateOptions;
export type VertexEmbeddingBatchState = EmbeddingBatchState;
export type VertexEmbeddingBatchJob = EmbeddingBatchJob;

function normalizedJobState(state: JobState | undefined): VertexEmbeddingBatchState {
    switch (state as string | undefined) {
        case 'JOB_STATE_SUCCEEDED':
            return 'succeeded';
        case 'JOB_STATE_FAILED':
        case 'JOB_STATE_EXPIRED':
        // Terminal partial results must reach application, including successful rows.
        case 'JOB_STATE_PARTIALLY_SUCCEEDED':
            return 'failed';
        case 'JOB_STATE_CANCELLED':
            return 'cancelled';
        case 'JOB_STATE_PAUSED':
            return 'paused';
        case 'JOB_STATE_RUNNING':
        case 'JOB_STATE_UPDATING':
        case 'JOB_STATE_CANCELLING':
            return 'running';
        default:
            return 'pending';
    }
}

function toBatchJob(job: BatchJob): VertexEmbeddingBatchJob {
    if (!job.name) throw new Error('Vertex AI batch job response did not contain a resource name');
    return {
        name: job.name,
        displayName: job.displayName,
        state: normalizedJobState(job.state),
        model: job.model,
        inputUri: job.src?.gcsUri?.[0],
        outputUri: job.dest?.gcsUri,
        error: job.error?.message,
    };
}

function assertExpectedModel(job: VertexEmbeddingBatchJob, expectedModel: string): VertexEmbeddingBatchJob {
    if (job.model && normalizeVertexEmbeddingModelId(job.model) !== normalizeVertexEmbeddingModelId(expectedModel)) {
        throw new Error(`Vertex AI batch job ${job.name} belongs to model ${job.model}, not ${expectedModel}`);
    }
    return job;
}

function batchClient(driver: VertexAIDriver, capability: VertexEmbeddingBatchCapability) {
    if (capability.location !== 'global') return driver.getGoogleGenAIClient();
    return driver.getGoogleGenAIClient(resolveVertexBatchEmbeddingLocation(capability, driver.options?.region));
}

export async function createVertexEmbeddingBatch(
    driver: VertexAIDriver,
    options: CreateVertexEmbeddingBatchOptions,
): Promise<VertexEmbeddingBatchJob> {
    const capability = getVertexEmbeddingBatchCapability(options.model, options.modality);
    if (!capability) throw new Error(`Vertex embedding model ${options.model} is not batch capable`);
    const client = batchClient(driver, capability);

    const existing = await client.batches.list({
        config: {
            filter: `displayName=${JSON.stringify(options.displayName)}`,
            pageSize: 10,
            httpOptions: { apiVersion: 'v1' },
        },
    });
    for await (const candidate of existing) {
        const job = toBatchJob(candidate);
        if (
            job.displayName === options.displayName &&
            normalizeVertexEmbeddingModelId(job.model ?? '') === normalizeVertexEmbeddingModelId(options.model) &&
            job.inputUri === options.inputUri &&
            job.outputUri === options.outputUri
        ) {
            return job;
        }
    }

    const created = await client.batches.create({
        model: options.model,
        src: { gcsUri: [options.inputUri], format: 'jsonl' },
        config: {
            displayName: options.displayName,
            dest: { gcsUri: options.outputUri, format: 'jsonl' },
            httpOptions: {
                apiVersion: 'v1',
                ...(capability.schema === 'legacy' && options.dimensions !== undefined
                    ? // The legacy batch backend reads numeric JSON parameters as FLOAT64, not INT64.
                      { extraBody: { modelParameters: { outputDimensionality: String(options.dimensions) } } }
                    : {}),
            },
        },
    });
    return assertExpectedModel(toBatchJob(created), options.model);
}

export async function getVertexEmbeddingBatch(
    driver: VertexAIDriver,
    model: string,
    modality: VertexEmbeddingBatchModality,
    name: string,
): Promise<VertexEmbeddingBatchJob> {
    const capability = getVertexEmbeddingBatchCapability(model, modality);
    if (!capability) throw new Error(`Vertex embedding model ${model} is not batch capable`);
    return assertExpectedModel(
        toBatchJob(
            await batchClient(driver, capability).batches.get({ name, config: { httpOptions: { apiVersion: 'v1' } } }),
        ),
        model,
    );
}

export async function cancelVertexEmbeddingBatch(
    driver: VertexAIDriver,
    model: string,
    modality: VertexEmbeddingBatchModality,
    name: string,
): Promise<VertexEmbeddingBatchJob> {
    const capability = getVertexEmbeddingBatchCapability(model, modality);
    if (!capability) throw new Error(`Vertex embedding model ${model} is not batch capable`);
    await batchClient(driver, capability).batches.cancel({ name, config: { httpOptions: { apiVersion: 'v1' } } });
    return getVertexEmbeddingBatch(driver, model, modality, name);
}

export async function deleteVertexEmbeddingBatch(
    driver: VertexAIDriver,
    model: string,
    modality: VertexEmbeddingBatchModality,
    name: string,
): Promise<VertexEmbeddingBatchJob> {
    const capability = getVertexEmbeddingBatchCapability(model, modality);
    if (!capability) throw new Error(`Vertex embedding model ${model} is not batch capable`);
    await batchClient(driver, capability).batches.delete({ name, config: { httpOptions: { apiVersion: 'v1' } } });
    return { name, state: 'cancelled' };
}
