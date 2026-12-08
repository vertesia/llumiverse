import {
    type AIModel,
    type Completion,
    type DataSource,
    DataSourceError,
    type DriverCompletionStream,
    type DriverOptions,
    type EmbeddingsOptions,
    type EmbeddingsResult,
    type ExecutionOptions,
    LlumiverseError,
    type LlumiverseErrorContext,
    type Logger,
    type ModelSearchPayload,
    PromptRole,
} from '@llumiverse/common';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { errorWith, getProp } from '../test/__helpers__/test-utils.js';
import { AbstractDriver } from './Driver.js';

// Simple test driver implementation
class TestDriver extends AbstractDriver<DriverOptions, string> {
    provider = 'test-provider';
    requestError: unknown = new Error('Not implemented');

    async requestTextCompletion(_prompt: string, _options: ExecutionOptions): Promise<Completion> {
        throw this.requestError;
    }

    async requestTextCompletionStream(_prompt: string, _options: ExecutionOptions): Promise<DriverCompletionStream> {
        throw new Error('Not implemented');
    }

    async listModels(_params?: ModelSearchPayload): Promise<AIModel[]> {
        return [];
    }

    async validateConnection(): Promise<boolean> {
        return true;
    }

    async generateEmbeddings(_options: EmbeddingsOptions): Promise<EmbeddingsResult> {
        throw new Error('Not implemented');
    }

    // Re-exposed for tests — base class declares this as protected
    isRetryableError(statusCode: number | undefined, message: string): boolean | undefined {
        return super.isRetryableError(statusCode, message);
    }
}

describe('AbstractDriver Error Formatting', () => {
    let driver: TestDriver;
    const mockContext: LlumiverseErrorContext = {
        provider: 'test-provider',
        model: 'test-model',
        operation: 'execute',
    };

    beforeEach(() => {
        driver = new TestDriver({});
    });

    describe('isRetryableError', () => {
        describe('HTTP status codes', () => {
            it('should mark 429 as retryable (rate limit)', () => {
                expect(driver.isRetryableError(429, 'Rate limit exceeded')).toBe(true);
            });

            it('should mark 408 as retryable (timeout)', () => {
                expect(driver.isRetryableError(408, 'Request timeout')).toBe(true);
            });

            it('should mark 529 as retryable (overloaded)', () => {
                expect(driver.isRetryableError(529, 'Service overloaded')).toBe(true);
            });

            it('should mark 5xx as retryable (server errors)', () => {
                expect(driver.isRetryableError(500, 'Internal server error')).toBe(true);
                expect(driver.isRetryableError(502, 'Bad gateway')).toBe(true);
                expect(driver.isRetryableError(503, 'Service unavailable')).toBe(true);
                expect(driver.isRetryableError(504, 'Gateway timeout')).toBe(true);
            });

            it('should mark 4xx as not retryable (except 429, 408)', () => {
                expect(driver.isRetryableError(400, 'Bad request')).toBe(false);
                expect(driver.isRetryableError(401, 'Unauthorized')).toBe(false);
                expect(driver.isRetryableError(403, 'Forbidden')).toBe(false);
                expect(driver.isRetryableError(404, 'Not found')).toBe(false);
            });

            it('should honor transient provider messages before non-retryable 4xx status codes', () => {
                expect(
                    driver.isRetryableError(400, 'Unable to fetch URL. Status: URL_REJECTED-REJECTED_CLIENT_THROTTLED'),
                ).toBe(true);
                expect(
                    driver.isRetryableError(400, 'Unable to fetch URL. Status: URL_REJECTED-REJECTED_RATE_LIMITED'),
                ).toBe(true);
                expect(driver.isRetryableError(400, 'Request throttled by upstream host')).toBe(true);
                expect(driver.isRetryableError(400, 'Please retry with a valid model id')).toBe(false);
            });

            it('should mark transport aborts and deadline-exceeded as retryable even under a 4xx status', () => {
                expect(driver.isRetryableError(undefined, 'This operation was aborted')).toBe(true);
                expect(driver.isRetryableError(499, 'This operation was aborted')).toBe(true);
                expect(driver.isRetryableError(400, 'Deadline expired before operation could complete')).toBe(true);
                expect(driver.isRetryableError(504, '[504] DEADLINE_EXCEEDED')).toBe(true);
                // a genuine non-transient 4xx without an abort/deadline signal stays non-retryable
                expect(driver.isRetryableError(400, 'Invalid argument')).toBe(false);
            });

            it('should mark 2xx and 3xx as not retryable', () => {
                expect(driver.isRetryableError(200, 'OK')).toBe(false);
                expect(driver.isRetryableError(301, 'Moved permanently')).toBe(false);
            });
        });

        describe('message-based detection', () => {
            it('should detect rate limit in message', () => {
                expect(driver.isRetryableError(undefined, 'Rate limit exceeded')).toBe(true);
                expect(driver.isRetryableError(undefined, 'You have hit the rate limit')).toBe(true);
                expect(driver.isRetryableError(undefined, 'RATE_LIMIT_EXCEEDED')).toBe(true);
            });

            it('should detect timeout in message', () => {
                expect(driver.isRetryableError(undefined, 'Request timeout')).toBe(true);
                expect(driver.isRetryableError(undefined, 'Connection timed out')).toBe(true);
                expect(driver.isRetryableError(undefined, 'TIMEOUT_ERROR')).toBe(true);
            });

            it('should detect retry in message', () => {
                expect(driver.isRetryableError(undefined, 'Please retry later')).toBe(true);
                expect(driver.isRetryableError(undefined, 'Retry the request')).toBe(true);
            });

            it('should detect overload in message', () => {
                expect(driver.isRetryableError(undefined, 'Service overloaded')).toBe(true);
                expect(driver.isRetryableError(undefined, 'Server is overload')).toBe(true);
                expect(driver.isRetryableError(undefined, 'System overloaded')).toBe(true);
            });

            it('should detect resource exhausted in message', () => {
                expect(driver.isRetryableError(undefined, 'Resource exhausted')).toBe(true);
                expect(driver.isRetryableError(undefined, 'Resources exhausted')).toBe(true);
            });

            it('should detect throttle in message', () => {
                expect(driver.isRetryableError(undefined, 'Request throttled')).toBe(true);
                expect(driver.isRetryableError(undefined, 'Throttling exception')).toBe(true);
            });

            it('should detect status codes in message', () => {
                expect(driver.isRetryableError(undefined, 'Error 429: Too many requests')).toBe(true);
                expect(driver.isRetryableError(undefined, 'HTTP 529 error')).toBe(true);
            });

            it('should classify invalid_grant credential issuer failures as non-retryable', () => {
                expect(
                    driver.isRetryableError(
                        undefined,
                        "Error code invalid_grant: Error connecting to the given credential's issuer.",
                    ),
                ).toBe(false);
            });

            it.each([
                'invalid_client',
                'Error: invalid_client: The OAuth client was not found.',
                'unauthorized_client: Client is unauthorized to retrieve access tokens using this method.',
                'unsupported_grant_type',
                'invalid_scope: Bad Request',
            ])('should classify the OAuth error %s as non-retryable', (message) => {
                expect(driver.isRetryableError(undefined, message)).toBe(false);
            });

            it('should leave OpenAI invalid_request_error messages to the status code', () => {
                expect(driver.isRetryableError(undefined, 'Bad input (type: invalid_request_error)')).toBeUndefined();
                expect(driver.isRetryableError(500, 'Upstream failed (type: invalid_request_error)')).toBe(true);
            });

            it('should mark unknown messages as undefined (let consumer decide)', () => {
                expect(driver.isRetryableError(undefined, 'Invalid API key')).toBeUndefined();
                expect(driver.isRetryableError(undefined, 'Bad request')).toBeUndefined();
                expect(driver.isRetryableError(undefined, 'Model not found')).toBeUndefined();
            });
        });
    });

    describe('formatLlumiverseError', () => {
        it('should format error with status code', () => {
            const originalError = errorWith('Rate limit exceeded', { status: 429 });

            const formatted = driver.formatLlumiverseError(originalError, mockContext);

            expect(formatted).toBeInstanceOf(LlumiverseError);
            expect(formatted.code).toBe(429);
            expect(formatted.retryable).toBe(true);
            expect(formatted.message).toContain('[test-provider]');
            expect(formatted.message).toContain('Rate limit exceeded');
            expect(formatted.context).toEqual(mockContext);
            expect(formatted.originalError).toBe(originalError);
        });

        it('should extract status from statusCode property', () => {
            const originalError = errorWith('Server error', { statusCode: 500 });

            const formatted = driver.formatLlumiverseError(originalError, mockContext);

            expect(formatted.code).toBe(500);
            expect(formatted.retryable).toBe(true);
        });

        it('should extract status from code property', () => {
            const originalError = errorWith('Timeout', { code: 408 });

            const formatted = driver.formatLlumiverseError(originalError, mockContext);

            expect(formatted.code).toBe(408);
            expect(formatted.retryable).toBe(true);
        });

        it('should use undefined when no status code found', () => {
            const originalError = new Error('Generic error');

            const formatted = driver.formatLlumiverseError(originalError, mockContext);

            expect(formatted.code).toBeUndefined();
            expect(formatted.retryable).toBeUndefined(); // Unknown retryability
        });

        it('should handle non-Error objects', () => {
            const originalError = 'String error message';

            const formatted = driver.formatLlumiverseError(originalError, mockContext);

            expect(formatted.message).toContain('String error message');
            expect(formatted.originalError).toBe(originalError);
        });

        it('should preserve provider in message', () => {
            const error = new Error('Test error');

            const formatted = driver.formatLlumiverseError(error, mockContext);

            expect(formatted.message).toMatch(/^\[test-provider\]/);
        });

        it('should determine retryability based on status and message', () => {
            // Retryable by status
            const retryableError = errorWith('Error', { status: 429 });
            const formatted1 = driver.formatLlumiverseError(retryableError, mockContext);
            expect(formatted1.retryable).toBe(true);

            // Not retryable by status
            const nonRetryableError = errorWith('Error', { status: 400 });
            const formatted2 = driver.formatLlumiverseError(nonRetryableError, mockContext);
            expect(formatted2.retryable).toBe(false);

            // Retryable by message
            const messageRetryable = new Error('Rate limit exceeded');
            const formatted3 = driver.formatLlumiverseError(messageRetryable, mockContext);
            expect(formatted3.retryable).toBe(true);
        });
    });

    describe('driver override capability', () => {
        class CustomDriver extends TestDriver {
            public formatLlumiverseError(error: unknown, context: LlumiverseErrorContext): LlumiverseError {
                // Custom logic: check for specific error type
                if (getProp(error, 'type') === 'custom_retryable') {
                    return new LlumiverseError(
                        `[${this.provider}] Custom retryable error`,
                        true,
                        context,
                        error,
                        undefined,
                        'CUSTOM_ERROR',
                    );
                }
                // Fall back to default
                return super.formatLlumiverseError(error, context);
            }
        }

        it('should allow drivers to override error formatting', () => {
            const customDriver = new CustomDriver({});
            const customError = { type: 'custom_retryable', message: 'Custom error' };

            const formatted = customDriver.formatLlumiverseError(customError, mockContext);

            expect(formatted.name).toBe('CUSTOM_ERROR');
            expect(formatted.code).toBeUndefined();
            expect(formatted.retryable).toBe(true);
            expect(formatted.message).toContain('Custom retryable error');
        });

        it('should fall back to default for non-custom errors', () => {
            const customDriver = new CustomDriver({});
            const regularError = errorWith('Regular error', { status: 500 });

            const formatted = customDriver.formatLlumiverseError(regularError, mockContext);

            expect(formatted.code).toBe(500);
            expect(formatted.retryable).toBe(true);
        });
    });
});

describe('AbstractDriver execution logging', () => {
    it('normalizes provider errors without logging the prompt at the driver layer', async () => {
        const logger = {
            debug: vi.fn(),
            info: vi.fn(),
            warn: vi.fn(),
            error: vi.fn(),
        } as unknown as Logger;
        const driver = new TestDriver({ logger });
        driver.requestError = errorWith('Rate limit exceeded', { status: 429 });

        await expect(driver._execute('full secret prompt', { model: 'test-model' })).rejects.toMatchObject({
            code: 429,
            retryable: true,
        });
        expect(logger.error).not.toHaveBeenCalled();
        expect(logger.warn).not.toHaveBeenCalled();
        expect(logger.info).not.toHaveBeenCalled();
    });
});

describe('AbstractDriver prompt creation errors', () => {
    class RejectingPromptDriver extends TestDriver {
        promptError: unknown = new Error('This model does not support tools');

        async createPrompt(): Promise<string> {
            throw this.promptError;
        }
    }

    it.each(['execute', 'stream'] as const)(
        'normalizes a %s prompt failure like a failed request',
        async (operation) => {
            const driver = new RejectingPromptDriver({});
            const segments = [{ role: PromptRole.user, content: 'prompt' }];

            const failure =
                operation === 'execute'
                    ? driver.execute(segments, { model: 'test-model' })
                    : driver.stream(segments, { model: 'test-model' });

            await expect(failure).rejects.toBeInstanceOf(LlumiverseError);
            await expect(failure).rejects.toMatchObject({
                message: '[test-provider] This model does not support tools',
                context: { provider: 'test-provider', model: 'test-model', operation },
            });
        },
    );

    it('keeps an error the model already classified', async () => {
        const driver = new RejectingPromptDriver({});
        const classified = new LlumiverseError('unsupported', false, mockPromptContext, undefined, 400);
        driver.promptError = classified;

        await expect(
            driver.execute([{ role: PromptRole.user, content: 'prompt' }], { model: 'test-model' }),
        ).rejects.toBe(classified);
    });
});

describe('AbstractDriver data source errors', () => {
    // Every source status a content host can answer with, plus a failure that has none. Messages carry the
    // words the provider heuristics read as transient, and the source's own verdict must still win.
    const HEURISTIC_MESSAGES = ['Request timeout', 'Too many requests (status: 429)', 'rate limit exceeded', 'gone'];
    const RETRYABLE = [true, false] as const;
    const statuses = [undefined, ...Array.from({ length: 200 }, (_, index) => 400 + index)];
    const cases = statuses.map((status, index) => ({
        status,
        retryable: RETRYABLE[index % RETRYABLE.length],
        message: `Failed to read source: ${HEURISTIC_MESSAGES[index % HEURISTIC_MESSAGES.length]}`,
    }));

    function sourceError(testCase: (typeof cases)[number]): DataSourceError {
        return new DataSourceError(testCase.message, { retryable: testCase.retryable, status: testCase.status });
    }

    function expectDataSourceFailure(error: unknown, source: DataSourceError, operation: string) {
        expect(error).toBeInstanceOf(LlumiverseError);
        expect(error).toMatchObject({
            name: 'DataSourceError',
            message: source.message,
            retryable: source.retryable,
            originalError: source,
            context: { provider: 'test-provider', model: 'test-model', operation },
        });
        expect(getProp(error, 'code')).toBeUndefined();
    }

    /** Reads its files while it formats the prompt or sends the request, as multimodal drivers do. */
    class FileReadingDriver extends TestDriver {
        readAt: 'prompt' | 'request' = 'prompt';
        wrap = false;

        private async read(files: DataSource[] | undefined): Promise<void> {
            try {
                for (const file of files ?? []) await file.getStream();
            } catch (error: unknown) {
                if (!this.wrap) throw error;
                // An SDK that wraps the failure keeps it as the cause, with a status of its own.
                throw Object.assign(new Error('Connection error.', { cause: error }), { status: 500 });
            }
        }

        async createPrompt(segments: { files?: DataSource[] }[]): Promise<string> {
            if (this.readAt === 'prompt') await this.read(segments.flatMap((segment) => segment.files ?? []));
            return 'prompt';
        }

        async requestTextCompletion(): Promise<Completion> {
            await this.read([failingSource(this.pending)]);
            return { result: [] };
        }

        async requestTextCompletionStream(): Promise<DriverCompletionStream> {
            await this.read([failingSource(this.pending)]);
            throw new Error('unreachable');
        }

        pending: DataSourceError = new DataSourceError('unset', { retryable: false });
    }

    function failingSource(error: DataSourceError): DataSource {
        const fail = () => Promise.reject(error);
        return { name: 'file.pdf', mime_type: 'application/pdf', getStream: fail, getURL: fail, getURI: fail };
    }

    it('recognises an error from another copy of the class, and nothing else', () => {
        const source = new DataSourceError('unreadable', { retryable: false, status: 404 });
        const foreign = Object.assign(new Error('unreadable'), { [Symbol.for('llumiverse.DataSourceError')]: true });
        expect(DataSourceError.isDataSourceError(source)).toBe(true);
        expect(DataSourceError.isDataSourceError(foreign)).toBe(true);
        expect(DataSourceError.isDataSourceError(errorWith('unreadable', { status: 404, retryable: false }))).toBe(
            false,
        );
        expect(DataSourceError.find(new Error('outer', { cause: new Error('inner', { cause: source }) }))).toBe(source);
        // As a driver reports it, and as an SDK error a driver formatted without unwrapping it.
        const wrapped = new LlumiverseError(
            'unreadable',
            false,
            mockPromptContext,
            new Error('sdk', { cause: source }),
        );
        expect(DataSourceError.find(wrapped)).toBe(source);
        const cyclic = new Error('cyclic');
        cyclic.cause = cyclic;
        expect(DataSourceError.find(cyclic)).toBeUndefined();
        expect(DataSourceError.find(undefined)).toBeUndefined();
    });

    it.each(['execute', 'stream'] as const)(
        'reports a source read while building a %s prompt as an input failure for every source status',
        async (operation) => {
            for (const wrap of [false, true]) {
                for (const testCase of cases) {
                    const driver = new FileReadingDriver({});
                    driver.wrap = wrap;
                    const source = sourceError(testCase);
                    const segments = [{ role: PromptRole.user, content: 'prompt', files: [failingSource(source)] }];
                    const error = await (operation === 'execute'
                        ? driver.execute(segments, { model: 'test-model' })
                        : driver.stream(segments, { model: 'test-model' })
                    ).catch((caught: unknown) => caught);
                    expectDataSourceFailure(error, source, operation);
                }
            }
        },
    );

    it('reports a source read while sending the request as an input failure for every source status', async () => {
        for (const testCase of cases) {
            const driver = new FileReadingDriver({});
            driver.readAt = 'request';
            driver.pending = sourceError(testCase);
            const segments = [{ role: PromptRole.user, content: 'prompt' }];

            const executed = await driver.execute(segments, { model: 'test-model' }).catch((caught: unknown) => caught);
            expectDataSourceFailure(executed, driver.pending, 'execute');

            const stream = await driver.stream(segments, { model: 'test-model' });
            const streamed = await (async () => {
                for await (const _chunk of stream) {
                    /* the request fails before any chunk */
                }
            })().catch((caught: unknown) => caught);
            expectDataSourceFailure(streamed, driver.pending, 'stream');
        }
    });

    it('cannot be bypassed by a driver that overrides formatLlumiverseError', () => {
        class OverridingDriver extends TestDriver {
            formatLlumiverseError(error: unknown, context: LlumiverseErrorContext): LlumiverseError {
                return new LlumiverseError('provider failure', true, context, error, 503, 'ProviderError');
            }
        }
        const driver = new OverridingDriver({});
        for (const testCase of cases) {
            const source = sourceError(testCase);
            expectDataSourceFailure(driver.toLlumiverseError(source, mockPromptContext), source, 'execute');
        }
        expect(driver.toLlumiverseError(new Error('boom'), mockPromptContext)).toMatchObject({
            name: 'ProviderError',
            code: 503,
        });
    });
});

const mockPromptContext: LlumiverseErrorContext = {
    provider: 'test-provider',
    model: 'test-model',
    operation: 'execute',
};
