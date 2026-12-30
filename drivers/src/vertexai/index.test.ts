import type { GoogleGenAI, Model } from '@google/genai';
import { OAuth2Client } from 'google-auth-library';
import { describe, expect, it } from 'vitest';
import { VertexAIDriver } from './index.js';

type AIPlatformClient = Awaited<ReturnType<VertexAIDriver['getAIPlatformClient']>>;
type ModelGardenClient = Awaited<ReturnType<VertexAIDriver['getModelGardenClient']>>;

class TestVertexAIDriver extends VertexAIDriver {
    constructor(
        private readonly googleModels: Model[] = [],
        // What Model Garden lists under publishers/openai for a project without preview access.
        private readonly openaiModels: Array<{ name: string; supportedActions?: Record<string, unknown> }> = [
            { name: 'publishers/openai/models/gpt-oss', supportedActions: { deploy: {}, multiDeployVertex: {} } },
            { name: 'publishers/openai/models/gpt-oss-120b-maas', supportedActions: {} },
            { name: 'publishers/openai/models/whisper-large', supportedActions: { deploy: {}, multiDeployVertex: {} } },
        ],
    ) {
        super({ project: 'test-project', region: 'us-central1' });
    }

    override async getAIPlatformClient(): Promise<AIPlatformClient> {
        return {
            listModels: async () => [[]],
        } as unknown as AIPlatformClient;
    }

    override async getModelGardenClient(): Promise<ModelGardenClient> {
        return {
            listPublisherModels: async ({ parent }: { parent: string }) => {
                if (parent === 'publishers/xai') {
                    return [[{ name: 'publishers/xai/models/grok-4.1' }]];
                }
                if (parent === 'publishers/meta') {
                    return [
                        [
                            { name: 'publishers/meta/models/muse-wonder-1.0', supportedActions: { requestAccess: {} } },
                            {
                                name: 'publishers/meta/models/muse-spark-1.3',
                                supportedActions: { openNotebook: {}, requestAccess: {} },
                            },
                            // Open-weight entries, offered only for deployment to the caller's own endpoint.
                            {
                                name: 'publishers/meta/models/muse-glimmer',
                                supportedActions: { deploy: {}, multiDeployVertex: {} },
                            },
                            {
                                name: 'publishers/meta/models/muse-spark-open',
                                supportedActions: { deploy: {}, multiDeployVertex: {} },
                            },
                            // A later API release of an open-weight family is still listed.
                            {
                                name: 'publishers/meta/models/muse-glimmer-2.0',
                                supportedActions: { requestAccess: {} },
                            },
                            // An unset protobuf field does not mark a model as self-deploy only.
                            { name: 'publishers/meta/models/muse-ember-1.0', supportedActions: { deploy: null } },
                            { name: 'publishers/meta/models/llama-4-maverick-17b-128e-instruct-maas' },
                        ],
                    ];
                }
                if (parent === 'publishers/google') {
                    return [
                        [
                            { name: 'publishers/google/models/gemini-4-future' },
                            { name: 'publishers/google/models/gemini-omni-flash-preview' },
                            { name: 'publishers/google/models/gemini-omni-1.1-flash-preview' },
                            { name: 'publishers/google/models/gemini-omni-1.3-flash' },
                            { name: 'publishers/google/models/gemini-live-future' },
                            { name: 'publishers/google/models/gemini-robotics-er-2-preview-info' },
                            { name: 'publishers/google/models/gemini-3.5-live-translate-preview' },
                            { name: 'publishers/google/models/gemini-3.8-live' },
                            { name: 'publishers/google/models/gemini-4-live-preview' },
                            { name: 'publishers/google/models/gemini-robotics-er-1.5-preview' },
                            { name: 'publishers/google/models/gemini-4-robotics-preview' },
                            { name: 'publishers/google/models/gemini-nano-banana-2.1' },
                            { name: 'publishers/google/models/gemini-4-tts' },
                        ],
                    ];
                }
                if (parent === 'publishers/openai') return [this.openaiModels];
                return [[]];
            },
        } as unknown as ModelGardenClient;
    }

    override getGoogleGenAIClient(): GoogleGenAI {
        return {} as GoogleGenAI;
    }

    override async getGenAIModelsArray(_client: GoogleGenAI): Promise<Model[]> {
        return this.googleModels;
    }
}

describe('VertexAIDriver listModels', () => {
    it('lists xAI publisher models with global location ids', async () => {
        const models = await new TestVertexAIDriver().listModels();
        const modelIds = models.map((model) => model.id);

        expect(modelIds).toContain('locations/global/publishers/xai/models/grok-4.1');
        expect(modelIds).not.toContain('publishers/xai/models/grok-4.1');
    });

    it('lists Gemini Omni only with its global location id', async () => {
        const models = await new TestVertexAIDriver().listModels();
        const omniModels = models.filter((model) => model.id.includes('gemini-omni'));

        expect(omniModels).toEqual(
            expect.arrayContaining([
                expect.objectContaining({
                    id: 'locations/global/publishers/google/models/gemini-omni-1.2-flash',
                    name: 'Global gemini-omni-1.2-flash',
                    output_modalities: ['text', 'video'],
                }),
                expect.objectContaining({
                    id: 'locations/global/publishers/google/models/gemini-omni-1.1-flash-preview',
                    name: 'Global gemini-omni-1.1-flash-preview',
                }),
                // A later Omni release is global-only like the known ones, without a catalog entry.
                expect.objectContaining({
                    id: 'locations/global/publishers/google/models/gemini-omni-1.3-flash',
                    output_modalities: ['text', 'video'],
                }),
            ]),
        );
        for (const model of omniModels) expect(model.id).toMatch(/^locations\/global\//);
    });

    it('lists Gemini 4+ only with its global location id', async () => {
        const modelIds = (await new TestVertexAIDriver().listModels()).map((model) => model.id);

        expect(modelIds).toContain('locations/global/publishers/google/models/gemini-4-future');
        expect(modelIds).not.toContain('publishers/google/models/gemini-4-future');
    });

    it('lists Nano Banana globally and excludes versioned Live models from both catalogs', async () => {
        const models = await new TestVertexAIDriver([
            { name: 'models/gemini-3.8-live', supportedActions: ['generateContent'] },
            { name: 'models/gemini-4-live-preview' },
            { name: 'models/gemini-nano-banana-2.1', supportedActions: ['generateContent'] },
        ]).listModels();
        expect(models.some((model) => model.id.includes('-live'))).toBe(false);
        expect(models.filter((model) => model.id.includes('gemini-nano-banana'))).toEqual(
            expect.arrayContaining([
                expect.objectContaining({ id: 'locations/global/publishers/google/models/gemini-nano-banana-2.1' }),
                expect.objectContaining({ id: 'locations/global/models/gemini-nano-banana-2.1' }),
            ]),
        );
        expect(models.some((model) => model.id === 'publishers/google/models/gemini-nano-banana-2.1')).toBe(false);
    });

    it.each([
        'gemini-robotics-er-1.5-preview',
        'gemini-4-robotics-preview',
        'gemini-live-future',
        'gemini-4-live-preview',
    ])('excludes special-purpose %s from regional and global listings', async (name) => {
        const models = await new TestVertexAIDriver([
            { name: `models/${name}`, supportedActions: ['generateContent'] },
            { name: 'models/gemini-4-future', supportedActions: ['generateContent'] },
        ]).listModels();
        expect(models.some((model) => model.id.split('/').pop() === name)).toBe(false);
        expect(models.some((model) => model.id === 'locations/global/models/gemini-4-future')).toBe(true);
    });

    it('lists image generation and transcription with their own modalities and no tools', async () => {
        const models = await new TestVertexAIDriver([
            { name: 'models/gemini-3-pro-image', supportedActions: ['generateContent'] },
            { name: 'models/gemini-3.1-flash-lite-image', supportedActions: ['generateContent'] },
            { name: 'models/gemini-3.5-transcribe-preview', supportedActions: ['generateContent'] },
        ]).listModels();
        for (const model of ['gemini-3-pro-image', 'gemini-3.1-flash-lite-image']) {
            expect(models.find((entry) => entry.id === `locations/global/models/${model}`)).toMatchObject({
                output_modalities: ['text', 'image'],
                tool_support: false,
            });
        }
        expect(
            models.find((entry) => entry.id === 'locations/global/models/gemini-3.5-transcribe-preview'),
        ).toMatchObject({
            input_modalities: ['audio'],
            output_modalities: ['text'],
            tool_support: false,
        });
    });

    it('uses supported actions to keep only models executable by the implemented Google paths', async () => {
        const driver = new TestVertexAIDriver([
            { name: 'models/gemini-4-future', supportedActions: ['generateContent'] },
            { name: 'models/gemini-4-unannounced' },
            { name: 'models/gemini-live-preview', supportedActions: ['bidiGenerateContent'] },
            { name: 'models/gemini-tts-preview', supportedActions: ['predict'] },
            { name: 'models/text-embedding-future', supportedActions: ['embedContent'] },
            { name: 'models/imagen-5', supportedActions: ['generateImages'] },
            { name: 'models/veo-4', supportedActions: ['generateVideos'] },
        ]);

        const modelIds = (await driver.listModels()).map((model) => model.id);

        expect(modelIds).toContain('locations/global/models/gemini-4-future');
        expect(modelIds).toContain('locations/global/models/gemini-4-unannounced');
        expect(modelIds).toContain('locations/global/models/imagen-5');
        expect(modelIds).not.toContain('locations/global/models/gemini-live-preview');
        expect(modelIds).not.toContain('locations/global/models/gemini-tts-preview');
        expect(modelIds).not.toContain('locations/global/models/text-embedding-future');
        expect(modelIds).not.toContain('locations/global/models/veo-4');
        expect(modelIds).not.toContain('publishers/google/models/gemini-live-future');
        expect(modelIds).not.toContain('publishers/google/models/gemini-robotics-er-2-preview-info');
        expect(modelIds).not.toContain('publishers/google/models/gemini-3.5-live-translate-preview');
        expect(modelIds).toContain('publishers/google/models/gemini-4-tts');
    });
});

describe('VertexAIDriver storage permission errors', () => {
    it.each(['gemini-2.5-flash', 'gemini-omni-flash-preview'])(
        'keeps %s storage denials non-retryable and explains who can repair access',
        (model) => {
            const cause = Object.assign(new Error('Permission denied: storage.objects.get on gs://test-bucket/input'), {
                status: 403,
            });
            const error = new VertexAIDriver({ project: 'test-project', region: 'us-central1' }).formatLlumiverseError(
                cause,
                { provider: 'vertexai', model, operation: 'execute' },
            );
            expect(error.code).toBe(403);
            expect(error.retryable).toBe(false);
            expect(error.message).toContain('Ask your project administrator');
            expect(error.message).toContain('configured storage principal');
        },
    );

    it('does not suggest changing bucket IAM for unrelated Vertex authorization failures', () => {
        const error = new VertexAIDriver({ project: 'test-project', region: 'us-central1' }).formatLlumiverseError(
            { status: 403, message: 'Permission denied: aiplatform.endpoints.predict' },
            { provider: 'vertexai', model: 'gemini-2.5-flash', operation: 'execute' },
        );
        expect(error.message).not.toContain('bucket permissions');
    });
});

describe('VertexAIDriver OpenAI GPT listing', () => {
    const gptIds = async (driver: TestVertexAIDriver) =>
        (await driver.listModels()).map((model) => model.id).filter((id) => /\/openai\/models\/gpt-(?!oss)/.test(id));

    it('lists no GPT model while Model Garden shows the project none', async () => {
        expect(await gptIds(new TestVertexAIDriver())).toEqual([]);
    });

    it('lists the GPT models Model Garden shows, with global location ids, once the project has access', async () => {
        const driver = new TestVertexAIDriver(
            [],
            [
                { name: 'publishers/openai/models/gpt-6-luna', supportedActions: { requestAccess: {} } },
                { name: 'publishers/openai/models/gpt-6.1-sol', supportedActions: {} },
                { name: 'publishers/openai/models/gpt-oss-120b-maas', supportedActions: {} },
                // OpenAI models without a Responses route here are not listed.
                { name: 'publishers/openai/models/gpt-image-2', supportedActions: {} },
                { name: 'publishers/openai/models/gpt-realtime', supportedActions: {} },
            ],
        );
        // Global, plus the US multi-region as the regional variant.
        expect((await gptIds(driver)).sort()).toEqual([
            'locations/global/publishers/openai/models/gpt-6-luna',
            'locations/global/publishers/openai/models/gpt-6.1-sol',
            'locations/us/publishers/openai/models/gpt-6-luna',
            'locations/us/publishers/openai/models/gpt-6.1-sol',
        ]);
    });
});

describe('VertexAIDriver Meta Muse listing', () => {
    it('lists Muse API models with global location ids and leaves out self-deploy entries', async () => {
        const modelIds = (await new TestVertexAIDriver().listModels())
            .map((model) => model.id)
            .filter((id) => id.includes('/meta/'));

        expect(modelIds).toEqual(
            expect.arrayContaining([
                'locations/global/publishers/meta/models/muse-wonder-1.0',
                'locations/global/publishers/meta/models/muse-spark-1.3',
                'locations/global/publishers/meta/models/muse-glimmer-2.0',
                'locations/global/publishers/meta/models/muse-ember-1.0',
            ]),
        );
        expect(modelIds.filter((id) => /muse-glimmer$|muse-spark-open$/.test(id))).toEqual([]);
        expect(modelIds.filter((id) => id.includes('muse') && !id.startsWith('locations/global/'))).toEqual([]);
        // Llama is listed from the open MaaS catalog, not from this publisher listing.
        expect(modelIds).not.toContain('publishers/meta/models/llama-4-maverick-17b-128e-instruct-maas');
    });
});

describe('VertexAIDriver formatDebugPrompt', () => {
    it('formats a Responses prompt (an input-item array) without the Imagen formatter', () => {
        const prompt = [
            { type: 'message' as const, role: 'user' as const, content: [{ type: 'input_text' as const, text: 'hi' }] },
        ];
        expect(new TestVertexAIDriver().formatDebugPrompt(prompt)).toEqual(prompt);
    });
});

describe('VertexAIDriver regional gRPC clients', () => {
    // An auth client given up front: building the gRPC clients must not look for credentials.
    // The clients connect lazily, so nothing here opens a channel.
    // The gax `apiEndpoint` getter reports the default host; the one the channel uses is `servicePath`.
    const hostOf = (client: object) => (client as { _opts: { servicePath: string } })._opts.servicePath;
    const driverIn = (region: string) =>
        new VertexAIDriver({ project: 'test-project', region, googleAuthOptions: { authClient: new OAuth2Client() } });

    it.each([
        ['us-central1', 'us-central1-aiplatform.googleapis.com'],
        ['global', 'aiplatform.googleapis.com'],
        ['us', 'aiplatform.us.rep.googleapis.com'],
        ['eu', 'aiplatform.eu.rep.googleapis.com'],
    ])('reach the %s location on %s', async (region, host) => {
        const driver = driverIn(region);
        expect(hostOf(await driver.getAIPlatformClient())).toBe(host);
        expect(hostOf(await driver.getModelGardenClient())).toBe(host);
        expect(hostOf(await driver.getPredictionServiceClient())).toBe(host);
    });

    it('keeps the Imagen client on us-central1 whatever the region', async () => {
        const driver = driverIn('eu');
        expect(hostOf(await driver.getImagenClient())).toBe('us-central1-aiplatform.googleapis.com');
    });
});
