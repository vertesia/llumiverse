// Checks that Renovate accepts this repository, with the version that `ci:renovate` puts on the PATH:
//   1. its configuration is valid;
//   2. it can read the dependency files. One file it cannot parse can stop all updates of the
//      repository. For example, pnpm 12 accepts the override "canvas:optional", but Renovate's parser does not.
// The second step runs on the tracked files of the working tree. It looks up no version and changes nothing.
import { spawnSync } from 'node:child_process';

const validation = spawnSync('renovate-config-validator', ['--strict'], { stdio: 'inherit' });
if (validation.error) throw validation.error;
if (validation.status !== 0) process.exit(validation.status ?? 1);

const extraction = spawnSync('renovate', ['--platform=local', '--dry-run=extract'], {
    encoding: 'utf8',
    env: {
        ...process.env,
        LOG_FORMAT: 'json',
        LOG_LEVEL: 'debug',
        // The local platform cannot clone submodules. Each submodule runs this check in its own repository.
        RENOVATE_FORCE: JSON.stringify({ cloneSubmodules: false }),
    },
    maxBuffer: Number.POSITIVE_INFINITY,
    stdio: ['ignore', 'pipe', 'inherit'],
});
if (extraction.error) throw extraction.error;

const records = extraction.stdout.split('\n').flatMap((line) => {
    try {
        return [JSON.parse(line)];
    } catch {
        return [];
    }
});

// Require proof that the extraction finished: Renovate can also stop before it reads any file.
const total = records.find((record) => record.msg === 'Dependency extraction complete')?.stats?.total;

// Renovate catches most parse errors, logs them, often at debug level, and goes on without the file. For example, it
// drops a pnpm-workspace.yaml with a number as an override, which pnpm accepts. So any error logged once it started
// on the repository fails the check, except from managers that try every file with a common name. A few managers log
// no error for a file with invalid syntax (HCL, Chart.yaml): the linters of those files report it, not this check.
const isExpected = ({ msg, packageFile }) =>
    msg === 'Not a Home Assistant manifest' ||
    (msg === 'Failed to parse helm-values YAML' && packageFile?.includes('/templates/'));
const started = records.findIndex((record) => record.msg === 'Repository started');
const errors = records.slice(started + 1).filter((record) => record.err && !isExpected(record));

if (!total?.fileCount || errors.length > 0) {
    const WARN = 40;
    const causes = errors.length > 0 ? errors : records.filter((record) => record.level >= WARN);
    const lines = causes.map(({ msg, packageFile, fileName, filePath, err, errorMessage }) => {
        const detail = err?.issues ? JSON.stringify(err.issues) : (err?.stack ?? err?.message ?? errorMessage);
        return [msg, packageFile ?? fileName ?? filePath, detail].filter(Boolean).join(': ');
    });
    for (const line of new Set(lines)) console.error(line);
    console.error('Renovate cannot read all dependency files of this repository, so it would stop updating them.');
    process.exit(1);
}
console.log(`Renovate read ${total.fileCount} dependency files (${total.depCount} dependencies).`);
