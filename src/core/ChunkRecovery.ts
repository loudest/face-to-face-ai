const CHUNK_RELOAD_STORAGE_KEY = 'face-to-face-chunk-reload-ts';
const CHUNK_RELOAD_COOLDOWN_MS = 30_000;

const STALE_CHUNK_PATTERN =
  /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module|Unable to preload CSS/i;

export function isStaleChunkError(err: unknown): boolean {
  const msg =
    err instanceof Error
      ? err.message
      : typeof err === 'string'
        ? err
        : String(err ?? '');
  return STALE_CHUNK_PATTERN.test(msg);
}

/**
 * Triggers a single guarded page reload when a stale open tab tries to load a hashed
 * JS chunk that was replaced by a newer deployment. Returns true if a reload was initiated.
 */
export function tryRecoverFromStaleChunkError(
  err: unknown,
  options?: {
    now?: number;
    storage?: Pick<Storage, 'getItem' | 'setItem'> | null;
    reload?: () => void;
  },
): boolean {
  if (!isStaleChunkError(err)) return false;

  const now = options?.now ?? Date.now();
  const storage =
    options?.storage !== undefined
      ? options.storage
      : typeof sessionStorage !== 'undefined'
        ? sessionStorage
        : null;

  try {
    const lastStr = storage?.getItem(CHUNK_RELOAD_STORAGE_KEY);
    const lastTs = lastStr ? Number(lastStr) : 0;
    if (Number.isFinite(lastTs) && lastTs > 0 && now - lastTs < CHUNK_RELOAD_COOLDOWN_MS) {
      return false;
    }
    storage?.setItem(CHUNK_RELOAD_STORAGE_KEY, String(now));
  } catch {
    // Continue to reload even if sessionStorage is restricted
  }

  const doReload =
    options?.reload ??
    (typeof window !== 'undefined' ? () => window.location.reload() : undefined);
  if (!doReload) return false;

  doReload();
  return true;
}

/**
 * Runs a Vite dynamic import and automatically recovers once if the page is running
 * a stale index.html referencing replaced asset chunk hashes.
 */
export async function importWithChunkRecovery<T>(loader: () => Promise<T>): Promise<T> {
  try {
    return await loader();
  } catch (err) {
    if (tryRecoverFromStaleChunkError(err)) {
      // Keep the caller pending briefly while the browser reloads to avoid flashing a transient error banner
      await new Promise<never>(() => {});
    }
    throw err;
  }
}
