import type { CacheStorageSummary } from './types';

const AVATAR_DB_NAME = 'face-to-face-avatars-v1';
const AVATAR_STORE = 'avatars';
const WEBLLM_OPFS_ROOT_DIR = 'tvmjs-opfs-store';

interface OpfsDirectoryLike {
  getDirectoryHandle: (
    name: string,
    options?: { create?: boolean },
  ) => Promise<OpfsDirectoryLike>;
  removeEntry: (name: string, options?: { recursive?: boolean }) => Promise<void>;
  values?: () => AsyncIterable<unknown>;
}

async function hasWebLlmOpfsCache(): Promise<boolean> {
  try {
    if (typeof navigator === 'undefined' || typeof navigator.storage?.getDirectory !== 'function') {
      return false;
    }
    const root = (await navigator.storage.getDirectory()) as unknown as OpfsDirectoryLike;
    const storeDir = await root.getDirectoryHandle(WEBLLM_OPFS_ROOT_DIR);
    if (typeof storeDir.values === 'function') {
      for await (const _entry of storeDir.values()) {
        return true;
      }
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function clearWebLlmOpfsCache(): Promise<void> {
  try {
    if (typeof navigator === 'undefined' || typeof navigator.storage?.getDirectory !== 'function') {
      return;
    }
    const root = (await navigator.storage.getDirectory()) as unknown as OpfsDirectoryLike;
    await root.removeEntry(WEBLLM_OPFS_ROOT_DIR, { recursive: true });
  } catch {
    // Ignore when OPFS directory does not exist or is unavailable
  }
}

export async function inspectModelCaches(): Promise<CacheStorageSummary> {
  const summary: CacheStorageSummary = {
    supported: typeof caches !== 'undefined',
    usageBytes: 0,
    quotaBytes: 0,
    caches: {
      webllm: false,
      transformers: false,
      zonos: false,
      kokoro: false,
      supertonic: false,
      customAvatarsCount: 0,
    },
    cacheNames: [],
  };

  try {
    if (navigator.storage?.estimate) {
      const estimate = await navigator.storage.estimate();
      summary.usageBytes = estimate.usage ?? 0;
      summary.quotaBytes = estimate.quota ?? 0;
    }
  } catch {
    // Storage estimate unavailable in private browsing
  }

  try {
    if (typeof caches !== 'undefined') {
      const names = await caches.keys();
      summary.cacheNames = names;

      for (const name of names) {
        const lower = name.toLowerCase();
        if (lower.includes('webllm')) {
          const cache = await caches.open(name);
          const keys = await cache.keys();
          if (keys.length > 0) summary.caches.webllm = true;
        }
        if (lower.includes('transformers')) {
          const cache = await caches.open(name);
          const keys = await cache.keys();
          for (const req of keys) {
            const url = req.url.toLowerCase();
            if (url.includes('whisper')) summary.caches.transformers = true;
            if (url.includes('kokoro')) summary.caches.kokoro = true;
            if (url.includes('supertonic')) summary.caches.supertonic = true;
          }
        }
        if (lower.includes('zonos3')) {
          const cache = await caches.open(name);
          const keys = await cache.keys();
          if (keys.length > 0) summary.caches.zonos = true;
        }
        if (lower.includes('supertonic')) {
          const cache = await caches.open(name);
          const keys = await cache.keys();
          if (keys.length > 0) summary.caches.supertonic = true;
        }
      }
    }
  } catch {
    // Cache API inspection blocked
  }

  try {
    if (!summary.caches.webllm && (await hasWebLlmOpfsCache())) {
      summary.caches.webllm = true;
      summary.cacheNames.push('webllm/opfs');
    }
  } catch {
    // OPFS inspection unavailable
  }

  try {
    const avatars = await listStoredCustomAvatars();
    summary.caches.customAvatarsCount = avatars.length;
  } catch {
    // IndexedDB unavailable
  }

  return summary;
}

export async function clearAllModelCaches(): Promise<void> {
  if (typeof caches !== 'undefined') {
    const names = await caches.keys();
    await Promise.all(
      names
        .filter((n) => {
          const lower = n.toLowerCase();
          return (
            lower.includes('webllm') ||
            lower.includes('transformers') ||
            lower.includes('zonos3') ||
            lower.includes('onnx') ||
            lower.includes('kokoro') ||
            lower.includes('supertonic')
          );
        })
        .map((n) => caches.delete(n)),
    );
  }
  await clearWebLlmOpfsCache();
}

export function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / Math.pow(1024, idx);
  return `${value.toFixed(idx >= 2 ? 1 : 0)} ${units[idx]}`;
}

function openAvatarDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(AVATAR_DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(AVATAR_STORE)) {
        db.createObjectStore(AVATAR_STORE, { keyPath: 'personaId' });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export interface StoredAvatarRecord {
  personaId: string;
  fileName: string;
  blob: Blob;
  updatedAt: number;
}

export async function saveCustomAvatar(
  personaId: string,
  fileName: string,
  blob: Blob,
): Promise<void> {
  const db = await openAvatarDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(AVATAR_STORE, 'readwrite');
    tx.objectStore(AVATAR_STORE).put({
      personaId,
      fileName,
      blob,
      updatedAt: Date.now(),
    } satisfies StoredAvatarRecord);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function loadCustomAvatar(
  personaId: string,
): Promise<StoredAvatarRecord | null> {
  try {
    const db = await openAvatarDb();
    const record = await new Promise<StoredAvatarRecord | null>((resolve, reject) => {
      const tx = db.transaction(AVATAR_STORE, 'readonly');
      const req = tx.objectStore(AVATAR_STORE).get(personaId);
      req.onsuccess = () => resolve((req.result as StoredAvatarRecord) ?? null);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return record;
  } catch {
    return null;
  }
}

export async function deleteCustomAvatar(personaId: string): Promise<void> {
  const db = await openAvatarDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(AVATAR_STORE, 'readwrite');
    tx.objectStore(AVATAR_STORE).delete(personaId);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
  db.close();
}

export async function listStoredCustomAvatars(): Promise<StoredAvatarRecord[]> {
  const db = await openAvatarDb();
  const list = await new Promise<StoredAvatarRecord[]>((resolve, reject) => {
    const tx = db.transaction(AVATAR_STORE, 'readonly');
    const req = tx.objectStore(AVATAR_STORE).getAll();
    req.onsuccess = () => resolve((req.result as StoredAvatarRecord[]) ?? []);
    req.onerror = () => reject(req.error);
  });
  db.close();
  return list;
}
