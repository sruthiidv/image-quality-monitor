import type { Analysis, HistoryPage } from './types';

const base = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');

async function parse<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body?.error?.message || `Request failed (${response.status})`);
  return body as T;
}

export async function uploadImage(file: File): Promise<Analysis> {
  const form = new FormData();
  form.append('file', file);
  return parse<Analysis>(await fetch(`${base}/api/v1/analyses`, { method: 'POST', body: form }));
}

export async function getHistory(limit = 20, offset = 0): Promise<HistoryPage> {
  return parse<HistoryPage>(await fetch(`${base}/api/v1/analyses?limit=${limit}&offset=${offset}`));
}

export async function getAnalysis(id: string): Promise<Analysis> {
  return parse<Analysis>(await fetch(`${base}/api/v1/analyses/${encodeURIComponent(id)}`));
}
