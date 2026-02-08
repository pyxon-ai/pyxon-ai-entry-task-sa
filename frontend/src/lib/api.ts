const API_BASE = import.meta.env.VITE_API_URL || "https://pyxon-rag-production.up.railway.app/api";

export interface UploadResponse {
  document_id: string;
  name: string;
  chunk_count: number;
  chunk_strategy: string;
  status: string;
}

export interface DocumentInfo {
  id: string;
  name: string;
  file_type: string;
  file_size: number | null;
  chunk_count: number;
  chunk_strategy: string | null;
  status: string;
  created_at: string;
}

export interface ChunkResult {
  text: string;
  score: number;
  chunk_type: string;
  document_name: string;
  chunk_index: number;
}

export interface QueryResponse {
  answer: string;
  chunks: ChunkResult[];
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `Request failed: ${res.status}`);
  }
  return res.json();
}

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  return request<UploadResponse>("/upload", { method: "POST", body: form });
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  return request<DocumentInfo[]>("/documents");
}

export async function deleteDocument(id: string): Promise<void> {
  await request(`/documents/${id}`, { method: "DELETE" });
}

export async function queryDocuments(
  question: string,
  documentId?: string,
  topK?: number
): Promise<QueryResponse> {
  return request<QueryResponse>("/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      document_id: documentId || null,
      top_k: topK || 5,
    }),
  });
}

