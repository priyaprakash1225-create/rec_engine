const API_BASE = 'http://localhost:8000';

export async function fetchMetadata() {
  const res = await fetch(`${API_BASE}/api/metadata`);
  if (!res.ok) throw new Error('Failed to fetch metadata');
  return res.json();
}

export async function fetchUsers(limit = 50, offset = 0) {
  const res = await fetch(`${API_BASE}/api/users?limit=${limit}&offset=${offset}`);
  if (!res.ok) throw new Error('Failed to fetch users');
  return res.json();
}

export async function fetchUserHistory(userId) {
  const res = await fetch(`${API_BASE}/api/users/${encodeURIComponent(userId)}/history`);
  if (!res.ok) throw new Error('Failed to fetch user history');
  return res.json();
}

export async function fetchRecommendations(userId, model = 'hybrid', n = 10) {
  const res = await fetch(
    `${API_BASE}/api/recommend/${encodeURIComponent(userId)}?model=${model}&n=${n}`
  );
  if (!res.ok) throw new Error('Failed to fetch recommendations');
  return res.json();
}

export async function fetchSimilarItems(itemId, n = 10) {
  const res = await fetch(
    `${API_BASE}/api/similar/${encodeURIComponent(itemId)}?n=${n}`
  );
  if (!res.ok) throw new Error('Failed to fetch similar items');
  return res.json();
}

export async function fetchModelComparison() {
  const res = await fetch(`${API_BASE}/api/models/compare`);
  if (!res.ok) throw new Error('Failed to fetch model comparison');
  return res.json();
}

export async function fetchItems(limit = 50, offset = 0) {
  const res = await fetch(`${API_BASE}/api/items?limit=${limit}&offset=${offset}`);
  if (!res.ok) throw new Error('Failed to fetch items');
  return res.json();
}

// NLP Endpoints
export async function extractEntities(text) {
  const res = await fetch(`${API_BASE}/api/nlp/extract`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error('Failed to extract entities');
  return res.json();
}

export async function fetchItemEntities(itemId) {
  const res = await fetch(`${API_BASE}/api/nlp/entities/${encodeURIComponent(itemId)}`);
  if (!res.ok) throw new Error('Failed to fetch item entities');
  return res.json();
}

export async function fetchNLPStats() {
  const res = await fetch(`${API_BASE}/api/nlp/stats`);
  if (!res.ok) throw new Error('Failed to fetch NLP stats');
  return res.json();
}


