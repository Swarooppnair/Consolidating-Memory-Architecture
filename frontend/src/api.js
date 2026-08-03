const BASE_URL = "http://localhost:8000";

export async function sendMessage(message) {
  const res = await fetch(`${BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  if (!res.ok) throw new Error("Failed to send message");
  return res.json();
}

export async function fetchEpisodes() {
  const res = await fetch(`${BASE_URL}/episodes`);
  if (!res.ok) throw new Error("Failed to fetch episodes");
  return res.json();
}

export async function searchEpisodes(query) {
  const res = await fetch(`${BASE_URL}/search?q=${encodeURIComponent(query)}`);
  if (!res.ok) throw new Error("Failed to search episodes");
  return res.json();
}

export async function deleteEpisode(id) {
  const res = await fetch(`${BASE_URL}/episodes/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete episode");
  return res.json();
}

export async function restoreEpisode(id) {
  const res = await fetch(`${BASE_URL}/episodes/${id}/restore`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to restore episode");
  return res.json();
}

export async function fetchFacts() {
  const res = await fetch(`${BASE_URL}/facts`);
  if (!res.ok) throw new Error("Failed to fetch facts");
  return res.json();
}

export async function triggerConsolidation(batchSize = 20) {
  const res = await fetch(`${BASE_URL}/consolidate?batch_size=${batchSize}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error("Failed to trigger consolidation");
  return res.json();
}

export async function deleteFact(id) {
  const res = await fetch(`${BASE_URL}/facts/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete fact");
  return res.json();
}

export async function restoreFact(id) {
  const res = await fetch(`${BASE_URL}/facts/${id}/restore`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to restore fact");
  return res.json();
}
