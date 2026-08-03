import { useState, useEffect } from "react";
import {
  fetchEpisodes,
  searchEpisodes,
  deleteEpisode,
  restoreEpisode,
  fetchFacts,
  triggerConsolidation,
  deleteFact,
  restoreFact,
} from "./api";

export default function MemoryPanel() {
  const [activeTab, setActiveTab] = useState("episodes");
  const [episodes, setEpisodes] = useState([]);
  const [facts, setFacts] = useState([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [consolidating, setConsolidating] = useState(false);
  const [consolidationResult, setConsolidationResult] = useState(null);

  const loadEpisodes = async () => {
    try {
      if (searchQuery.trim()) {
        const data = await searchEpisodes(searchQuery.trim());
        setEpisodes(data);
      } else {
        const data = await fetchEpisodes();
        setEpisodes(data);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const loadFacts = async () => {
    try {
      const data = await fetchFacts();
      setFacts(data);
    } catch (err) {
      console.error(err);
    }
  };

  useEffect(() => {
    if (activeTab === "episodes") {
      loadEpisodes();
    } else {
      loadFacts();
    }
  }, [activeTab, searchQuery]);

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    loadEpisodes();
  };

  const handleDeleteEpisode = async (id) => {
    await deleteEpisode(id);
    loadEpisodes();
  };

  const handleRestoreEpisode = async (id) => {
    await restoreEpisode(id);
    loadEpisodes();
  };

  const handleConsolidate = async () => {
    setConsolidating(true);
    setConsolidationResult(null);
    try {
      const res = await triggerConsolidation();
      setConsolidationResult(`Extracted ${res.count} new fact(s).`);
      loadFacts();
    } catch (err) {
      setConsolidationResult(`Consolidation failed: ${err.message}`);
    } finally {
      setConsolidating(false);
    }
  };

  const handleDeleteFact = async (id) => {
    await deleteFact(id);
    loadFacts();
  };

  const handleRestoreFact = async (id) => {
    await restoreFact(id);
    loadFacts();
  };

  return (
    <div className="panel memory-panel">
      <div className="panel-header">
        <h2>Memory Inspector</h2>
        <div className="tab-buttons">
          <button
            className={activeTab === "episodes" ? "active" : ""}
            onClick={() => setActiveTab("episodes")}
          >
            Episodic Log
          </button>
          <button
            className={activeTab === "facts" ? "active" : ""}
            onClick={() => setActiveTab("facts")}
          >
            Semantic Facts
          </button>
        </div>
      </div>

      {activeTab === "episodes" && (
        <div className="tab-content">
          <form onSubmit={handleSearchSubmit} className="search-form">
            <input
              type="text"
              placeholder="Search episodic memory..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            {searchQuery && (
              <button type="button" onClick={() => setSearchQuery("")}>
                Clear
              </button>
            )}
          </form>
          <div className="item-list">
            {episodes.length === 0 ? (
              <div className="empty-state">No episodic memories recorded.</div>
            ) : (
              episodes.map((ep) => (
                <div key={ep.id} className={`memory-item ${ep.suppressed ? "suppressed" : ""}`}>
                  <div className="item-header">
                    <span className="badge role-badge">{ep.role}</span>
                    <span className="timestamp">{ep.timestamp?.slice(0, 19)}</span>
                    {ep.suppressed ? (
                      <button
                        className="btn-action restore"
                        onClick={() => handleRestoreEpisode(ep.id)}
                      >
                        Restore
                      </button>
                    ) : (
                      <button
                        className="btn-action delete"
                        onClick={() => handleDeleteEpisode(ep.id)}
                      >
                        Delete
                      </button>
                    )}
                  </div>
                  <div className="item-body">{ep.content}</div>
                </div>
              ))
            )}
          </div>
        </div>
      )}

      {activeTab === "facts" && (
        <div className="tab-content">
          <div className="consolidation-bar">
            <button
              className="btn-consolidate"
              onClick={handleConsolidate}
              disabled={consolidating}
            >
              {consolidating ? "Consolidating..." : "Run Fact Consolidation"}
            </button>
            {consolidationResult && <span className="status-text">{consolidationResult}</span>}
          </div>
          <div className="item-list">
            {facts.length === 0 ? (
              <div className="empty-state">No consolidated facts available.</div>
            ) : (
              facts.map((fact) => (
                <div key={fact.id} className={`memory-item ${fact.suppressed ? "suppressed" : ""}`}>
                  <div className="item-header">
                    <span className="badge category-badge">{fact.category}</span>
                    <span className="timestamp">{fact.created_at?.slice(0, 19)}</span>
                    {fact.suppressed ? (
                      <button
                        className="btn-action restore"
                        onClick={() => handleRestoreFact(fact.id)}
                      >
                        Restore
                      </button>
                    ) : (
                      <button
                        className="btn-action delete"
                        onClick={() => handleDeleteFact(fact.id)}
                      >
                        Delete
                      </button>
                    )}
                  </div>
                  <div className="item-body">{fact.fact}</div>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
