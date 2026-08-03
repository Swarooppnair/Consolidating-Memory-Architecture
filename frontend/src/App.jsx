import { useState } from "react";
import ChatPanel from "./ChatPanel";
import MemoryPanel from "./MemoryPanel";

export default function App() {
  const [refreshKey, setRefreshKey] = useState(0);

  const handleMessageSent = () => {
    setRefreshKey((prev) => prev + 1);
  };

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>Consolidating Memory Architecture (CMA)</h1>
        <p className="subtitle">Locally-hosted cognitive memory system for LLM agents</p>
      </header>
      <main className="app-main">
        <ChatPanel onMessageSent={handleMessageSent} />
        <MemoryPanel key={refreshKey} />
      </main>
    </div>
  );
}
