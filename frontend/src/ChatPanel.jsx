import { useState } from "react";
import { sendMessage } from "./api";

export default function ChatPanel({ onMessageSent }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSend = async (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || loading) return;

    const userMsg = { role: "user", content: trimmed, timestamp: new Date().toISOString() };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const data = await sendMessage(trimmed);
      const assistantMsg = {
        role: "assistant",
        content: data.response,
        timestamp: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
      if (onMessageSent) onMessageSent();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: `Error: ${err.message}`, isError: true },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="panel chat-panel">
      <div className="panel-header">
        <h2>Chat Interface</h2>
      </div>
      <div className="chat-history">
        {messages.length === 0 ? (
          <div className="empty-state">No messages yet. Send a message to start chatting.</div>
        ) : (
          messages.map((msg, idx) => (
            <div key={idx} className={`message-bubble ${msg.role} ${msg.isError ? "error" : ""}`}>
              <div className="message-meta">{msg.role}</div>
              <div className="message-content">{msg.content}</div>
            </div>
          ))
        )}
        {loading && (
          <div className="message-bubble assistant loading">
            <div className="message-meta">assistant</div>
            <div className="message-content">Thinking...</div>
          </div>
        )}
      </div>
      <form onSubmit={handleSend} className="chat-input-form">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type your message..."
          disabled={loading}
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </div>
  );
}
