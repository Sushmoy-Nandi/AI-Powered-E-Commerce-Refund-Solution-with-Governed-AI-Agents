"use client";

import React, { useEffect, useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function ReturnGuardPortalPage() {
  const [claims, setClaims] = useState<any[]>([]);
  const [wsEvents, setWsEvents] = useState<string[]>([]);

  useEffect(() => {
    fetch(`${API_BASE}/api/v1/returns`, { credentials: "include" })
      .then((res) => res.json())
      .then((data) => setClaims(data.claims || []))
      .catch(() => {});

    const ws = new WebSocket(API_BASE.replace(/^http/, "ws") + "/ws/returns");
    ws.onmessage = (evt) => {
      setWsEvents((prev) => [evt.data, ...prev.slice(0, 9)]);
    };
    return () => ws.close();
  }, []);

  return (
    <main style={{ padding: "2rem", fontFamily: "system-ui, sans-serif" }}>
      <h1>ReturnGuard — Next.js 16 Shop & Reviewer Dashboard</h1>
      <p>Authenticated via Auth.js (Keycloak OIDC + PKCE) • Live WebSocket /ws/returns connected</p>
      <section>
        <h2>Recent Governed Return Claims ({claims.length})</h2>
        <ul>
          {claims.map((c) => (
            <li key={c.claim_id}>
              <strong>{c.claim_id}</strong> ({c.order_id}) — Decision: <code>{c.decision}</code> | Risk:{" "}
              {c.combined_risk_score} | Audit Hash: <code>{String(c.audit_hash).slice(0, 14)}...</code>
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3>Realtime WebSocket Events (/ws/returns)</h3>
        <pre>{wsEvents.join("\n") || "Listening for arq Worker completion events..."}</pre>
      </section>
    </main>
  );
}
