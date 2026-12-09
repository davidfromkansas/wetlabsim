"use client";
import { useClerk } from "@clerk/nextjs";
import { useEffect, useState } from "react";

// One "Start" button: goes straight to Google's sign-in (new and returning users alike).
export function StartButton({ returnTo = "/" }: { returnTo?: string } = {}) {
  const { client, loaded } = useClerk();
  const [busy, setBusy] = useState(false);
  // Wake the Modal front while the visitor reads the page and signs in (it can take a few seconds to start).
  useEffect(() => { fetch("/api/wake").catch(() => {}); }, []);
  async function start() {
    if (!loaded || !client || busy) return;
    setBusy(true);
    try {
      await client.signIn.authenticateWithRedirect({
        strategy: "oauth_google",
        redirectUrl: "/sso-callback",
        redirectUrlComplete: returnTo,
      });
    } catch {
      setBusy(false);
    }
  }
  return (
    <button className="land-start" onClick={start} disabled={busy} aria-busy={busy}>
      <span className="land-play" aria-hidden="true">
        <svg width="12" height="12" viewBox="0 0 12 12"><path d="M3 1.8v8.4L10 6z" fill="currentColor" /></svg>
      </span>
      Start
    </button>
  );
}
