import { useState } from "react";
import type { Session, State } from "./session.ts";

export function Share({ session, state }: { session: Session; state: State }) {
  const [copied, setCopied] = useState(false);
  const ready = state.stage === "checked" || state.stage === "solved";

  const copy = async (): Promise<void> => {
    const link = session.link();
    if (!link) return;
    history.replaceState(null, "", link);
    await navigator.clipboard.writeText(location.href);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const save = async (): Promise<void> => {
    const blob = await session.exportFlow();
    if (!blob) return;
    const anchor = document.createElement("a");
    anchor.href = URL.createObjectURL(blob);
    anchor.download = `${state.shape.name.toLowerCase()}-re${Math.round(state.reynolds)}.vti`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(anchor.href), 10_000);
  };

  return (
    <div className="share">
      {!state.shape.uploaded && (
        <button type="button" className="shape" onClick={() => void copy()}>
          {copied ? "Link copied" : "Copy link"}
        </button>
      )}
      <button
        type="button"
        className="shape"
        disabled={!ready}
        title="Opens in ParaView"
        onClick={() => void save()}
      >
        Save flow
      </button>
    </div>
  );
}
