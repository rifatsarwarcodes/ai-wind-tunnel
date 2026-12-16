import { GALLERY } from "@tunnel/geometry";
import { useRef } from "react";
import type { Session, State } from "./session.ts";

export function Shapes({ session, state }: { session: Session; state: State }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <nav aria-label="Model in the tunnel">
      {GALLERY.map((item) => (
        <button
          key={item.id}
          type="button"
          className="shape"
          aria-pressed={state.shape.id === item.id}
          disabled={state.phase !== "ready"}
          onClick={() => void session.chooseGallery(item.id)}
        >
          {item.name}
        </button>
      ))}
      <button
        type="button"
        className="shape open"
        aria-pressed={state.shape.uploaded}
        disabled={state.phase !== "ready"}
        onClick={() => input.current?.click()}
      >
        {state.shape.uploaded ? state.shape.name : "Open a 3D file"}
      </button>
      <input
        ref={input}
        type="file"
        accept=".stl,.obj,.glb"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void session.openFile(file);
          e.target.value = "";
        }}
      />
    </nav>
  );
}
