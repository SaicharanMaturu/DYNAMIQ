"use client";

import React from "react";
import { useRouter } from "next/navigation";
import { Bot } from "lucide-react";

interface ExplainWithAssistantButtonProps {
  systemId?: string;
  question: string;
  contextPayload: Record<string, any>;
  label?: string;
  className?: string;
}

export const ASSISTANT_HANDOFF_KEY = "dynamiq_assistant_handoff_v1";

export function ExplainWithAssistantButton({
  systemId,
  question,
  contextPayload,
  label = "Explain with Scientific Assistant",
  className = "",
}: ExplainWithAssistantButtonProps) {
  const router = useRouter();

  const handleClick = () => {
    if (typeof window !== "undefined") {
      try {
        window.localStorage.setItem(
          ASSISTANT_HANDOFF_KEY,
          JSON.stringify({
            system_id: systemId || null,
            question,
            verified_context: contextPayload,
            created_at: new Date().toISOString(),
          })
        );
      } catch {
        // Ignore storage quota issues; URL handoff still opens assistant
      }
    }
    router.push("/assistant");
  };

  return (
    <button onClick={handleClick} className={`sci-btn-secondary ${className}`}>
      <Bot className="h-3.5 w-3.5 text-violet-400" />
      {label}
    </button>
  );
}
