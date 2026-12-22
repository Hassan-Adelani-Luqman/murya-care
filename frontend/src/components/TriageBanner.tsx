import { Ban, CircleCheck, Clock, Siren, type LucideIcon } from "lucide-react";
import { TRIAGE_LABELS } from "@/lib/guidance";
import type { Language, TriageLevel } from "@/lib/schemas";

const STYLES: Record<TriageLevel, { icon: LucideIcon; className: string }> = {
  EMERGENCY: {
    icon: Siren,
    className: "border-emergency-border bg-emergency-bg text-emergency-fg",
  },
  URGENT_FOLLOWUP: {
    icon: Clock,
    className: "border-urgent-border bg-urgent-bg text-urgent-fg",
  },
  ROUTINE: {
    icon: CircleCheck,
    className: "border-routine-border bg-routine-bg text-routine-fg",
  },
  OUT_OF_SCOPE: {
    icon: Ban,
    className: "border-neutral-border bg-neutral-bg text-neutral-fg",
  },
};

interface TriageBannerProps {
  level: TriageLevel;
  escalationRequired: boolean;
  escalationReason: string | null;
  language: Language;
}

/** Triage level as icon + text + colour, so it never depends on colour alone. */
export function TriageBanner({
  level,
  escalationRequired,
  escalationReason,
  language,
}: TriageBannerProps) {
  const { icon: Icon, className } = STYLES[level];
  const emergency = level === "EMERGENCY";
  return (
    <div
      role={emergency ? "alert" : "status"}
      data-triage={level}
      className={`flex items-start gap-3 rounded-lg border-2 p-4 ${className}`}
    >
      <Icon aria-hidden="true" className="mt-0.5 size-7 shrink-0" strokeWidth={2.25} />
      <div className="min-w-0">
        <p className="text-lg font-bold">{TRIAGE_LABELS[level]}</p>
        {escalationRequired && (
          <p className="mt-1 font-medium" lang={language}>
            {escalationReason ?? "Refer the patient to a health facility now."}
          </p>
        )}
      </div>
    </div>
  );
}
