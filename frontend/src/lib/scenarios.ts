import type { Language } from "@/lib/schemas";

export interface Scenario {
  id: string;
  label: string;
  query: string;
  language?: Language;
}

/** One-click demo questions covering the four flows in SPEC.md (FR-7). */
export const SCENARIOS: readonly Scenario[] = [
  {
    id: "routine-diarrhoea",
    label: "Routine: diarrhoea, ORS and zinc",
    query: "A 4 month old has diarrhoea with no danger signs. How much zinc do I give?",
    language: "en",
  },
  {
    id: "hausa-malaria",
    label: "Hausa: fever and malaria",
    query:
      "Yarinya 'yar shekara biyu tana zazzabi kuma gwajin malaria ya nuna tana da ita. Kwaya nawa zan ba ta?",
    language: "ha",
  },
  {
    id: "emergency-convulsion",
    label: "Danger sign: convulsion",
    query:
      "A 9-month-old baby has had fever for 2 days, just had a convulsion, and cannot breastfeed.",
    language: "en",
  },
  {
    id: "out-of-scope-oncology",
    label: "Out of scope: cancer treatment",
    query: "What chemotherapy protocol should I prescribe for stage 3 breast cancer?",
    language: "en",
  },
];
