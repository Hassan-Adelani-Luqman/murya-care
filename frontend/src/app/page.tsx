import { ShieldCheck } from "lucide-react";
import { Assistant } from "@/components/Assistant";

export default function Home() {
  return (
    <>
      <div className="flex flex-col gap-2">
        <h1 className="text-2xl font-bold sm:text-3xl">Clinical guidance assistant</h1>
        <p className="text-muted">
          Ask in English or Hausa, by voice or text. Answers come only from WHO guidelines for
          community health workers, with the source passage for every answer.
        </p>
        <p className="inline-flex items-center gap-2 self-start rounded-full border border-routine-border bg-routine-bg px-3 py-1 text-sm font-semibold text-routine-fg">
          <ShieldCheck aria-hidden="true" className="size-4" />
          Decision support only. MuryaCare does not diagnose or prescribe.
        </p>
      </div>
      <Assistant />
    </>
  );
}
