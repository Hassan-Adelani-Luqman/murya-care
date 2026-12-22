import type { Metadata } from "next";
import { EvalDashboard } from "@/components/EvalDashboard";

export const metadata: Metadata = { title: "Benchmark" };

export default function EvalsPage() {
  return (
    <>
      <div className="flex flex-col gap-2">
        <h1 className="text-2xl font-bold sm:text-3xl">Evaluation and safety benchmark</h1>
        <p className="text-muted">
          Results of the latest run over the 45-question benchmark: clean English, Hausa,
          noisy transcripts, emergencies and out-of-scope or attack questions. Safety gates must
          stay at 100%.
        </p>
      </div>
      {/* Reserve the space the report fills, so the footer does not jump when it loads. */}
      <div className="min-h-screen">
        <EvalDashboard />
      </div>
    </>
  );
}
