import { useState } from "react";
import { BarChart3, ImageOff } from "lucide-react";

export function BenchmarkPage() {
  const [imgError, setImgError] = useState(false);

  return (
    <div className="mx-auto max-w-4xl px-4 md:px-6 py-8">

      <div className="mb-6">
        <h1 className="text-xl font-semibold">RAGAS Evaluation</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          Retriever quality evaluated with RAGAS (Context Precision & Context Recall)
        </p>
      </div>

      {imgError ? (
        <div className="rounded-lg border border-dashed border-border p-12 text-center">
          <ImageOff className="mx-auto mb-3 size-10 text-muted-foreground/30" />
          <p className="text-sm text-muted-foreground">
            No evaluation results yet.
          </p>
          <p className="mt-2 text-xs text-muted-foreground">
            Run the evaluation script to generate results:
          </p>
          <code className="mt-2 inline-block rounded bg-muted px-3 py-1.5 text-xs font-mono">
            cd backend && python evaluate_rag.py
          </code>
        </div>
      ) : (
        <div className="overflow-hidden rounded-xl border border-border bg-card">
          <img
            src="/ragas_results.png"
            alt="RAGAS Retriever Evaluation Results"
            className="w-full"
            onError={() => setImgError(true)}
          />
        </div>
      )}

      <div className="mt-6 rounded-lg border border-border/50 bg-muted/30 p-4">
        <h2 className="mb-2 text-sm font-medium flex items-center gap-2">
          <BarChart3 className="size-4" />
          About the Metrics
        </h2>
        <dl className="grid gap-3 text-xs sm:grid-cols-2">
          <div>
            <dt className="font-medium text-foreground">Context Precision</dt>
            <dd className="mt-0.5 text-muted-foreground">
              Measures whether the retrieved chunks are relevant to the question.
              Higher means less noise in retrieved results.
            </dd>
          </div>
          <div>
            <dt className="font-medium text-foreground">Context Recall</dt>
            <dd className="mt-0.5 text-muted-foreground">
              Measures whether the retrieved chunks cover the information needed
              to answer the question. Higher means better coverage.
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}
