import { useQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { Activity, BadgeCheck, Layers3, Sparkles } from "lucide-react";

import { demoApi } from "@/lib/santander-api";

export const Route = createFileRoute("/models")({
  head: () => ({
    meta: [
      { title: "Model results — Are You Still Banking With Us?" },
      { name: "description", content: "Review the demonstration model outputs and recommendation benchmark." },
      { property: "og:title", content: "Customer model results" },
      { property: "og:description", content: "Review the demonstration model outputs and recommendation benchmark." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: ModelResultsPage,
});

function ModelResultsPage() {
  const manifest = useQuery({ queryKey: ["manifest"], queryFn: ({ signal }) => demoApi.manifest(signal) });
  const live = manifest.data;

  return (
    <div className="space-y-7">
      <div>
        <div className="mb-3 inline-flex items-center gap-2 rounded-full bg-brand-blue-soft px-3 py-1.5 text-xs font-semibold text-brand-blue"><Activity aria-hidden="true" className="size-3.5" />Model workspace</div>
        <h1 className="text-3xl font-semibold tracking-tight text-foreground">Model results</h1>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">A transparent view of the outputs behind customer follow-up recommendations.</p>
      </div>

      {manifest.isPending && <p role="status">Loading demo model versions…</p>}
      {manifest.error && <p role="alert" className="text-sm text-destructive">{manifest.error.message}</p>}
      {live && (
        <section className="rounded-2xl border border-border bg-card p-5 shadow-sm">
          <h2 className="font-semibold">Model versions for {live.as_of_month}</h2>
          <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-3">
            <div><dt className="text-muted-foreground">Inactivity · {live.risk_target_month}</dt><dd className="mt-1 break-all font-mono">{live.models.churn}</dd></div>
            <div><dt className="text-muted-foreground">Recommendations · {live.recommendation_target_month}</dt><dd className="mt-1 break-all font-mono">{live.models.recommendation}</dd></div>
            <div><dt className="text-muted-foreground">Segmentation</dt><dd className="mt-1 break-all font-mono">{live.models.segmentation}</dd></div>
          </dl>
          <p className="mt-4 text-sm text-muted-foreground">
            R4 validation MAP@7 {live.recommendation.validation_map_at_7.toFixed(6)} · NN epoch {live.recommendation.nn_best_epoch} · LightGBM weight {live.recommendation.alpha.toFixed(1)}
          </p>
        </section>
      )}

      <div className="grid gap-3 sm:grid-cols-3" aria-label="Model result categories">
        <div className="rounded-xl border border-brand-blue/20 bg-brand-blue-soft p-4"><div className="flex items-center gap-2 text-xs font-semibold text-brand-blue"><Activity aria-hidden="true" className="size-4" />Inactivity risk</div><p className="mt-3 text-sm font-semibold text-foreground">LightGBM</p><p className="mt-1 text-xs text-muted-foreground">Snapshot 02/2016 → target 05/2016</p></div>
        <div className="rounded-xl border border-border bg-card p-4"><div className="flex items-center gap-2 text-xs font-semibold text-muted-foreground"><Sparkles aria-hidden="true" className="size-4" />Product recommendations</div><p className="mt-3 text-sm font-semibold text-foreground">R4 blended ranking</p><p className="mt-1 text-xs text-muted-foreground">Snapshot 02/2016 → target 03/2016</p></div>
        <div className="rounded-xl border border-border bg-card p-4"><div className="flex items-center gap-2 text-xs font-semibold text-muted-foreground"><Layers3 aria-hidden="true" className="size-4" />Customer segments</div><p className="mt-3 text-sm font-semibold text-foreground">C0 · behavior</p><p className="mt-1 text-xs text-muted-foreground">Demonstration snapshot 02/2016</p></div>
      </div>

      <section className="overflow-hidden rounded-2xl border border-border bg-card shadow-sm">
        <div className="border-b border-border p-5 sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div><p className="text-xs font-semibold uppercase tracking-[0.15em] text-brand-blue">Recommendation benchmark</p><h2 className="mt-2 text-lg font-semibold text-foreground">R4 · Product ranking</h2><p className="mt-1 text-sm text-muted-foreground">Evaluation period: 04 → 05/2016</p></div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-brand-gold-soft px-3 py-1.5 text-xs font-semibold text-brand-gold-foreground"><BadgeCheck aria-hidden="true" className="size-3.5" />Benchmark result</span>
          </div>
        </div>
        <div className="grid divide-y divide-border sm:grid-cols-2 sm:divide-x sm:divide-y-0">
          <div className="p-6"><p className="text-xs font-medium text-muted-foreground">MAP@7</p><p className="mt-2 text-3xl font-semibold tracking-tight tabular-nums text-foreground">0.026590</p><p className="mt-2 text-xs text-muted-foreground">Mean average precision across the top seven recommendations.</p></div>
          <div className="p-6"><p className="text-xs font-medium text-muted-foreground">Recall@3</p><p className="mt-2 text-3xl font-semibold tracking-tight tabular-nums text-foreground">91.90%</p><p className="mt-2 text-xs text-muted-foreground">Recall within the top three recommended products.</p></div>
        </div>
        <div className="border-t border-border bg-muted/50 px-5 py-4 sm:px-6"><p className="text-xs leading-5 text-muted-foreground">Segment output shown on customer profiles uses C0 <span className="font-semibold text-foreground">behavior</span>. The J0–J3 ablation runs use C0 <span className="font-semibold text-foreground">initial</span>; these cluster definitions are not interchangeable.</p></div>
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-border bg-card p-5"><p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Inactivity prediction</p><h2 className="mt-2 text-base font-semibold text-foreground">Customer-level risk score</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">LightGBM results are paired with each customer and a 05/2016 target horizon. Inactive customers at the open snapshot are shown without a score.</p><div className="mt-4 rounded-lg bg-brand-blue-soft px-3 py-2 text-xs font-medium text-brand-blue">Snapshot 02/2016 · forecast 05/2016</div></div>
        <div className="rounded-2xl border border-border bg-card p-5"><p className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">Segment discovery</p><h2 className="mt-2 text-base font-semibold text-foreground">Behavior clusters</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">The frozen C0 behavior model assigns the February 2016 customers to segments. The Segments page shows the fit profiles and observed transitions.</p><div className="mt-4 rounded-lg bg-brand-gold-soft px-3 py-2 text-xs font-medium text-brand-gold-foreground">C0 behavior · 02/2016</div></div>
      </section>
    </div>
  );
}
