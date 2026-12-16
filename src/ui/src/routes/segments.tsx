import { useQuery } from "@tanstack/react-query";
import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowUpRight, Layers3 } from "lucide-react";

import { segmentSearchSchema } from "@/lib/dashboard-search";
import { demoApi } from "@/lib/santander-api";

export const Route = createFileRoute("/segments")({
  validateSearch: segmentSearchSchema,
  head: () => ({
    meta: [
      { title: "Segments — Are You Still Banking With Us?" },
      {
        name: "description",
        content:
          "Explore customer groups in the February 2016 demonstration snapshot.",
      },
    ],
  }),
  component: SegmentsPage,
});

const number = new Intl.NumberFormat("en-US");
const mean = new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 });
const displayMean = (value: number | null) =>
  value === null ? "—" : mean.format(value);

function SegmentsPage() {
  const { cluster } = Route.useSearch();
  const groups = useQuery({
    queryKey: ["segments"],
    queryFn: ({ signal }) => demoApi.segments(signal),
  });
  const clusterId = /^\d{1,6}$/.test(cluster ?? "")
    ? Number(cluster)
    : groups.data?.items[0]?.cluster_id;
  const details = useQuery({
    queryKey: ["segment", clusterId],
    queryFn: ({ signal }) => demoApi.segment(clusterId!, signal),
    enabled: clusterId !== undefined,
  });
  const detail = details.data;
  const largest = Math.max(
    1,
    ...(groups.data?.items.map((group) => group.customers) ?? []),
  );

  return (
    <div className="space-y-7">
      <header>
        <h1 className="text-3xl font-semibold tracking-tight text-foreground">
          Segments
        </h1>
        <p className="mt-2 text-sm text-muted-foreground">
          C0 behavior clusters for the February 2016 snapshot.
        </p>
      </header>

      {groups.isPending && <p role="status">Loading segments…</p>}
      {groups.error && <p role="alert">{groups.error.message}</p>}
      <section
        className="grid gap-4 lg:grid-cols-3"
        aria-label="Customer segments"
      >
        {groups.data?.items.map((group) => (
          <Link
            key={group.cluster_id}
            to="/segments"
            search={{ cluster: String(group.cluster_id) }}
            aria-current={group.cluster_id === clusterId ? "true" : undefined}
            className={`rounded-2xl border bg-card p-5 shadow-sm transition-colors hover:border-brand-blue ${group.cluster_id === clusterId ? "border-brand-blue" : "border-border"}`}
          >
            <div className="flex items-center justify-between gap-3">
              <h2 className="text-lg font-semibold">
                Cluster {group.cluster_id}
              </h2>
              <span className="flex size-10 items-center justify-center rounded-xl bg-brand-blue-soft text-brand-blue">
                <Layers3 aria-hidden="true" className="size-5" />
              </span>
            </div>
            <p className="mt-3 text-sm font-medium">
              {number.format(group.customers)} customers
            </p>
            <div className="mt-2 h-2 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full bg-brand-blue transition-[width]"
                style={{ width: `${(group.customers / largest) * 100}%` }}
              />
            </div>
            <p className="mt-4 text-xs text-muted-foreground">
              {number.format(group.active_customers)} active ·{" "}
              {number.format(group.priority_customers)} priority
            </p>
            <span className="mt-4 inline-flex items-center gap-1 text-xs font-semibold text-brand-blue">
              View profile{" "}
              <ArrowUpRight aria-hidden="true" className="size-3.5" />
            </span>
          </Link>
        ))}
      </section>
      {clusterId !== undefined && details.isPending && (
        <p role="status">Loading cluster profile…</p>
      )}
      {details.error && <p role="alert">{details.error.message}</p>}
      {detail && (
        <>
          <section className="overflow-hidden rounded-2xl border border-border bg-card shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border p-4 sm:px-6">
              <div>
                <h2 className="text-base font-semibold">
                  Cluster {clusterId} profile
                </h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  Fit snapshot {detail.fit_month}
                </p>
              </div>
              <Link
                to="/"
                search={{ segment: String(clusterId), page: 1 }}
                className="text-sm font-semibold text-brand-blue"
              >
                View customers in this cluster
              </Link>
            </div>
            <div className="max-h-96 overflow-auto">
              <table className="w-full min-w-[440px] text-left text-sm">
                <thead className="sticky top-0 bg-brand-blue-soft">
                  <tr>
                    {[
                      "Feature",
                      "Cluster mean",
                      "Overall mean",
                      "Observed",
                    ].map((heading) => (
                      <th key={heading} className="p-3">
                        {heading}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {detail.profile.map((feature) => (
                    <tr key={feature.feature}>
                      <td className="p-3">
                        {feature.feature_label ??
                          feature.feature.replaceAll("_", " ")}
                      </td>
                      <td className="p-3">{displayMean(feature.mean)}</td>
                      <td className="p-3">
                        {displayMean(feature.all_customer_mean)}
                      </td>
                      <td className="p-3">{number.format(feature.observed)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
          <section className="overflow-hidden rounded-2xl border border-border bg-card shadow-sm">
            <h2 className="p-4 text-base font-semibold sm:px-6">
              Observed transition history
            </h2>
            {detail.transitions.length ? (
              <div className="max-h-80 overflow-auto">
                <table className="w-full min-w-[480px] text-left text-sm">
                  <thead className="sticky top-0 bg-brand-gold-soft text-brand-gold-foreground">
                    <tr>
                      {["Months", "From", "To", "Customers", "Rate"].map(
                        (heading) => (
                          <th key={heading} className="p-3">
                            {heading}
                          </th>
                        ),
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {detail.transitions.map((row) => (
                      <tr
                        key={`${row.as_of_month}-${row.cluster_from}-${row.cluster_to}`}
                      >
                        <td className="whitespace-nowrap p-3">
                          {row.as_of_month} → {row.next_month}
                        </td>
                        <td className="p-3">Cluster {row.cluster_from}</td>
                        <td className="p-3">Cluster {row.cluster_to}</td>
                        <td className="p-3">
                          {number.format(row.matched_customers)}
                        </td>
                        <td className="p-3">
                          {(row.transition_rate * 100).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="px-4 pb-4 text-sm text-muted-foreground sm:px-6">
                No observed transitions for this cluster.
              </p>
            )}
          </section>
        </>
      )}
    </div>
  );
}
