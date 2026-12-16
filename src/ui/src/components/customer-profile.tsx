import { useQuery } from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { ArrowLeft, ArrowUpRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { demoApi } from "@/lib/santander-api";

const cardClass =
  "space-y-3 rounded-2xl border border-border bg-card p-5 shadow-sm";
const percent = (value: number) => (value * 100).toFixed(2) + "%";

export function CustomerProfile({
  id,
  onBack,
}: {
  id: string;
  onBack: () => void;
}) {
  const profile = useQuery({
    queryKey: ["customer", id],
    queryFn: ({ signal }) => demoApi.detail(id, signal),
  });
  const data = profile.data;

  return (
    <div className="space-y-6">
      <Button variant="ghost" onClick={onBack}>
        <ArrowLeft aria-hidden="true" /> Back to customer list
      </Button>
      <h1 className="text-3xl font-semibold tracking-tight">Customer {id}</h1>
      {profile.isPending && <p role="status">Loading profile…</p>}
      {profile.error && <p role="alert">{profile.error.message}</p>}
      {data && (
        <>
          <div className="flex flex-wrap gap-4 text-sm text-muted-foreground">
            <span className="capitalize">{data.customer.activity}</span>
            <span>Age {data.customer.age ?? "unknown"}</span>
            <span>
              Tenure{" "}
              {data.customer.tenure_months === null
                ? "unknown"
                : `${data.customer.tenure_months} months`}
            </span>
            <span>{data.customer.owned_product_count} owned products</span>
            {data.customer.unknown_product_count > 0 && (
              <span>
                {data.customer.unknown_product_count} unknown product states
              </span>
            )}
          </div>
          <div className="grid gap-4 lg:grid-cols-3">
            <section className={cardClass}>
              <h2 className="font-semibold">Inactivity risk</h2>
              {data.customer.risk_score === null ? (
                <p className="text-sm text-muted-foreground">
                  Scores are available for active customers.
                </p>
              ) : (
                <>
                  <p className="text-3xl font-semibold text-brand-blue">
                    {percent(data.customer.risk_score)}
                  </p>
                  <p className="text-sm text-muted-foreground">
                    Target {data.customer.risk_target_month} · Risk rank #
                    {data.customer.risk_rank}
                  </p>
                  {data.customer.priority && (
                    <span className="inline-block rounded-full bg-brand-gold-soft px-3 py-1 text-xs font-semibold text-brand-gold-foreground">
                      Top 10% priority
                    </span>
                  )}
                </>
              )}
            </section>
            <section className={cardClass}>
              <h2 className="font-semibold">Top product recommendations</h2>
              <p className="text-sm text-muted-foreground">
                Target {data.customer.recommendation_target_month}
              </p>
              {data.recommendations.length ? (
                <ol className="space-y-2">
                  {data.recommendations.map((product) => (
                    <li
                      key={product.product_id}
                      className="flex justify-between gap-2 border-b border-border pb-2 text-sm"
                    >
                      <span>
                        {product.rank}. {product.product_name}
                      </span>
                      <span
                        className="tabular-nums text-muted-foreground"
                        title="Ranking score"
                      >
                        {product.ranking_score.toFixed(4)}
                      </span>
                    </li>
                  ))}
                </ol>
              ) : (
                <p className="text-sm text-muted-foreground">
                  No eligible products in this snapshot.
                </p>
              )}
            </section>
            <section className={cardClass}>
              <h2 className="font-semibold">Customer segment</h2>
              <p className="text-xl font-semibold">
                Cluster {data.customer.cluster_id}
              </p>
              <p className="text-sm text-muted-foreground">
                Distance to centroid{" "}
                {data.customer.distance_to_centroid.toFixed(3)}
              </p>
              {data.customer.outside_train_distance && (
                <p className="text-sm text-muted-foreground">
                  Outside the training distance threshold.
                </p>
              )}
              <Link
                className="inline-flex items-center gap-1 text-sm font-semibold text-brand-blue"
                to="/segments"
                search={{ cluster: String(data.customer.cluster_id) }}
              >
                View segment{" "}
                <ArrowUpRight aria-hidden="true" className="size-4" />
              </Link>
            </section>
          </div>
          <section className={cardClass}>
            <h2 className="font-semibold">Observed history</h2>
            {data.history.length ? (
              <div className="overflow-x-auto">
                <table className="w-full min-w-[450px] text-left text-sm">
                  <thead>
                    <tr>
                      {[
                        "Month",
                        "Activity",
                        "Added",
                        "Dropped",
                        "Observed product pairs",
                      ].map((heading) => (
                        <th key={heading} className="p-2">
                          {heading}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {data.history.map((row) => (
                      <tr key={row.as_of_month}>
                        <td className="p-2">{row.as_of_month}</td>
                        <td className="p-2 capitalize">{row.activity}</td>
                        <td className="p-2">
                          {row.product_pairs_observed_1m
                            ? row.products_added_1m
                            : "—"}
                        </td>
                        <td className="p-2">
                          {row.product_pairs_observed_1m
                            ? row.products_dropped_1m
                            : "—"}
                        </td>
                        <td className="p-2">{row.product_pairs_observed_1m}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">
                No history in the selected window.
              </p>
            )}
          </section>
        </>
      )}
    </div>
  );
}
