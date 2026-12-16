import { useMutation, useQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";
import { Coins, Download, Upload } from "lucide-react";
import { useState } from "react";

import { CustomerProfile } from "@/components/customer-profile";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { customerListSearchSchema } from "@/lib/dashboard-search";
import { demoApi, type ExportKind, type Filters } from "@/lib/santander-api";

export const Route = createFileRoute("/")({
  validateSearch: customerListSearchSchema,
  head: () => ({
    meta: [{ title: "Customer list — Are You Still Banking With Us?" }],
  }),
  component: CustomerList,
});

type CustomerSearch = ReturnType<typeof Route.useSearch>;
const fieldClass = "h-9 rounded-md border border-input bg-card px-3 text-sm";

function CustomerList() {
  const search = Route.useSearch();
  const navigate = Route.useNavigate();
  const [imported, setImported] = useState<string[]>();
  const [checked, setChecked] = useState<string[]>([]);
  const [exportKind, setExportKind] = useState<ExportKind>("both");
  const page = Math.max(1, Math.min(1_000_000, search.page ?? 1));
  const filters: Filters = {
    search: /^[0-9]{1,18}$/.test(search.q ?? "") ? search.q : undefined,
    activity:
      search.activity === "active" ||
      search.activity === "inactive" ||
      search.activity === "unknown"
        ? search.activity
        : undefined,
    priority: search.priority === "yes" ? true : undefined,
    cluster_id: /^\d{1,6}$/.test(search.segment ?? "")
      ? Number(search.segment)
      : undefined,
    sort: search.sort === "customer_id" ? "customer_id" : "risk",
  };

  const customers = useQuery({
    queryKey: ["customers", filters, page, imported],
    queryFn: ({ signal }) => demoApi.list(filters, page, imported, signal),
  });
  const segments = useQuery({
    queryKey: ["segments"],
    queryFn: ({ signal }) => demoApi.segments(signal),
  });
  const preview = useMutation({ mutationFn: demoApi.preview });
  const previewData = preview.data;
  const download = useMutation({
    mutationFn: demoApi.export,
    onSuccess: ({ file, name }) => {
      const url = URL.createObjectURL(file);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = name;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
  });

  function changeSearch(values: Partial<CustomerSearch>, replace = false) {
    void navigate({
      search: (previous) => ({ ...previous, ...values }),
      replace,
    });
  }

  function applyImport(ids: string[] | undefined) {
    setImported(ids);
    setChecked([]);
    changeSearch({
      page: 1,
      q: undefined,
      activity: undefined,
      segment: undefined,
      priority: undefined,
    });
  }

  if (search.selected && /^[0-9]{1,18}$/.test(search.selected)) {
    return (
      <CustomerProfile
        id={search.selected}
        onBack={() => changeSearch({ selected: undefined })}
      />
    );
  }

  return (
    <div className="space-y-6">
      <header className="relative overflow-hidden rounded-2xl bg-brand-navy p-6 text-brand-navy-foreground sm:p-8">
        <Coins
          aria-hidden="true"
          className="coin-float pointer-events-none absolute right-8 top-5 size-16 text-brand-gold/55"
        />
        <h1 className="relative text-3xl font-semibold tracking-tight">
          Customer list
        </h1>
        <p className="relative mt-2 text-sm text-brand-navy-foreground/75">
          Review inactivity risk, product recommendations and customer segments.
        </p>
      </header>

      <section
        aria-label="Customer filters"
        className="flex flex-wrap items-end gap-3 rounded-2xl border border-border bg-card p-4"
      >
        <label className="grid gap-1 text-xs font-semibold">
          Customer ID
          <Input
            inputMode="numeric"
            maxLength={18}
            placeholder="Search by ID"
            value={search.q ?? ""}
            onChange={(event) =>
              changeSearch(
                { q: event.currentTarget.value.replace(/\D/g, ""), page: 1 },
                true,
              )
            }
          />
        </label>
        <label className="grid gap-1 text-xs font-semibold">
          Activity
          <select
            className={fieldClass}
            value={filters.activity ?? ""}
            onChange={(event) =>
              changeSearch({ activity: event.currentTarget.value, page: 1 })
            }
          >
            <option value="">All activity</option>
            <option value="active">Active</option>
            <option value="inactive">Inactive</option>
            <option value="unknown">Unknown</option>
          </select>
        </label>
        <label className="grid gap-1 text-xs font-semibold">
          Segment
          <select
            className={fieldClass}
            value={filters.cluster_id ?? ""}
            onChange={(event) =>
              changeSearch({ segment: event.currentTarget.value, page: 1 })
            }
          >
            <option value="">All segments</option>
            {segments.data?.items.map((item) => (
              <option key={item.cluster_id} value={item.cluster_id}>
                Cluster {item.cluster_id}
              </option>
            ))}
          </select>
        </label>
        <label className="grid gap-1 text-xs font-semibold">
          Sort
          <select
            className={fieldClass}
            value={filters.sort}
            onChange={(event) =>
              changeSearch({ sort: event.currentTarget.value, page: 1 })
            }
          >
            <option value="risk">Highest risk first</option>
            <option value="customer_id">Customer ID</option>
          </select>
        </label>
        <label className="flex h-9 items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={filters.priority ?? false}
            onChange={(event) =>
              changeSearch({
                priority: event.currentTarget.checked ? "yes" : undefined,
                page: 1,
              })
            }
          />
          Priority only
        </label>
      </section>

      <section
        aria-label="Import and export"
        className="space-y-3 rounded-2xl border border-border bg-card p-4"
      >
        <div className="flex flex-wrap items-center gap-3">
          <label className="grid gap-1 text-xs font-semibold">
            <span className="flex items-center gap-2">
              <Upload aria-hidden="true" className="size-4 text-brand-blue" />{" "}
              Import customer IDs
            </span>
            <input
              type="file"
              accept=".csv,text/csv"
              disabled={preview.isPending}
              className="text-sm"
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                if (file) preview.mutate(file);
                event.currentTarget.value = "";
              }}
            />
          </label>
          <a
            className="text-sm font-medium text-brand-blue underline"
            href={demoApi.importTemplate}
          >
            CSV template
          </a>
          {imported && (
            <Button
              size="sm"
              variant="outline"
              onClick={() => applyImport(undefined)}
            >
              Clear imported list ({imported.length})
            </Button>
          )}
        </div>
        {preview.isPending && <p role="status">Reading CSV…</p>}
        {preview.error && (
          <p role="alert" className="text-sm text-destructive">
            {preview.error.message}
          </p>
        )}
        {previewData && (
          <div className="flex flex-wrap items-center gap-3 rounded-lg bg-brand-blue-soft px-3 py-2 text-sm">
            <p>
              {previewData.matched_customer_ids.length} matched ·{" "}
              {previewData.not_found_customer_ids.length} unknown ·{" "}
              {previewData.duplicates.length} duplicates ·{" "}
              {previewData.invalid_lines.length} invalid
            </p>
            <Button
              size="sm"
              onClick={() => {
                applyImport(previewData.matched_customer_ids);
                preview.reset();
              }}
            >
              Use matching IDs
            </Button>
            <Button size="sm" variant="ghost" onClick={() => preview.reset()}>
              Dismiss
            </Button>
          </div>
        )}
        <div className="flex flex-wrap items-end gap-3 border-t border-border pt-3">
          <label className="grid gap-1 text-xs font-semibold">
            Export format
            <select
              className={fieldClass}
              value={exportKind}
              onChange={(event) =>
                setExportKind(event.currentTarget.value as ExportKind)
              }
            >
              <option value="both">Both tables (ZIP)</option>
              <option value="customers">Customer summary (CSV)</option>
              <option value="recommendations">Recommendations (CSV)</option>
            </select>
          </label>
          <Button
            variant="outline"
            disabled={!checked.length || download.isPending}
            onClick={() =>
              download.mutate({
                scope: "selection",
                kind: exportKind,
                customer_ids: checked,
                filters,
              })
            }
          >
            <Download aria-hidden="true" /> Export selected ({checked.length})
          </Button>
          <Button
            variant="outline"
            disabled={!customers.data?.total || download.isPending}
            onClick={() =>
              download.mutate({
                scope: "filtered",
                kind: exportKind,
                filters,
                customer_ids: imported,
              })
            }
          >
            Export filtered
          </Button>
          {checked.length > 0 && (
            <Button variant="ghost" onClick={() => setChecked([])}>
              Clear selection
            </Button>
          )}
        </div>
        {download.error && (
          <p role="alert" className="text-sm text-destructive">
            {download.error.message}
          </p>
        )}
      </section>

      {customers.isPending && <p role="status">Loading customers…</p>}
      {customers.error && (
        <div className="flex items-center gap-3" role="alert">
          <p>{customers.error.message}</p>
          <Button variant="outline" onClick={() => void customers.refetch()}>
            Retry
          </Button>
        </div>
      )}
      {customers.data && (
        <section
          aria-label="Customer results"
          className="overflow-hidden rounded-2xl border border-border bg-card"
        >
          <div className="overflow-x-auto">
            <table className="w-full min-w-[650px] text-left text-sm">
              <thead className="bg-brand-blue-soft text-foreground">
                <tr>
                  {[
                    "Select",
                    "Customer ID",
                    "Activity",
                    "Inactivity risk",
                    "Segment",
                    "Top recommendation",
                  ].map((heading) => (
                    <th key={heading} className="px-4 py-3">
                      {heading}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {customers.data.items.map((customer) => (
                  <tr className="hover:bg-muted/40" key={customer.customer_id}>
                    <td className="px-4 py-3">
                      <input
                        type="checkbox"
                        aria-label={`Select customer ${customer.customer_id}`}
                        checked={checked.includes(customer.customer_id)}
                        onChange={(event) => {
                          const selected = event.currentTarget.checked;
                          setChecked((previous) =>
                            selected
                              ? [...previous, customer.customer_id]
                              : previous.filter(
                                  (id) => id !== customer.customer_id,
                                ),
                          );
                        }}
                      />
                    </td>
                    <td className="px-4 py-3">
                      <button
                        className="font-semibold text-brand-blue underline-offset-2 hover:underline"
                        onClick={() =>
                          changeSearch({ selected: customer.customer_id })
                        }
                      >
                        {customer.customer_id}
                      </button>
                    </td>
                    <td className="px-4 py-3 capitalize">
                      {customer.activity}
                    </td>
                    <td className="px-4 py-3 tabular-nums">
                      {customer.risk_score === null
                        ? "—"
                        : `${(customer.risk_score * 100).toFixed(2)}%`}
                      {customer.priority && (
                        <span className="ml-2 rounded-full bg-brand-gold-soft px-2 py-1 text-xs font-medium text-brand-gold-foreground">
                          Priority
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3">Cluster {customer.cluster_id}</td>
                    <td className="px-4 py-3">
                      {customer.top_product_name ?? "—"}
                    </td>
                  </tr>
                ))}
                {!customers.data.items.length && (
                  <tr>
                    <td
                      colSpan={6}
                      className="px-4 py-8 text-center text-muted-foreground"
                    >
                      No customers on this page.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-4 py-3 text-sm">
            <p>
              {customers.data.total.toLocaleString("en-US")} customers · Page{" "}
              {page}
            </p>
            <div className="flex gap-2">
              <Button
                size="sm"
                variant="outline"
                disabled={page === 1}
                onClick={() => changeSearch({ page: page - 1 })}
              >
                Previous
              </Button>
              <Button
                size="sm"
                variant="outline"
                disabled={
                  customers.data.total <= page * customers.data.page_size
                }
                onClick={() => changeSearch({ page: page + 1 })}
              >
                Next
              </Button>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
