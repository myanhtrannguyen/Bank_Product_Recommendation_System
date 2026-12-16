const apiUrl = (
  import.meta.env["VITE_DEMO_API_URL"] || "http://127.0.0.1:8000/api/v1"
).replace(/\/$/, "");

export type Activity = "active" | "inactive" | "unknown";
export type Filters = {
  search?: string | undefined;
  activity?: Activity | undefined;
  priority?: boolean | undefined;
  cluster_id?: number | undefined;
  sort?: "risk" | "customer_id" | undefined;
};

export type Customer = {
  customer_id: string;
  as_of_month: string;
  activity: Activity;
  risk_score: number | null;
  risk_rank: number | null;
  priority: boolean;
  risk_target_month: string | null;
  age: number | null;
  tenure_months: number | null;
  owned_product_count: number;
  unknown_product_count: number;
  cluster_id: number;
  distance_to_centroid: number;
  assignment_confidence: number;
  outside_train_distance: boolean;
  recommendation_count: number;
  recommendation_target_month: string;
  top_product_name: string | null;
};

type CustomerPage = {
  items: Customer[];
  total: number;
  page: number;
  page_size: number;
};

type CustomerDetail = {
  customer: Customer;
  recommendations: {
    rank: number;
    product_id: string;
    product_name: string;
    ranking_score: number;
  }[];
  history: {
    as_of_month: string;
    activity: Activity;
    products_added_1m: number;
    products_dropped_1m: number;
    product_pairs_observed_1m: number;
  }[];
};

type ImportPreview = {
  row_count: number;
  matched_customer_ids: string[];
  not_found_customer_ids: string[];
  invalid_lines: number[];
  duplicates: { line: number; customer_id: string }[];
};

type SegmentList = {
  items: {
    cluster_id: number;
    customers: number;
    active_customers: number;
    priority_customers: number;
  }[];
};

type SegmentDetail = {
  fit_month: string;
  profile: {
    feature: string;
    feature_label: string | null;
    observed: number;
    mean: number | null;
    all_customer_mean: number | null;
    missing_rate: number;
  }[];
  transitions: {
    as_of_month: string;
    next_month: string;
    cluster_from: number;
    cluster_to: number;
    matched_customers: number;
    transition_rate: number;
  }[];
};

type DemoManifest = {
  as_of_month: string;
  risk_target_month: string;
  recommendation_target_month: string;
  models: { churn: string; recommendation: string; segmentation: string };
  recommendation: {
    alpha: number;
    nn_best_epoch: number;
    validation_map_at_7: number;
  };
};

export type ExportKind = "customers" | "recommendations" | "both";
type ExportRequest = {
  scope: "selection" | "filtered";
  kind: ExportKind;
  filters?: Filters;
  customer_ids?: string[] | undefined;
};

async function request(path: string, options?: RequestInit) {
  const response = await fetch(apiUrl + path, options);
  if (!response.ok) {
    const body: { detail?: unknown } = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : "The demo API could not complete this request.",
    );
  }
  return response;
}

async function json<T>(path: string, options?: RequestInit): Promise<T> {
  return (await request(path, options)).json();
}

function post(body: object): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export const demoApi = {
  list: (
    filters: Filters,
    page: number,
    ids?: string[],
    signal?: AbortSignal,
  ) => {
    const query = { ...filters, page, page_size: 25 };
    if (ids !== undefined) {
      return json<CustomerPage>("/customers/query", {
        ...post({ ...query, customer_ids: ids }),
        signal: signal ?? null,
      });
    }
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined) params.set(key, String(value));
    }
    return json<CustomerPage>(`/customers?${params}`, {
      signal: signal ?? null,
    });
  },
  detail: (id: string, signal?: AbortSignal) =>
    json<CustomerDetail>(`/customers/${encodeURIComponent(id)}`, {
      signal: signal ?? null,
    }),
  segments: (signal?: AbortSignal) =>
    json<SegmentList>("/segments", { signal: signal ?? null }),
  segment: (id: number, signal?: AbortSignal) =>
    json<SegmentDetail>(`/segments/${id}`, { signal: signal ?? null }),
  manifest: (signal?: AbortSignal) =>
    json<DemoManifest>("/manifest", { signal: signal ?? null }),
  importTemplate: apiUrl + "/import/template",
  preview: (file: File) => {
    const form = new FormData();
    form.set("file", file);
    return json<ImportPreview>("/import/preview", {
      method: "POST",
      body: form,
    });
  },
  export: async (payload: ExportRequest) => {
    const response = await request("/export", post(payload));
    const name = response.headers
      .get("Content-Disposition")
      ?.match(/filename="([^"]+)"/)?.[1];
    return { file: await response.blob(), name: name || "santander-demo" };
  },
};

export type { CustomerDetail };
