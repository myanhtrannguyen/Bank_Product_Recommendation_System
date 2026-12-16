export type SegmentId = "C0" | "C1" | "C2";

export type DemoCustomer = {
  id: string;
  active: boolean;
  riskScore: number | null;
  segmentId: SegmentId;
  productsOwned: number;
  categoryChange: number;
  daysSinceInteraction: number;
  recommendations: string[];
};

export const demoCustomers: DemoCustomer[] = [
  { id: "C100021", active: true, riskScore: 94, segmentId: "C0", productsOwned: 3, categoryChange: 2, daysSinceInteraction: 41, recommendations: ["Everyday Rewards Card", "Goal Builder Savings", "Travel Flex Account", "Digital Wallet Plus", "Fixed Saver Deposit", "Smart Credit Line", "Premier Current Account"] },
  { id: "C100034", active: true, riskScore: 88, segmentId: "C2", productsOwned: 5, categoryChange: 1, daysSinceInteraction: 26, recommendations: ["Smart Credit Line", "Everyday Rewards Card", "Travel Flex Account", "Premier Current Account", "Digital Wallet Plus", "Fixed Saver Deposit", "Goal Builder Savings"] },
  { id: "C100048", active: true, riskScore: 74, segmentId: "C1", productsOwned: 2, categoryChange: 1, daysSinceInteraction: 19, recommendations: ["Goal Builder Savings", "Fixed Saver Deposit", "Everyday Rewards Card", "Digital Wallet Plus", "Premier Current Account", "Travel Flex Account", "Smart Credit Line"] },
  { id: "C100052", active: false, riskScore: null, segmentId: "C0", productsOwned: 1, categoryChange: -1, daysSinceInteraction: 132, recommendations: ["Goal Builder Savings", "Digital Wallet Plus", "Fixed Saver Deposit", "Everyday Rewards Card", "Travel Flex Account", "Smart Credit Line", "Premier Current Account"] },
  { id: "C100061", active: true, riskScore: 69, segmentId: "C0", productsOwned: 4, categoryChange: 0, daysSinceInteraction: 13, recommendations: ["Everyday Rewards Card", "Travel Flex Account", "Goal Builder Savings", "Digital Wallet Plus", "Fixed Saver Deposit", "Premier Current Account", "Smart Credit Line"] },
  { id: "C100077", active: true, riskScore: 55, segmentId: "C2", productsOwned: 6, categoryChange: 2, daysSinceInteraction: 9, recommendations: ["Smart Credit Line", "Travel Flex Account", "Everyday Rewards Card", "Digital Wallet Plus", "Premier Current Account", "Goal Builder Savings", "Fixed Saver Deposit"] },
  { id: "C100084", active: true, riskScore: 92, segmentId: "C0", productsOwned: 2, categoryChange: -1, daysSinceInteraction: 37, recommendations: ["Goal Builder Savings", "Everyday Rewards Card", "Fixed Saver Deposit", "Digital Wallet Plus", "Travel Flex Account", "Smart Credit Line", "Premier Current Account"] },
  { id: "C100096", active: true, riskScore: 41, segmentId: "C1", productsOwned: 3, categoryChange: 0, daysSinceInteraction: 8, recommendations: ["Fixed Saver Deposit", "Goal Builder Savings", "Everyday Rewards Card", "Digital Wallet Plus", "Travel Flex Account", "Premier Current Account", "Smart Credit Line"] },
  { id: "C100102", active: false, riskScore: null, segmentId: "C2", productsOwned: 2, categoryChange: -2, daysSinceInteraction: 187, recommendations: ["Smart Credit Line", "Everyday Rewards Card", "Digital Wallet Plus", "Travel Flex Account", "Goal Builder Savings", "Fixed Saver Deposit", "Premier Current Account"] },
  { id: "C100118", active: true, riskScore: 64, segmentId: "C1", productsOwned: 4, categoryChange: 1, daysSinceInteraction: 16, recommendations: ["Goal Builder Savings", "Everyday Rewards Card", "Fixed Saver Deposit", "Premier Current Account", "Digital Wallet Plus", "Travel Flex Account", "Smart Credit Line"] },
  { id: "C100129", active: true, riskScore: 81, segmentId: "C2", productsOwned: 5, categoryChange: 0, daysSinceInteraction: 23, recommendations: ["Smart Credit Line", "Everyday Rewards Card", "Premier Current Account", "Travel Flex Account", "Digital Wallet Plus", "Fixed Saver Deposit", "Goal Builder Savings"] },
  { id: "C100140", active: true, riskScore: 31, segmentId: "C1", productsOwned: 1, categoryChange: 0, daysSinceInteraction: 6, recommendations: ["Goal Builder Savings", "Digital Wallet Plus", "Everyday Rewards Card", "Fixed Saver Deposit", "Travel Flex Account", "Premier Current Account", "Smart Credit Line"] },
  { id: "C100153", active: true, riskScore: 58, segmentId: "C0", productsOwned: 4, categoryChange: -1, daysSinceInteraction: 12, recommendations: ["Everyday Rewards Card", "Goal Builder Savings", "Digital Wallet Plus", "Travel Flex Account", "Fixed Saver Deposit", "Smart Credit Line", "Premier Current Account"] },
  { id: "C100166", active: false, riskScore: null, segmentId: "C1", productsOwned: 1, categoryChange: -1, daysSinceInteraction: 98, recommendations: ["Fixed Saver Deposit", "Goal Builder Savings", "Digital Wallet Plus", "Everyday Rewards Card", "Travel Flex Account", "Premier Current Account", "Smart Credit Line"] },
  { id: "C100172", active: true, riskScore: 86, segmentId: "C2", productsOwned: 6, categoryChange: 2, daysSinceInteraction: 31, recommendations: ["Smart Credit Line", "Travel Flex Account", "Everyday Rewards Card", "Premier Current Account", "Digital Wallet Plus", "Goal Builder Savings", "Fixed Saver Deposit"] },
  { id: "C100189", active: true, riskScore: 48, segmentId: "C1", productsOwned: 2, categoryChange: 0, daysSinceInteraction: 11, recommendations: ["Goal Builder Savings", "Fixed Saver Deposit", "Digital Wallet Plus", "Everyday Rewards Card", "Travel Flex Account", "Premier Current Account", "Smart Credit Line"] },
  { id: "C100194", active: true, riskScore: 72, segmentId: "C0", productsOwned: 3, categoryChange: 1, daysSinceInteraction: 21, recommendations: ["Everyday Rewards Card", "Travel Flex Account", "Goal Builder Savings", "Digital Wallet Plus", "Fixed Saver Deposit", "Smart Credit Line", "Premier Current Account"] },
  { id: "C100203", active: false, riskScore: null, segmentId: "C2", productsOwned: 3, categoryChange: -1, daysSinceInteraction: 151, recommendations: ["Smart Credit Line", "Everyday Rewards Card", "Travel Flex Account", "Digital Wallet Plus", "Goal Builder Savings", "Fixed Saver Deposit", "Premier Current Account"] },
  { id: "C100218", active: true, riskScore: 67, segmentId: "C1", productsOwned: 3, categoryChange: 1, daysSinceInteraction: 15, recommendations: ["Goal Builder Savings", "Everyday Rewards Card", "Fixed Saver Deposit", "Digital Wallet Plus", "Travel Flex Account", "Premier Current Account", "Smart Credit Line"] },
  { id: "C100225", active: true, riskScore: 38, segmentId: "C0", productsOwned: 2, categoryChange: 0, daysSinceInteraction: 7, recommendations: ["Everyday Rewards Card", "Goal Builder Savings", "Digital Wallet Plus", "Fixed Saver Deposit", "Travel Flex Account", "Smart Credit Line", "Premier Current Account"] },
];

export const segmentProfiles: Record<SegmentId, { name: string; shortName: string; description: string; traits: string[]; color: string }> = {
  C0: { name: "Behavior-led", shortName: "Behavior", description: "Steady day-to-day usage, with room to deepen product engagement.", traits: ["3.1 products owned on average", "Frequent everyday activity", "Strong fit for rewards and savings"], color: "blue" },
  C1: { name: "Savings builders", shortName: "Savings", description: "Customers with a savings-first profile and lower product breadth.", traits: ["2.5 products owned on average", "Consistent account activity", "Strong fit for goal-based saving"], color: "gold" },
  C2: { name: "Credit explorers", shortName: "Credit", description: "Customers exploring a broader mix of credit and travel products.", traits: ["4.7 products owned on average", "Higher category movement", "Strong fit for flexible credit"], color: "navy" },
};

export function getHighPriorityIds(customers: DemoCustomer[]): string[] {
  const activeScored = customers
    .filter((customer) => customer.active && customer.riskScore !== null)
    .slice()
    .sort((a, b) => (b.riskScore ?? 0) - (a.riskScore ?? 0) || a.id.localeCompare(b.id));
  const topCount = Math.ceil(activeScored.length * 0.1);
  return activeScored.slice(0, topCount).map((customer) => customer.id);
}

export function getRiskRank(customerId: string, customers: DemoCustomer[] = demoCustomers): number | null {
  const ranked = customers
    .filter((customer) => customer.active && customer.riskScore !== null)
    .slice()
    .sort((a, b) => (b.riskScore ?? 0) - (a.riskScore ?? 0) || a.id.localeCompare(b.id));
  const rank = ranked.findIndex((customer) => customer.id === customerId);
  return rank < 0 ? null : rank + 1;
}

function parseCsvRow(line: string): string[] {
  const cells: string[] = [];
  let cell = "";
  let quoted = false;
  for (let index = 0; index < line.length; index += 1) {
    const character = line[index] ?? "";
    if (character === '"' && quoted && line[index + 1] === '"') {
      cell += '"';
      index += 1;
    } else if (character === '"') {
      quoted = !quoted;
    } else if (character === "," && !quoted) {
      cells.push(cell.trim());
      cell = "";
    } else {
      cell += character;
    }
  }
  cells.push(cell.trim());
  return cells;
}

export type ImportPreview = {
  validIds: string[];
  duplicateIds: string[];
  unknownIds: string[];
  error: string | null;
};

export function inspectCustomerCsv(text: string, customers: DemoCustomer[] = demoCustomers): ImportPreview {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((line) => line.trim().length > 0);
  if (lines.length === 0) return { validIds: [], duplicateIds: [], unknownIds: [], error: "The file is empty." };

  const headers = parseCsvRow(lines[0] ?? "").map((header) => header.toLowerCase());
  const idColumn = headers.indexOf("customer_id");
  if (idColumn < 0) return { validIds: [], duplicateIds: [], unknownIds: [], error: "A customer_id column is required." };

  const knownIds = new Set(customers.map((customer) => customer.id));
  const seenIds = new Set<string>();
  const validIds: string[] = [];
  const duplicateIds = new Set<string>();
  const unknownIds = new Set<string>();

  for (const line of lines.slice(1)) {
    const cells = parseCsvRow(line);
    const customerId = (cells[idColumn] ?? "").trim();
    if (!customerId) continue;
    if (seenIds.has(customerId)) {
      duplicateIds.add(customerId);
      continue;
    }
    seenIds.add(customerId);
    if (!knownIds.has(customerId)) unknownIds.add(customerId);
    else validIds.push(customerId);
  }

  return { validIds, duplicateIds: [...duplicateIds], unknownIds: [...unknownIds], error: null };
}

function csvCell(value: string | number | boolean | null): string {
  const cell = value === null ? "" : String(value);
  return /[",\r\n]/.test(cell) ? `"${cell.replaceAll('"', '""')}"` : cell;
}

function csvDocument(headers: string[], rows: (string | number | boolean | null)[][]): string {
  return [headers, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n");
}

export function buildCustomerSummaryCsv(customers: DemoCustomer[]): string {
  return csvDocument(
    ["customer_id", "as_of_month", "active", "risk_score", "risk_rank", "target_month", "segment_id", "risk_model"],
    customers.map((customer) => [customer.id, "02/2016", customer.active, customer.riskScore, getRiskRank(customer.id), "05/2016", customer.segmentId, "LightGBM-demo"]),
  );
}

export function buildRecommendationsCsv(customers: DemoCustomer[]): string {
  return csvDocument(
    ["customer_id", "as_of_month", "target_month", "rank", "product_name", "model"],
    customers.flatMap((customer) => customer.recommendations.map((name, index) => [customer.id, "02/2016", "03/2016", index + 1, name, "R4-demo"])),
  );
}