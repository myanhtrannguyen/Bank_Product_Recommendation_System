import { describe, expect, it } from "vitest";

import { getHighPriorityIds, inspectCustomerCsv, type DemoCustomer } from "@/lib/demo-data";

const sampleCustomers: DemoCustomer[] = [
  { id: "001", active: true, riskScore: 91, segmentId: "C0", productsOwned: 2, categoryChange: 0, daysSinceInteraction: 5, recommendations: [] },
  { id: "002", active: true, riskScore: 76, segmentId: "C1", productsOwned: 1, categoryChange: 0, daysSinceInteraction: 6, recommendations: [] },
  { id: "003", active: true, riskScore: 45, segmentId: "C2", productsOwned: 4, categoryChange: 0, daysSinceInteraction: 7, recommendations: [] },
  { id: "004", active: true, riskScore: 10, segmentId: "C0", productsOwned: 3, categoryChange: 0, daysSinceInteraction: 8, recommendations: [] },
  { id: "005", active: false, riskScore: null, segmentId: "C0", productsOwned: 0, categoryChange: 0, daysSinceInteraction: 120, recommendations: [] },
];

describe("demo customer rules", () => {
  it("sets high priority from the top decile of all active scored customers", () => {
    expect(getHighPriorityIds(sampleCustomers)).toEqual(["001"]);
    expect(getHighPriorityIds(sampleCustomers.filter((customer) => customer.id !== "001"))).toEqual(["002"]);
  });

  it("keeps customer IDs as strings and previews duplicate and unknown rows", () => {
    const preview = inspectCustomerCsv("customer_id\n001\n001\n999\n", sampleCustomers);
    expect(preview).toEqual({ validIds: ["001"], duplicateIds: ["001"], unknownIds: ["999"], error: null });
  });

  it("rejects a CSV that does not contain customer_id", () => {
    expect(inspectCustomerCsv("account\n001\n", sampleCustomers).error).toBe("A customer_id column is required.");
  });
});