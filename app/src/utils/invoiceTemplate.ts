import * as XLSX from "xlsx";

export function createInvoiceTemplate(): XLSX.WorkBook {
  const sheet = XLSX.utils.json_to_sheet([
    { Invoice: "EXAMPLE-001", "Customer ID": "EXAMPLE-C01", InvoiceDate: "2026-01-02", Quantity: 2, Price: 12.5, StockCode: "SKU-001", Country: "United Kingdom" },
    { Invoice: "EXAMPLE-002", "Customer ID": "EXAMPLE-C01", InvoiceDate: "2026-02-05", Quantity: 1, Price: 8, StockCode: "SKU-002", Country: "United Kingdom" },
  ]);
  const workbook = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(workbook, sheet, "Invoice examples - replace");
  return workbook;
}

export function downloadInvoiceTemplate(): void {
  XLSX.writeFile(createInvoiceTemplate(), "cirp_invoice_template.xlsx", { bookType: "xlsx" });
}
