# Fields and rule checks

Rules are evidence. Passing them does not prove a value is right, and most failures lower the score instead of deciding alone. The failures that always hold a field are listed in the [decision policy](decision-policy.md).

## GST invoice: 11 fields

| Field | Key | Type |
|---|---|---|
| Seller name | `seller_name` | text |
| Seller GSTIN | `seller_gstin` | GSTIN |
| Buyer name | `buyer_name` | text |
| Buyer GSTIN | `buyer_gstin` | GSTIN |
| Invoice number | `invoice_number` | ID |
| Invoice date | `invoice_date` | date |
| Taxable value | `taxable_value` | amount |
| CGST, SGST, IGST | `cgst`, `sgst`, `igst` | amount |
| Grand total | `total` | amount |

| Check | Passes when |
|---|---|
| GSTIN | 15 characters, a known state code and a correct check character |
| Date | A real date from 1 July 2017, when GST began, to the end of 2027 |
| Sum | Taxable value plus tax is within ₹1 of the total |
| Equal halves | CGST equals SGST |
| Rate | Tax divided by taxable value matches 0, 0.25, 3, 5, 12, 18 or 28% |
| States | CGST and SGST within one state, IGST between states |

### How the GSTIN check works

The last character of a GSTIN is calculated from the first 14 (Luhn, base 36). One dropped or misread character almost always breaks it. The code uses this to **test** values that Patram read. It never uses it to **create** a missing character: a computed GSTIN would look valid and could still be the wrong business.

## Shop receipt: 7 amounts

`subtotal`, `discount`, `service`, `tax`, `total`, `cash` and `change`. Many receipts leave several of these out, and then the right answer is "not on the page".

| Check | Passes when |
|---|---|
| Change | Cash minus total equals the change |
| Cash | Cash is at least the total |
| Sum | Subtotal, tax, service and discount can explain the total |

## How a value counts as correct

Amounts and dates are compared by value, so `1,180.00` equals `1180`. Text is compared without case and punctuation. Saying a field is absent is correct only when the label has none.
