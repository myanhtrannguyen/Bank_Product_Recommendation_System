# Santander Product Recommendation Data Dictionary

Each row represents a monthly snapshot for a customer. The customer identifier is `ncodpers`, and the snapshot date is `fecha_dato`.

`train_ver2.csv` contains all 48 fields below. `test_ver2.csv` contains the 24 customer and snapshot fields.

## Customer and snapshot fields

| Column | Description |
| --- | --- |
| `fecha_dato` | Monthly snapshot date and partition field. |
| `ncodpers` | Customer identifier. |
| `ind_empleado` | Employment status with the bank. `A` = active employee, `B` = former employee, `F` = affiliate employee, `N` = non-employee, and `P` = passive employee. |
| `pais_residencia` | Customer's country of residence. |
| `sexo` | Customer's sex. |
| `age` | Customer's age in years. |
| `fecha_alta` | Date the customer first became the primary holder of a contract with the bank. |
| `ind_nuevo` | New customer indicator. `1` means the customer registered within the previous six months. |
| `antiguedad` | Customer tenure in months. |
| `indrel` | Primary customer status. `1` = primary customer at month-end, and `99` = primary customer during the month whose primary status ended before month-end. |
| `ult_fec_cli_1t` | Last date the customer held primary status, recorded when the customer no longer has primary status at month-end. |
| `indrel_1mes` | Customer type at the start of the month. `1` = primary customer, `2` = co-owner, `P` = potential customer, `3` = former primary customer, and `4` = former co-owner. |
| `tiprel_1mes` | Relationship status at the start of the month. `A` = active, `I` = inactive, `P` = former customer, and `R` = potential customer. |
| `indresi` | Whether the customer's country of residence matches the bank's country. `S` = yes, and `N` = no. |
| `indext` | Whether the customer's country of birth differs from the bank's country. `S` = yes, and `N` = no. |
| `conyuemp` | Whether the customer is the spouse of a bank employee. The supplied definition uses `1` for yes. The test CSV contains `S` and `N`. |
| `canal_entrada` | Code for the channel through which the customer joined the bank. |
| `indfall` | Deceased customer indicator. `S` = yes, and `N` = no. |
| `tipodom` | Address type. `1` identifies the primary address. |
| `cod_prov` | Province code for the customer's address. |
| `nomprov` | Province name for the customer's address. |
| `ind_actividad_cliente` | Customer activity indicator. `1` = active, and `0` = inactive. |
| `renta` | Gross household income. |
| `segmento` | Customer segment. `01 - TOP` = VIP customers, `02 - PARTICULARES` = individuals, and `03 - UNIVERSITARIO` = university graduates. |

## Product indicators

These fields appear in `train_ver2.csv`. A value of `1` indicates that the customer held the product or service at the snapshot date. A value of `0` indicates that the customer did not hold it.

| Column | Product or service |
| --- | --- |
| `ind_ahor_fin_ult1` | Savings account |
| `ind_aval_fin_ult1` | Guarantees |
| `ind_cco_fin_ult1` | Current account |
| `ind_cder_fin_ult1` | Derivada account |
| `ind_cno_fin_ult1` | Payroll account |
| `ind_ctju_fin_ult1` | Junior account |
| `ind_ctma_fin_ult1` | Más Particular account |
| `ind_ctop_fin_ult1` | Particular account |
| `ind_ctpp_fin_ult1` | Particular Plus account |
| `ind_deco_fin_ult1` | Short-term deposits |
| `ind_deme_fin_ult1` | Medium-term deposits |
| `ind_dela_fin_ult1` | Long-term deposits |
| `ind_ecue_fin_ult1` | E-account |
| `ind_fond_fin_ult1` | Funds |
| `ind_hip_fin_ult1` | Mortgage |
| `ind_plan_fin_ult1` | Pension plans |
| `ind_pres_fin_ult1` | Loans |
| `ind_reca_fin_ult1` | Taxes |
| `ind_tjcr_fin_ult1` | Credit card |
| `ind_valo_fin_ult1` | Securities |
| `ind_viv_fin_ult1` | Home account |
| `ind_nomina_ult1` | Payroll |
| `ind_nom_pens_ult1` | Pension payments |
| `ind_recibo_ult1` | Direct debit |
