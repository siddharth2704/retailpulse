# KPI glossary

Synthetic business definitions used by the RetailPulse agents. SQL answers must follow these formulas.

## Fuel-to-store conversion
Share of fuel customers who also buy something in the shop.
Formula: SUM(fuel_and_store_transactions) / SUM(fuel_transactions) from store_traffic, only for stores with has_fuel = TRUE.
Network target: 25%. Below 18% is flagged for a forecourt-to-shop campaign (signage, pump-side offers, combo deals).

## Basket size
Average shop units per shop transaction.
Formula: SUM(daily_sales.units) / SUM(store_traffic.store_transactions) over the same stores and dates. Sum each table separately (e.g. per store) before dividing; joining daily_sales to store_traffic row by row counts transactions once per SKU.

## Average transaction value
Average shop revenue per shop transaction (ATV), in INR.
Formula: SUM(daily_sales.revenue) / SUM(store_traffic.store_transactions) over the same stores and dates. Sum each table separately (e.g. per store) before dividing; joining daily_sales to store_traffic row by row counts transactions once per SKU.

## Gross margin
Formula: (SUM(revenue) - SUM(cost)) / SUM(revenue) from daily_sales. Reported as a percentage.
Gross profit is SUM(revenue) - SUM(cost) in INR.

## Promo lift
How much a promotion raised demand for the promoted SKU.
Formula: average daily units per store during the promo window divided by average daily units per store for the same SKU and stores in the 28 days before the promo started, minus 1.
A lift below 15% at a discount of 20% or more is considered unprofitable (see promo_playbook).

## Like-for-like growth
Revenue growth comparing the same stores across two periods. Only stores whose opened_date is before the start of the earlier period are included, so new stores do not inflate growth. This exclusion applies to like-for-like growth only, not to ordinary totals or rankings.

## Fuel volume
Litres sold from fuel_sales. Fuel revenue is reported separately from shop revenue and is never added into shop gross margin.

## Shop revenue share
Shop revenue / (shop revenue + fuel revenue) for fuel stores. A higher share means the site depends less on fuel.
