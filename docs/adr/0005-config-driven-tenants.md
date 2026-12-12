# 5. Clients are configuration, not code

Status: accepted

## Context
A second client (Lowcountry Dental Group) must be onboarded without forking the application. Their
approval thresholds differ and their ERP is a folder of CSV exports, not an API.

## Decision
A client is a `config/tenants/<name>.yaml` file (thresholds, tolerances, enabled checks, ERP
adapter and column mapping), plus its data. Every table has a `tenant_id`, every query filters by
it, and the ERP sits behind an `ERPAdapter` interface with two implementations (HTTP and CSV).
`app/` never names a client; a test enforces that.

## Consequences
- Onboarding the second client touched no workflow, check or UI code; it needed one YAML file,
  one adapter and seed data.
- One client can never see another's invoices through the API.
- The tenant is currently chosen by a request header; a real deployment would take it from the
  login. The runbook for onboarding a third client is still to be written (docs/).
