# Security policy

## Reporting a vulnerability
Please do **not** open a public issue. Use GitHub *Security -> Report a vulnerability* (private advisory). Include steps to reproduce and the
affected version. You will get an acknowledgement within a few days.

## Built-in protections
OAuth2 password flow + short-lived JWT (revoked on password change / account disable), scrypt hashing, per-user isolation and read-share RBAC
enforced **inside** the vector query (`doc_id $in allowed_doc_ids`) and re-checked on keyword hits, retrieved text fenced in per-request random
delimiters with injection logging, sandboxed read-only SQL for LLM-written queries, upload type/size limits, Redis-backed rate limits and token quotas,
DB-backed login lock-out, security headers, non-root container, secrets scanning (gitleaks), dependency audit (pip-audit, Dependabot).

## Privacy / compliance
`DELETE /documents/{id}` and `DELETE /admin/users/{id}` purge vectors, keyword index, SQL tables, cached answers, shares, uploads and redact audit
entries (queries/answers/filenames). Application logs contain ids, sizes and timings but **not** question or answer text. Backups, snapshots,
Redis persistence and third-party processors (e.g. Gemini) are outside the application's control - include them in your retention policy.

## Deployer responsibilities
Fixed strong `JWT_SECRET`, TLS in front of the API, `ALLOW_REGISTRATION=false` once accounts exist, encrypted + backed-up volumes (the app does not
encrypt at rest), proxy-level SSO if required, regular dependency updates.
