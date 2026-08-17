# CloudDesk Help Center — Troubleshooting & Support Guide

**Article ID:** ART-001  
**Product Area:** Customer Support  
**Last Updated:** 2025-11-01

---

## Overview

This guide covers common issues encountered by customers using the CloudDesk platform, including error code resolutions, ticket priority guidelines, and our refund policy.

---

## Error Code Reference

The table below lists every error code the platform may surface, its root cause, and the recommended resolution step.

| Error Code | HTTP Status | Description | Common Cause | Resolution |
|-----------|-------------|-------------|--------------|------------|
| ERR-100 | 401 | Authentication Failed | Invalid credentials or expired token | Reset password via Settings → Security, or call `POST /auth/refresh` |
| ERR-200 | 402 | Payment Declined | Insufficient funds, card blocked, or billing address mismatch | Update payment method in Billing Portal; verify billing address |
| ERR-301 | 503 | Service Unavailable | Scheduled maintenance or unexpected downtime | Check status.clouddesk.io; retry after 15 minutes |
| ERR-404 | 404 | Resource Not Found | Incorrect URL path or resource was deleted | Verify the URL; restore deleted resources from the Recycle Bin |
| ERR-500 | 500 | Internal Server Error | Unhandled backend exception | Note your Ticket ID and contact support@clouddesk.io |
| ERR-503 | 504 | Gateway Timeout | Request payload too large or upstream latency spike | Reduce payload size below 5 MB; implement pagination; retry with exponential backoff |
| ERR-601 | 429 | Rate Limit Exceeded | More than 1 000 API calls per minute | Implement exponential backoff starting at 1 s; check `Retry-After` header |
| ERR-700 | 422 | File Upload Failed | File exceeds 50 MB limit or unsupported MIME type | Compress file; convert to PDF, PNG, JPEG, CSV, or XLSX |
| ERR-800 | 409 | Sync Conflict | Simultaneous edits on the same document by two sessions | Open the conflict resolver in the document toolbar and accept one version |
| ERR-900 | 403 | License Expired | Subscription not renewed before expiry date | Log in to the Billing Portal and renew; access restored within 5 minutes |

---

## Ticket Priority Levels

All support tickets are triaged using the matrix below. Response times are measured from the moment the ticket is submitted.

| Priority | Label | Target First Response | Update Cadence | Example Issues | Escalation Path |
|----------|-------|----------------------|----------------|----------------|-----------------|
| P1 | Critical | 1 hour (24 × 7) | Every 30 min | Full platform outage, data loss, security breach | Paged directly to on-call engineer |
| P2 | High | 4 business hours | Every 2 hours | Core feature broken for all users, billing failure | Senior support agent + engineering lead |
| P3 | Medium | 1 business day | Daily | Feature degraded for a subset of users, slow performance | Standard support queue |
| P4 | Low | 3 business days | On resolution | Minor UI glitch, cosmetic bug, documentation error | Self-service knowledge base |

---

## Refund Policy

CloudDesk operates a **30-day money-back guarantee** for all new subscriptions. To request a refund:

1. Navigate to **Account → Billing → Subscription**.
2. Click **Request Refund** and select the reason from the dropdown.
3. Refunds are processed within **5–7 business days** to the original payment method.

Refunds are **not** available after 30 days from the initial purchase date, for usage-based add-ons consumed in full, or for annual plans renewed more than 7 days prior to the refund request.

---

## Contacting Support

- **Live chat:** Available in-app for P1 and P2 tickets (Business Hours: 08:00–20:00 UTC)
- **Email:** support@clouddesk.io (all priorities)
- **Phone:** +1-800-555-0199 (P1 only)
