# DataStream SDK — Reference Guide v2.4

**Article ID:** ART-005  
**Product Area:** Developer Documentation  
**Last Updated:** 2025-12-01

---

## Overview

The DataStream SDK provides a TypeScript/JavaScript client library for connecting to the DataStream real-time data platform. This reference covers all public SDK methods, error codes, authentication, and best practices.

---

## SDK Method Reference

All methods are available on the `sdk` namespace after importing with `import sdk from '@datastream/client'`.

| Method | Signature | Returns | Description |
|--------|-----------|---------|-------------|
| `sdk.connect()` | `connect(config: ConnectConfig): Promise<Connection>` | `Promise<Connection>` | Establishes a WebSocket connection to the DataStream gateway |
| `sdk.disconnect()` | `disconnect(conn: Connection): Promise<void>` | `Promise<void>` | Gracefully closes an existing connection and flushes pending events |
| `sdk.subscribe()` | `subscribe(channel: string, handler: EventHandler): Subscription` | `Subscription` | Subscribes to a named channel and registers a callback handler |
| `sdk.unsubscribe()` | `unsubscribe(sub: Subscription): void` | `void` | Removes a subscription and stops event delivery for that channel |
| `sdk.publish()` | `publish(channel: string, payload: object): Promise<Ack>` | `Promise<Ack>` | Publishes an event payload to the specified channel |
| `sdk.auth.refresh()` | `auth.refresh(token: string): Promise<AuthToken>` | `Promise<AuthToken>` | Exchanges a refresh token for a new access token |
| `sdk.batch()` | `batch(events: Event[]): Promise<BatchResult>` | `Promise<BatchResult>` | Publishes up to 500 events in a single request with deduplication |
| `sdk.replay()` | `replay(channel: string, fromSeq: number): AsyncIterator<Event>` | `AsyncIterator<Event>` | Streams historical events from a sequence number up to the present |
| `sdk.presence.join()` | `presence.join(room: string): Promise<PresenceToken>` | `Promise<PresenceToken>` | Registers the client in a presence room for real-time member tracking |
| `sdk.presence.leave()` | `presence.leave(room: string): Promise<void>` | `Promise<void>` | Removes the client from a presence room |
| `sdk.metrics.get()` | `metrics.get(): ChannelMetrics` | `ChannelMetrics` | Returns current throughput, latency, and error rate metrics |

---

## SDK Error Codes

The SDK throws typed `DataStreamError` objects. Each error exposes a `code` property that maps to the following reference.

| Error Code | Error Class | Trigger Condition | Recommended Action |
|-----------|-------------|-------------------|--------------------|
| DS-1001 | `AuthError` | Access token expired or invalid | Call `sdk.auth.refresh()` then retry |
| DS-1002 | `AuthError` | Refresh token expired | Prompt user to re-authenticate |
| DS-2001 | `ConnectionError` | WebSocket handshake failed | Check network; verify gateway URL in config |
| DS-2002 | `ConnectionError` | Connection dropped unexpectedly | SDK auto-reconnects up to 5 times with backoff |
| DS-3001 | `ChannelError` | Channel does not exist | Verify channel name spelling and region |
| DS-3002 | `ChannelError` | Publish rate limit exceeded (500 msg/s) | Throttle publish calls; use `sdk.batch()` |
| DS-4001 | `PayloadError` | Payload exceeds 256 KB | Compress payload or split into multiple publishes |
| DS-4002 | `PayloadError` | Payload contains non-serialisable types | Ensure payload is JSON-serialisable |
| DS-5001 | `PresenceError` | Room capacity exceeded (max 10 000 members) | Use a sharded room architecture |
| DS-9001 | `UnknownError` | Unexpected server-side error | Capture error ID from `.details.requestId` and contact support |

---

## Authentication Guide

The DataStream SDK uses **short-lived JWT access tokens** (TTL: 1 hour) and **long-lived refresh tokens** (TTL: 30 days).

### Initial Authentication

```typescript
import sdk from '@datastream/client';

const conn = await sdk.connect({
  gatewayUrl: 'wss://gateway.datastream.io',
  accessToken: process.env.DS_ACCESS_TOKEN,
});
```

### Token Refresh

The SDK emits an `auth:expiring` event 5 minutes before token expiry. Listen to this event and call `sdk.auth.refresh()`:

```typescript
conn.on('auth:expiring', async () => {
  const newToken = await sdk.auth.refresh(process.env.DS_REFRESH_TOKEN);
  conn.updateToken(newToken.accessToken);
});
```

### Service-to-Service Authentication

For backend services, use **API key authentication** instead of user-scoped JWTs:

```typescript
const conn = await sdk.connect({
  gatewayUrl: 'wss://gateway.datastream.io',
  apiKey: process.env.DS_API_KEY,
  apiSecret: process.env.DS_API_SECRET,
});
```

API keys do not expire but should be rotated every 90 days via the DataStream Dashboard.

---

## Rate Limits

| Operation | Limit | Window | Burst |
|-----------|-------|--------|-------|
| `publish()` single | 500 messages/second | Rolling 1 s | Up to 1 000 for 200 ms |
| `batch()` | 50 requests/second | Rolling 1 s | None |
| `subscribe()` | 1 000 active subscriptions | Per connection | N/A |
| `replay()` | 10 concurrent streams | Per account | None |
| `auth.refresh()` | 60 calls/hour | Rolling 60 min | None |

---

## Versioning and Deprecation Policy

The SDK follows **semantic versioning**. Major version bumps introduce breaking changes with a minimum **6-month deprecation window** announced in the changelog at docs.datastream.io/changelog.
